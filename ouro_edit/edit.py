"""First-loop and loop-aware transfer for an Ouro-style recurrent stack."""
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .solvers import solve


@dataclass(frozen=True)
class Example:
    ids: torch.Tensor
    start: int
    subject: int = -1


def encode(tokenizer, prompt, answer, device, subject=None, max_length=256):
    sep = "" if prompt[-1:].isspace() or answer[:1].isspace() else " "
    out = tokenizer(prompt + sep + answer, add_special_tokens=False, return_offsets_mapping=True)
    spans = out["offset_mapping"]
    start = next((i for i, (_, end) in enumerate(spans) if end > len(prompt)), 0)
    if not start or len(spans) > max_length or not answer.strip():
        raise ValueError("Missing prompt/answer or sequence exceeds token budget")
    if prompt[spans[start][0]:].strip():
        raise ValueError("Answer boundary crosses a prompt token")
    pos = -1
    if subject is not None:
        at = prompt.rindex(subject)
        pos = max(i for i, (a, b) in enumerate(spans) if a < at + len(subject) and b > at)
        if pos >= start:
            raise ValueError("Invalid subject span")
    return Example(torch.tensor([out["input_ids"]], device=device), start, pos)


def exits(model, ids, loops):
    """Read the normalized state of each loop, bypassing adaptive exit."""
    _, states, _ = model.model(input_ids=ids, use_cache=False)
    if len(states) != loops:
        raise RuntimeError("Checkpoint loop count does not match protocol")
    return states


def projection(model, layer):
    return model.model.layers[layer].mlp.down_proj


@contextmanager
def visits(model, layers, loops, position, *, shifts=None, adapted=False, capture=None):
    """Each invocation refers to one forward pass with one unpadded sequence."""
    counts = {layer: 0 for layer in layers}
    handles = []

    def hook(layer):
        def apply(module, args, output):
            visit = counts[layer]
            counts[layer] += 1
            if capture is not None:
                capture[layer, visit] = (args[0][0, position].detach().float().clone(),
                                         output[0, position].detach().float().clone())
            if shifts is not None and (adapted or visit == 0):
                out = output.clone()
                out[0, position] = output[0, position] + shifts[layer].to(output.dtype)
                return out
        return apply

    try:
        for layer in layers:
            handles.append(projection(model, layer).register_forward_hook(hook(layer)))
        yield
        if any(t != loops for t in counts.values()):
            raise RuntimeError(f"Unexpected layer visit counts: {counts}")
    finally:
        for handle in handles:
            handle.remove()


class Editor:
    def __init__(self, model, tokenizer, protocol):
        self.model = model.eval().requires_grad_(False)
        self.tokenizer = tokenizer
        self.cfg = protocol["editor"]
        self.layers = self.cfg["layers"]
        self.loops = protocol["loops"]
        self.prefixes = protocol["prefixes"]
        self.device = next(model.parameters()).device

    def example(self, prompt, answer, subject=None):
        return encode(self.tokenizer, prompt, answer, self.device, subject, self.cfg["max_length"])

    def contexts(self, fact):
        pairs = [(fact["prompt"], 0.5)]
        pairs.extend((p + " " + fact["prompt"], 0.5 / len(self.prefixes)) for p in self.prefixes)
        return [(self.example(text, fact["new"], fact["subject"]), weight) for text, weight in pairs]

    @torch.no_grad()
    def capture(self, examples, layers):
        """Context averages at fixed keys, after earlier writes and without shifts."""
        totals = {}
        for ex, weight in examples:
            obs = {}
            with visits(self.model, layers, self.loops, ex.subject, capture=obs):
                exits(self.model, ex.ids, self.loops)
            for key, (k, v) in obs.items():
                weighted = (weight * k, weight * v)
                if key in totals:
                    weighted = tuple(a + b for a, b in zip(totals[key], weighted))
                totals[key] = weighted
        return totals

    def logits(self, ids, positions):
        last = exits(self.model, ids, self.loops)[-1]
        return self.model.lm_head(last[0, positions]).float()

    @torch.no_grad()
    def guard(self, fact):
        # Called before installing any weight update in the batch.
        ex = self.example(fact["subject"] + " is a", "thing", fact["subject"])
        ids = ex.ids[:, :ex.start]
        original = self.logits(ids, -1).log_softmax(-1)
        return ids, ex.subject, original.cpu()

    @torch.enable_grad()
    def search(self, examples, guard, layers, adapted, obs):
        cfg = self.cfg
        times = range(self.loops if adapted else 1)
        scales = {l: torch.stack([obs[l, t][1].square().sum() for t in times]).mean()
                  for l in layers}
        delta = {l: torch.zeros_like(obs[l, 0][1], requires_grad=True) for l in layers}
        opt = torch.optim.Adam(list(delta.values()), lr=cfg["lr"])
        steps = cfg["steps_per_stage"] if adapted else cfg["direct_steps"]
        ids, pos, base = guard
        base = base.to(self.device)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            for ex, weight in examples:
                with visits(self.model, layers, self.loops, ex.subject, shifts=delta, adapted=adapted):
                    logits = self.logits(ex.ids, slice(ex.start - 1, -1))
                    (weight * F.cross_entropy(logits, ex.ids[0, ex.start:])).backward()
            with visits(self.model, layers, self.loops, pos, shifts=delta, adapted=adapted):
                logp = self.logits(ids, -1).log_softmax(-1)
                kl = (base.exp() * (base - logp)).sum().clamp_min(0)
                reg = sum(delta[l].square().sum() / (scales[l] + 1e-12) for l in layers)
                (cfg["kl_weight"] * kl + cfg["relative_penalty"] * reg / len(layers)).backward()
            opt.step()
            with torch.no_grad():
                for l, vec in delta.items():
                    bound = cfg["clamp"] * scales[l].sqrt()
                    vec.mul_((bound / vec.norm().clamp_min(1e-12)).clamp(max=1))
                    if not torch.isfinite(vec).all():
                        raise ArithmeticError("Non-finite activation target")
        return delta[layers[0]].detach()

    @contextmanager
    def edited(self, facts, adapted, factors):
        """Install one joint update per physical layer, then always restore the batch."""
        if not facts:
            raise ValueError("Empty batch")
        saved = {l: projection(self.model, l).weight.detach().cpu().clone() for l in self.layers}
        try:
            items = [(self.contexts(f), self.guard(f)) for f in facts]
            endpoints = []
            last = self.layers[-1]
            for j, layer in enumerate(self.layers):
                remaining = self.layers[j:]
                keys, changes = [], []
                for i, (examples, guard) in enumerate(items):
                    sites = remaining if adapted else sorted({layer, last})
                    obs = self.capture(examples, sites)
                    if adapted:
                        change = self.search(examples, guard, remaining, True, obs)
                    else:
                        current = obs[last, 0][1].double()
                        if j == 0:
                            shift = self.search(examples, guard, [last], False, obs)
                            endpoints.append(current + shift.double())
                        change = (endpoints[i] - current) / len(remaining)
                    keys.append(torch.stack([obs[layer, t][0] for t in range(self.loops)]))
                    changes.append(change)
                step = solve(torch.stack(keys), torch.stack(changes), adapted, factors[layer])
                with torch.no_grad():
                    weight = projection(self.model, layer).weight
                    weight.copy_((weight.float() + step.float()).to(weight.dtype))
            yield self
        finally:
            with torch.no_grad():
                for l, original in saved.items():
                    projection(self.model, l).weight.copy_(original)
