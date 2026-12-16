"""Reference activations and general-text evaluation on disjoint documents."""
import torch
import torch.nn.functional as F

from .edit import exits, projection


def tokens(editor, text, limit):
    ids = editor.tokenizer(text, add_special_tokens=False, truncation=True, max_length=limit,
                           return_tensors="pt")["input_ids"]
    return ids.to(editor.device)


@torch.no_grad()
def moments(editor, documents, budget=50000):
    """Accumulate uncentered second moments of all valid down-projection inputs."""
    if budget < 1:
        raise ValueError("Token budget must be positive")
    count = 0
    grams = {}
    for layer in editor.layers:
        width = projection(editor.model, layer).in_features
        grams[layer] = torch.zeros(editor.loops, width, width, device=editor.device,
                                   dtype=torch.float32)

    def observer(layer):
        def accumulate(module, args):
            t = calls[layer]
            x = args[0][0, :take].float()
            grams[layer][t].addmm_(x.T, x)
            calls[layer] += 1
        return accumulate

    handles = []
    try:
        for layer in editor.layers:
            handles.append(projection(editor.model, layer).register_forward_pre_hook(observer(layer)))
        for text in documents:
            ids = tokens(editor, text, editor.cfg["max_length"])
            if ids.shape[1] < 2:
                continue
            take = min(ids.shape[1], budget - count)
            calls = dict.fromkeys(editor.layers, 0)
            exits(editor.model, ids, editor.loops)
            if any(n != editor.loops for n in calls.values()):
                raise RuntimeError("Unexpected visit count")
            count += take
            if count == budget:
                return {layer: acc.div_(budget).cpu() for layer, acc in grams.items()}
        raise ValueError(f"Reference set yielded only {count}/{budget} tokens")
    finally:
        for handle in handles:
            handle.remove()


@torch.no_grad()
def control(editor, documents, budget=10000, prefix_limit=49):
    total, count, refs = 0.0, 0, []
    for text in documents:
        ids = tokens(editor, text, min(editor.cfg["max_length"], budget - count + 1))
        if ids.size(1) < 2:
            continue
        logits = editor.logits(ids, slice(None, -1))
        total += F.cross_entropy(logits, ids[0, 1:], reduction="sum").item()
        count += ids.size(1) - 1
        if len(refs) < prefix_limit:
            refs.append(editor.logits(ids[:, :-1], -1).log_softmax(-1).cpu())
        if count == budget:
            break
    if len(refs) != prefix_limit or count != budget:
        raise ValueError(f"Evaluation requires {budget} target tokens and {prefix_limit} prefixes")
    return total / count, torch.stack(refs)


def compare_control(base, edited):
    nll0, p = base
    nll1, q = edited
    return dict(KL=(p.exp() * (p - q)).sum(-1).clamp_min(0).mean().item(),
                TOP=100 * (p.argmax(-1) == q.argmax(-1)).float().mean().item(),
                dNLL=nll1 - nll0)
