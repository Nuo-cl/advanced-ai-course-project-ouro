"""CPU integration tests. The tiny stack exercises the same visit and hook contracts."""
import unittest
import torch
from torch import nn

from ouro_edit.inputs import protocol
from ouro_edit.edit import Editor, visits, exits, projection
from ouro_edit.reference import moments, control, compare_control
from ouro_edit.run import run
from ouro_edit.solvers import prepare, solve, columns

torch.set_num_threads(1)


class Tokenizer:
    def __call__(self, text, *, max_length=None, return_tensors=None, **kw):
        text = text[:max_length]
        ids = [ord(c) % 32 for c in text]
        return {"input_ids": torch.tensor([ids]) if return_tensors else ids,
                "offset_mapping": [(i, i+1) for i in range(len(ids))]}


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.down_proj = nn.Linear(8, 8, bias=False)

    def forward(self, x):
        # Causal mixing lets a subject token affect subsequent predictions.
        return x + 0.3 * self.mlp.down_proj(torch.tanh(x + x.cumsum(dim=1) / 5))


class Stack(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([Block() for _ in range(4)])
        self.embed = nn.Embedding(32, 8)

    def forward(self, input_ids, use_cache):
        assert not use_cache
        x = self.embed(input_ids)
        states = []
        for _ in range(4):
            for layer in self.layers:
                x = layer(x)
            states.append(x)
        return None, states, None


class TestEdit(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        model = nn.Module()
        model.model = Stack()
        model.lm_head = nn.Linear(8, 32)
        self.cfg = protocol()
        self.cfg["editor"].update(direct_steps=3, steps_per_stage=1)
        self.cfg["prefixes"] = ["X"]
        self.editor = Editor(model, Tokenizer(), self.cfg)
        self.facts = [dict(id=i, prompt=name + " lives in", subject=name, old="a", new="b",
                           neighbors=["Lee lives in"], paraphrases=[name+" is in", name+" calls home"])
                      for i, name in enumerate(["Ann", "Bob"])]
        self.c = (.001 * torch.eye(8)).repeat(4, 1, 1)
        self.c[:, -1, -1] = 1

    def test_solvers_match_primal(self):
        keys, values = torch.randn(3, 4, 8), torch.randn(3, 8)
        for adapted in (True, False):
            k, r = columns(keys, values, adapted)
            self.assertEqual(k.size(1), 12 if adapted else 3)
            torch.testing.assert_close(r.square().sum(), values.double().square().sum())
            for solver in ("memit", "alphaedit"):
                info = prepare(self.c, solver, adapted, self.cfg)
                delta = solve(keys, values, adapted, info)
                if solver == "memit":
                    c0 = self.c.double().mean(0) * 1000
                    eps = c0.diagonal().mean() * 1e-6
                    expected = r @ k.T @ torch.linalg.inv(k @ k.T + c0 + eps * torch.eye(8))
                else:
                    p = info[1] @ info[1].T
                    expected = r @ k.T @ p @ torch.linalg.inv(k @ k.T @ p + info[2] * torch.eye(8))
                    torch.testing.assert_close(delta, delta @ p)
                torch.testing.assert_close(delta, expected)

    def test_forwards(self):
        e = self.editor
        stats = moments(e, ["abcdef", "abcdefgh"], budget=10)
        self.assertEqual(stats[1].shape, (4, 8, 8))
        self.assertFalse(torch.allclose(stats[1][0], stats[1][1]))
        pair = control(e, ["abcdef", "abcdefgh"], budget=8, prefix_limit=2)
        self.assertEqual(compare_control(pair, pair), dict(dNLL=0., KL=0., TOP=100.))
        # A shift restricted to visit zero must not be re-injected on later visits.
        for adapted in [False, True]:
            with visits(e.model, [1], 4, 0, shifts={1: torch.ones(8)}, adapted=adapted):
                actual = exits(e.model, torch.tensor([[0,1]]), 4)
            x = e.model.model.embed(torch.tensor([[0,1]]))
            for t in range(4):
                for j, layer in enumerate(e.model.model.layers):
                    x = layer(x)
                    if j == 1 and (adapted or t == 0):
                        x = x.clone()
                        x[0, 0] += 0.3  # Block scales the entire down projection by 0.3.
                torch.testing.assert_close(actual[t], x)

    def test_four_arms_restore_weights(self):
        e = self.editor
        original = {k: p.detach().clone() for k,p in e.model.named_parameters()}
        for adapted in (False, True):
            for solver in ("alphaedit", "memit"):
                factors = {l: prepare(self.c, solver, adapted, self.cfg) for l in e.layers}
                result = run(e, self.cfg, self.facts, factors, adapted)
                self.assertEqual(len(result["facts"]), 2)
                self.assertEqual(len(result["facts"][0]["paraphrase_margins"][0]), 4)
                for k, p in e.model.named_parameters():
                    self.assertTrue(torch.equal(p, original[k]))
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with e.edited(self.facts, True, factors):
                self.assertFalse(torch.equal(projection(e.model,1).weight,
                                             original["model.layers.1.mlp.down_proj.weight"]))
                raise RuntimeError("interrupted")
        for k, p in e.model.named_parameters():
            self.assertTrue(torch.equal(p, original[k]))


if __name__ == "__main__":
    unittest.main()
