"""CounterFact scoring on the complete four-loop forward pass."""
from statistics import fmean
import torch
from .edit import exits


@torch.no_grad()
def scores(editor, example):
    """Mean teacher-forced log probability of the complete target at each exit."""
    sequence = example.ids[0, example.start:]
    states = exits(editor.model, example.ids, editor.loops)
    means = []
    for state in states:
        logits = editor.model.lm_head(state[0, example.start - 1:-1]).float()
        chosen = logits.log_softmax(-1).gather(-1, sequence[:, None])
        means.append(float(chosen.double().mean()))
    return means


@torch.no_grad()
def prefix_hit(editor, example):
    """Greedy decoding may stop at the first mismatch."""
    ids = example.ids[:, :example.start]
    for target in example.ids[0, example.start:]:
        token = editor.logits(ids, -1).argmax()
        if token.item() != target.item():
            return 0
        ids = torch.cat((ids, token.reshape(1, 1)), dim=1)
    return 1


def probe(editor, fact, prompt, generate=False):
    old = editor.example(prompt, fact["old"])
    new = editor.example(prompt, fact["new"])
    if not torch.equal(old.ids[:, :old.start], new.ids[:, :new.start]):
        raise ValueError("Candidate tokenizations disagree on the prompt prefix")
    margin = [b - a for a, b in zip(scores(editor, old), scores(editor, new))]
    return margin, prefix_hit(editor, new) if generate else None


def neighbors(editor, fact):
    return [probe(editor, fact, p)[0][-1] for p in fact["neighbors"]]


def evaluate(editor, fact, before):
    direct, gen = probe(editor, fact, fact["prompt"], True)
    paras = [probe(editor, fact, p, True) for p in fact["paraphrases"]]
    after = neighbors(editor, fact)
    if len(before) != len(after) or not after:
        raise ValueError("Neighborhood mismatch")

    def clip(x):
        return max(-5., min(5., x))

    return dict(case_id=fact["id"], ES=100 * int(direct[-1] > 0), GEN=100 * gen,
                PS=100 * fmean(m[-1] > 0 for m, _ in paras),
                PGEN=100 * fmean(hit for _, hit in paras),
                NS=100 * fmean(v < 0 for v in after),
                D=fmean(clip(y) - clip(x) for x, y in zip(before, after)),
                NS_loss=100 * fmean(int(x < 0) - int(y < 0) for x, y in zip(before, after)),
                paraphrase_hits=[hit for _, hit in paras],
                paraphrase_margins=[m for m, _ in paras])
