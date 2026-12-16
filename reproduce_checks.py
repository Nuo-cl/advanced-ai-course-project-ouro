"""Reproduce the single-edit, loop and paired batch analyses in Section 5 and Appendices B and E.

Run python reproduce_checks.py with NumPy installed. For each fact, old_pre
and old_post count valid neighborhood prompts favoring the original answer
before and after editing. old_both is the intersection, not the smaller
count. GEN and PGEN are percentages. D is in nats per token.
"""
import csv
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
SOLVERS = {"MEMIT": ("memit1", "W1"), "AlphaEdit": ("AE1pool", "AEdimL1")}


def paired(x, y):
    diff = y - x
    rng = np.random.default_rng(20261101)
    index = rng.integers(0, len(x), size=(10000, len(x)))
    limits = np.percentile(diff[index].mean(axis=1), [2.5, 97.5])
    return {"direct": float(x.mean()), "adapted": float(y.mean()),
            "diff": float(diff.mean()), "ci": limits.tolist()}


def preference_generation(ids, by_key):
    """Pair the T4 candidate margin with the greedy prefix outcome on each paraphrase."""
    with (DATA / "paraphrases.csv").open(encoding="utf-8", newline="") as f:
        entries = list(csv.DictReader(f))
    prompts = {(r["method"], int(r["case_id"]), int(r["paraphrase_index"])):
               (float(r["target_minus_old_t4"]), int(r["target_prefix_hit"])) for r in entries}
    assert len(prompts) == len(entries) == 4 * len(ids) * 2
    with (DATA / "results.csv").open(encoding="utf-8", newline="") as f:
        table = {r["method"]: r for r in csv.DictReader(f) if r["B"] == "1"}
    counts = {}
    for pair in SOLVERS.values():
        for method in pair:
            margins, generated = [], []
            for i in ids:
                two = [prompts[method, i, j] for j in (1, 2)]
                assert sum(h for _, h in two) * 50 == float(by_key[method, i]["PGEN"])
                for margin, hit in two:
                    assert hit in (0, 1) and np.isfinite(margin)
                    margins.append(margin)
                    generated.append(hit)
            pref = np.array(margins) > 0  # A tie is not a preference success.
            gen = np.array(generated, dtype=bool)
            np.testing.assert_allclose([100 * pref.mean(), 100 * gen.mean()],
                                       [float(table[method][m]) for m in ("PS", "PGEN")])
            counts[method] = {"both": int(sum(pref & gen)), "preference_only": int(sum(pref & ~gen)),
                              "generation_only": int(sum(~pref & gen)), "neither": int(sum(~pref & ~gen))}
    return counts


def transfer_checks(ids, by_key):
    """First-loop failure counts, PS trajectories and paired batch differences."""
    def read_csv(name):
        with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    rows = read_csv("loop_hits.csv")
    hits = {(r["method"], int(r["case_id"])): [int(r[f"T{t}"]) for t in range(1, 5)]
            for r in rows}
    assert len(rows) == len(hits) == 800
    batch_rows = read_csv("batch_scores.csv")
    assert len(batch_rows) == 888
    table = {(r["method"], int(r["B"])): r for r in read_csv("results.csv")}
    stats = json.loads((DATA / "paired.json").read_text(encoding="utf-8"))
    summary = {"direct_transfer": {}, "loop_preference": {}, "batches": {}}
    for name, (a, b) in SOLVERS.items():
        direct = [by_key[a, i] for i in ids if int(by_key[a, i]["GEN"]) == 100]
        summary["direct_transfer"][name] = {
            "main_prompt_hits": len(direct),
            "neither_paraphrase": sum(int(x["PGEN"]) == 0 for x in direct),
            "both_paraphrases": {m: sum(int(by_key[m, i]["PGEN"]) == 100 for i in ids)
                                 for m in (a, b)},
            "higher_PGEN_and_D": sum(int(by_key[b, i]["PGEN"]) > int(by_key[a, i]["PGEN"])
                                    and float(by_key[b, i]["D"]) > float(by_key[a, i]["D"])
                                    for i in ids)}
        trajectories = []
        for m in (a, b):
            ps = 50.0 * np.array([hits[m, i] for i in ids])
            assert np.all((ps >= 0) & (ps <= 100))
            np.testing.assert_allclose(ps.mean(axis=0), stats["round_readout"][m]["PS"])
            trajectories.append(ps)
        gap = trajectories[1] - trajectories[0]
        summary["loop_preference"][name] = {
            "gaps": gap.mean(axis=0).tolist(), "gap_growth": paired(gap[:, 0], gap[:, 3])}
        for size in (1, 10, 100):
            groups = []
            for m in (a, b):
                matched = {row["batch"]: row for row in batch_rows
                           if int(row["B"]) == size and row["method"] == m}
                assert len(matched) * size == len(ids) and all(int(r["n"]) == size for r in matched.values())
                groups.append(matched)
                for metric in ("ES", "PS", "GEN", "PGEN", "NS", "NS_loss", "dmc_neighborhood",
                               "KL", "TOP", "dNLL"):
                    average = np.mean([float(r[metric]) for r in matched.values()])
                    np.testing.assert_allclose(average, float(table[m, size][metric]), atol=1e-10)
            assert groups[0].keys() == groups[1].keys()
            order = sorted(groups[0], key=(lambda k: int(k.split("_")[-1])) if size == 1 else None)
            expected = next(x for x in stats["comparisons"] if x["B"] == size and x["family"] == name)
            record = {}
            for metric in ("PGEN", "NS", "KL"):
                x, y = [np.array([float(group[k][metric]) for k in order]) for group in groups]
                if metric == "KL":
                    record["KL_higher"] = int((y > x).sum())
                    assert record["KL_higher"] == expected["general"]["KL"]["higher"]
                elif size == 100:
                    record[metric] = dict(zip(order, (y - x).tolist()))
                    for k in order:
                        np.testing.assert_allclose(record[metric][k], expected["paired"][metric]["per_batch_diff"][k])
                else:
                    record[metric] = paired(x, y)
                    for k in ("diff", "ci"):
                        np.testing.assert_allclose(record[metric][k], expected["paired"][metric][k])
            record["higher_PGEN_lower_NS"] = sum(
                float(groups[1][k]["PGEN"]) > float(groups[0][k]["PGEN"]) and
                float(groups[1][k]["NS"]) < float(groups[0][k]["NS"]) for k in order)
            summary["batches"][f"{name}_B{size}"] = record
    return summary


def compute():
    with (DATA / "single_edits.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    by_key = {(r["method"], int(r["case_id"])): r for r in rows}
    ids = sorted({i for _, i in by_key})
    assert len(ids) == 200 and len(rows) == len(by_key) == 800

    def read(method, field):
        return np.array([float(by_key[method, i][field]) for i in ids])

    hit = {m: read(m, "GEN") == 100 for pair in SOLVERS.values() for m in pair}
    common = np.logical_and.reduce(list(hit.values()))
    valid = read("memit1", "valid_neighbors")
    base = read("memit1", "old_pre")
    assert valid.sum() == 1990 and base.sum() == 1746 and np.all(base > 0)
    for m in hit:
        np.testing.assert_array_equal(valid, read(m, "valid_neighbors"))
        np.testing.assert_array_equal(base, read(m, "old_pre"))
    summary = {"paired_B1": {}, "higher_PGEN_same_NS_B1": {},
               "conditional_retention_B1": {}, "case_15722_D": {}}
    for solver, (a, b) in SOLVERS.items():
        p0, p1 = [read(m, "PGEN") for m in (a, b)]
        n0, n1 = [100 * read(m, "old_post") / valid for m in (a, b)]
        masks = {"all": np.ones(len(ids), dtype=bool),
                 "common": common, "within": hit[a] & hit[b]}
        for key, keep in masks.items():
            summary["paired_B1"][solver + "_" + key] = {
                "n": int(keep.sum()), "PGEN": paired(p0[keep], p1[keep]),
                "NS": paired(n0[keep], n1[keep])}
        keep = (p1 > p0) & (n1 == n0)
        delta = (read(b, "D") - read(a, "D"))[keep]
        summary["higher_PGEN_same_NS_B1"][solver] = {
            "n": len(delta), "D_up": int((delta > 0).sum()), "mean_change": float(delta.mean())}
        for m in (a, b):
            # Preserve the same fact weights as in the main evaluation.
            summary["conditional_retention_B1"][m] = float(100 * (read(m, "old_both") / base).mean())
            summary["case_15722_D"][m] = float(read(m, "D")[ids.index(15722)])
    summary.update(transfer_checks(ids, by_key))
    summary["preference_generation_B1"] = preference_generation(ids, by_key)
    return summary


if __name__ == "__main__":
    print(json.dumps(compute(), indent=2))
