"""Use public data supplied locally. Match by ID to avoid order-dependent edits."""
from pathlib import Path
import csv
import json

DATA = Path(__file__).resolve().parent.parent / "data"


def protocol():
    return json.loads((DATA / "protocol.json").read_text(encoding="utf-8"))


def requests(path, cfg, batch_size, index):
    records = {str(r["case_id"]): r for r in json.loads(path.read_bytes())}
    if batch_size == 1:
        batches = [[str(i)] for i in cfg["case_ids_in_selection_order"]]
    else:
        grouped = {}
        for item in cfg["batches"]:
            grouped.setdefault(item[f"B{batch_size}"], []).append(item)
        batches = [[str(x["case_id"]) for x in sorted(grouped[name],
                    key=lambda r: int(r[f"order{batch_size}"]))] for name in sorted(grouped)]
    if not 0 <= index < len(batches):
        raise ValueError(f"Batch index must be between 0 and {len(batches)-1}")
    selected = batches[index]
    if len(set(selected)) != batch_size:
        raise ValueError("Incomplete or duplicate batch")
    masks = {str(r["case_id"]): set(map(int, r["excluded_neighbours_0based"].split()))
             for r in cfg["batches"]}
    result = []
    for i in selected:
        record = records[i]
        edit = record["requested_rewrite"]
        if edit["relation_id"] != cfg["relations"][i] or len(record["paraphrase_prompts"]) != 2:
            raise ValueError(f"Unexpected CounterFact version for {i}")
        result.append(dict(id=i, subject=edit["subject"], old=edit["target_true"]["str"],
                           new=edit["target_new"]["str"], prompt=edit["prompt"].format(edit["subject"]),
                           paraphrases=record["paraphrase_prompts"],
                           neighbors=[p for j, p in enumerate(record["neighborhood_prompts"])
                                      if j not in masks[i]]))
    return result


def wiki(path, split):
    """Read JSONL with id/text columns in any order, then restore the frozen order."""
    with (DATA / "wiki_documents.csv").open(encoding="utf-8", newline="") as f:
        ids = [x["document_id"] for x in csv.DictReader(f) if x["split"] == split]
    needed = set(ids)
    found = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            key = str(row["id"])
            if key in needed:
                found[key] = row["text"]
                if len(found) == len(needed):
                    break
    if not ids or len(found) != len(needed):
        raise ValueError(f"Found {len(found)} of {len(ids)} documents for {split}")
    return [found[i] for i in ids]
