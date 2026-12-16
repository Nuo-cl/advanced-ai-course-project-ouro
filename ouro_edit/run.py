"""Run an isolated batch. All model weights are restored before returning."""
import argparse
import json
from pathlib import Path
from statistics import fmean

import torch
from .inputs import protocol, requests, wiki
from .edit import Editor
from .solvers import prepare
from .evaluate import neighbors, evaluate
from .reference import control, compare_control, moments


def run(editor, cfg, facts, factors, adapted, documents=None):
    base = [neighbors(editor, f) for f in facts]
    reference = control(editor, documents) if documents is not None else None
    with editor.edited(facts, adapted, factors):
        rows = [evaluate(editor, f, ref) for f, ref in zip(facts, base)]
        metrics = {k: fmean(row[k] for row in rows)
                   for k in ("ES", "GEN", "PS", "PGEN", "NS", "D", "NS_loss")}
        if reference is not None:
            metrics.update(compare_control(reference, control(editor, documents)))
    return {"n": len(facts), "loops": cfg["loops"], "metrics": metrics, "facts": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["moments", "edit"])
    parser.add_argument("--model", required=True, type=Path, help="Reviewed local Ouro-1.4B directory")
    parser.add_argument("--trust-model-code", action="store_true",
                        help="Allow the reviewed custom code in this local model directory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--moments", required=True, type=Path)
    parser.add_argument("--wiki", type=Path, help="Wikipedia 20220301.en JSONL with id and text")
    parser.add_argument("--counterfact", type=Path, help="Original CounterFact JSON")
    parser.add_argument("--solver", choices=["memit", "alphaedit"])
    parser.add_argument("--transfer", choices=["direct", "adapted"])
    parser.add_argument("--batch-size", type=int, choices=[1, 10, 100], default=1)
    parser.add_argument("--index", type=int, default=0, help="Zero-based batch index")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = protocol()
    if not args.model.is_dir() or not args.trust_model_code:
        parser.error("Review the local checkpoint code, then supply --model DIR --trust-model-code")
    if args.action == "moments":
        if not args.wiki or args.moments.exists():
            parser.error("Supply --wiki and a new --moments file")
    else:
        if not (args.output and args.counterfact and args.solver and args.transfer and args.moments.is_file()):
            parser.error("Editing requires --counterfact --output --transfer --solver and existing --moments")
        if args.output.exists():
            parser.error("Choose a new output path")
        facts = requests(args.counterfact, cfg, args.batch_size, args.index)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    options = dict(local_files_only=True, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True, **options)
    if not tokenizer.is_fast:
        raise TypeError("A fast tokenizer with offsets is required")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, use_safetensors=True, **options).to(args.device)
    if (model.config.model_type, model.config.num_hidden_layers, model.model.total_ut_steps) != (
            "ouro", 24, cfg["loops"]):
        raise ValueError("Expected Ouro-1.4B with 24 layers and four visits")
    editor = Editor(model, tokenizer, cfg)
    if args.action == "moments":
        refs = moments(editor, wiki(args.wiki, "reference"), cfg["moments"]["tokens_per_site"])
        args.moments.parent.mkdir(parents=True, exist_ok=True)
        with args.moments.open("xb") as out:
            torch.save(refs, out)
        return
    adapted = args.transfer == "adapted"
    refs = torch.load(args.moments, map_location="cpu", weights_only=True)
    factors = {}
    for layer in editor.layers:
        m = refs.pop(layer)
        if m.shape != (4, 5632, 5632):
            raise ValueError(f"Wrong moment shape at layer {layer}")
        factors[layer] = prepare(m.to(args.device), args.solver, adapted, cfg)
    documents = wiki(args.wiki, "evaluation") if args.wiki else None
    result = run(editor, cfg, facts, factors, adapted, documents)
    result.update(solver=args.solver, transfer=args.transfer, batch_index=args.index)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, allow_nan=False)
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
