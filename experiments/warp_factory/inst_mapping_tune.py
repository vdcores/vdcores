"""Search anonymous instruction schedules on full greedy decode replays."""

import argparse
import gc
from dataclasses import asdict
from pathlib import Path

import torch
from inst_donors.fragments import bind
from inst_evolve import digest, save
from inst_generation import GenerationSession
from inst_ir import llama_program, model_shape
from inst_length import CATALOG, resolve_policy
from inst_length_tune import measure, select_placement, variant
from inst_mapping import explore
from transformers import AutoModelForCausalLM


def policy(control, key, mapping):
    original = dict(control.get("composition", {}))
    original.pop(key, None)
    return dict(control, composition=original, mappings={**control.get("mappings", {}), key: mapping})


def export_candidate(report, path):
    """Export an explicitly requested experimental policy for the text app."""
    name = report["best_mapping"]
    save(
        path,
        {
            "model": report["model"],
            "catalog": report["catalog"],
            "experimental": True,
            "promoted": report["selection"]["winner"] == name,
            "mapping": name,
            "selection": {"policy": report["best_policy"]},
        },
    )


@torch.inference_mode()
def run(args):
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": "cuda"}, attn_implementation="sdpa"
    ).eval()
    shape = model_shape(model.config.to_dict())
    base = resolve_policy(shape, args.capacity, "auto", use_range=False)
    if not isinstance(base, dict) or shape["head_dim"] != 64:
        raise ValueError("Select a profiled 1B decoder with a live length policy")
    control = GenerationSession(model, args.capacity, kv_policy=base, replay_block=1, eos_token_ids=[128002])
    regions = control.plan["generation"]["kv_regions"]
    active = [next(r for r in reversed(regions) if r["start"] <= n + 1) for n in args.lengths]
    region = active[0]
    if any(r != region for r in active) or tuple(region[k] for k in "xyzt") != (8, 4, 4, 8):
        raise ValueError("Select one four-row GQA tile geometry for the search")
    key = region["name"]
    weights = dict.fromkeys(args.lengths, 1.0)
    program, _ = bind(llama_program(model.config.to_dict(), 1, 256), args.capacity, region)
    graph = program.graph
    report = {
        "checkpoint": args.model.name,
        "model": shape,
        "gpu": torch.cuda.get_device_name(),
        "capacity": args.capacity,
        "catalog": CATALOG,
        "graph": [asdict(n) for n in graph],
        "bindings": [op["op"] for op in program.actions],
        "history": [],
        "candidates": {},
        "seed": args.seed,
        "weights": weights,
        "steps": args.steps,
        "control": base,
        "site": key,
    }
    best = None
    for epoch in range(args.rounds):
        proposals = explore(graph, args.width, incumbent=best, seed=args.seed + epoch)
        result = evaluate(control, report, proposals, args.repeats, args.seed + epoch)
        best = report["candidates"][result["best_mapping"]]["schedule"]
        report["history"].append(result)
        save(args.output, report)
        gc.collect()
    finish(control, report, args)


def evaluate(control, report, proposals, repeats, seed):
    base, key = report["control"], report["site"]
    weights = {int(k): w for k, w in report["weights"].items()}
    regions = control.plan["generation"]["kv_regions"]
    site = next(i for i, r in enumerate(regions) if r["name"] == key)
    sessions = {"incumbent": control}
    for d in proposals:
        name = digest(d)[:12]
        sessions[name] = variant(control, policy(base, key, d))
        layout = sessions[name]._bodies[site][1].plan["fragment_layout"]
        print(
            seed,
            name,
            [(len(g["ops"]), g["threads"] // 32) for g in layout["macros"]],
            d["links"],
            flush=True,
        )
        report["candidates"][name] = {"schedule": d, "layout": layout}
    screen = measure(sessions, weights, report["steps"], repeats, seed, exact=True)
    result = select_placement(screen, weights, {k: k for k in sessions})
    winner = min((k for k in sessions if k != "incumbent"), key=result["scores"].get)
    return {
        "measurements": screen,
        "scores": result["scores"],
        "best_mapping": winner,
        "winner": result["winner"],
    }


def alternate_links(mapping):
    """Pair the final layout with one independent change to each link."""
    yield mapping
    for i, link in enumerate(mapping["links"]):
        links = list(mapping["links"])
        links[i] = "cuda" if link == "pdl" else "pdl"
        yield dict(mapping, links=links)


@torch.inference_mode()
def finish(control, report, args):
    base, key = report["control"], report["site"]
    weights = {int(k): w for k, w in report["weights"].items()}
    regions = control.plan["generation"]["kv_regions"]
    seed = report["seed"] + len(report["history"])
    initial = report["candidates"][report["history"][-1]["best_mapping"]]["schedule"]
    result = evaluate(control, report, alternate_links(initial), args.confirm, seed)
    report["connections"] = result
    winner = result["best_mapping"]
    best = report["candidates"][winner]["schedule"]
    # Recheck the weighted result on new token inputs and exercise all dispatch boundaries.
    challenge = policy(base, key, best)
    sessions = {"incumbent": control, winner: variant(control, challenge)}
    checks = set(weights)
    for r in regions[1:]:
        checks.add(max(1, r["start"] - args.steps // 2 - 1))
    held = measure(sessions, checks, args.steps, args.confirm, seed + 1, exact=True)
    selected = select_placement(held, weights, {"incumbent": base, winner: challenge})
    if result["winner"] != selected["winner"]:
        selected.update(winner="incumbent", policy=base)
    report.update(holdout=held, selection=selected, best_policy=challenge, exact=True, best_mapping=winner)
    save(args.output, report)
    if args.candidate_output:
        export_candidate(report, args.candidate_output)
    print("Best mapping", winner, "selected", selected["winner"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--candidate-output",
        type=Path,
        help="Also export the fastest experimental mapping, even if the control wins",
    )
    parser.add_argument("--capacity", type=int, default=8448)
    parser.add_argument("--lengths", type=int, nargs="+", default=[6144, 8192])
    parser.add_argument("--width", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--confirm", type=int, default=11)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=17041)
    args = parser.parse_args()
    if (
        min(args.width, args.rounds, args.repeats, args.confirm, args.steps, *args.lengths) < 1
        or max(args.lengths) + args.steps > args.capacity
    ):
        parser.error("Use positive budgets and reserve enough space for decode")
    if args.output == args.candidate_output:
        parser.error("Keep the experimental policy separate from the measured selection")
    run(args)
