"""Measure connection changes while holding the warp payload and geometry fixed."""

import argparse
import json
import sys
from pathlib import Path
from statistics import median

import torch
from warp_qwen4_compare import FACTORY, fingerprint, prompts
from warp_qwen4_prefixes import LENGTHS

sys.path.insert(0, str(FACTORY))
from inst_evolve import save
from qwen4.cuda import flow_version
from qwen4.explore import prepare, skeleton
from qwen4.prefix import shared_prefixes
from qwen4.runtime import MAX_CONTEXT, Decoder
from qwen4.tune import evaluate, read
from qwen4.weights import load


def alternatives(m, base, shape, jobs, teams):
    calls = skeleton(m, base)
    projections = [c for c in calls if c.name.startswith("mv") and c.n == shape]
    folds = [c for c in calls if c.name.startswith("window")]
    if not projections or not folds or shape % teams or shape // teams <= 4 * jobs:
        raise ValueError("Expected an integral projection with more than four waves")
    if any(str(c.first) in base["flow"] for c in projections + folds):
        raise ValueError("Overlapping parent assignment")

    def patch(calls, **opts):
        change = {str(c.first): opts for c in calls}
        return dict(base, flow={**base["flow"], **change})

    # Use the same workers and tile grid. One control takes no tickets.
    static = dict(fragments={"0": dict(warps=teams)}, blocks=jobs)
    plans = dict(static=patch(projections, **static))
    for stripes in (1, 8):
        for size in (1, 4):
            for waves in (0, 1, 4):
                plans[f"queues-{stripes}-chunk-{size}-waves-{waves}"] = patch(
                    projections, **static, queues={"0": size}, waves=waves, stripes=stripes
                )
    for atomic, key in ((False, "named"), (True, "atomic")):
        plans[key] = patch(folds, link="carry", warps=4, terms=64, convert=True, atomic=atomic)
    return plans


def paired(rows, key, parent):
    result = {}
    for n, row in rows.items():
        durations = row["samples"]
        diff = [1000 * (a - b) for a, b in zip(durations[key], durations[parent], strict=True)]
        result[n] = {"median_us": median(diff), "wins": sum(v < 0 for v in diff)}
    return result


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    version = read(args.parent)
    checkpoint = fingerprint(json.loads((args.model / "model.safetensors.index.json").read_text()))
    if checkpoint != version["checkpoint"]:
        raise ValueError("Wrong model")
    inputs = prompts(args.model, LENGTHS)
    weights = load(args.model)
    torch.cuda.empty_cache()
    m = Decoder(weights, MAX_CONTEXT)
    # The same indexed parent covers the dense identity path and longest cache.
    # Disable early register issue for this matched comparison. Otherwise some
    # arms alone can fill their first register packet before dependency acquire.
    base = dict(version["validation"]["policy"][-1][1], stage_in=False)
    workers = 2 * torch.cuda.get_device_properties(0).multi_processor_count
    arms = alternatives(m, base, 12352, workers, 8)
    snapshots = shared_prefixes(
        m, args.prefix_bank, {n: inputs[n] for n in args.points}, checkpoint, args.steps
    )
    valid = prepare(m, {k: ("connection", v) for k, v in arms.items()}, dict(seen=[], visits={}, rejected={}))
    if valid.keys() != arms.keys():
        raise ValueError("Missing paired measurement")
    rows = evaluate(m, valid, snapshots, args.steps, args.repeats, args.seed, True, control=base)
    if m.flow_workspace.any():
        raise AssertionError("Nonzero counters after replay")
    paired_us = {}
    for k in arms:
        parent = "static" if k.startswith("queues") else ("named" if k == "atomic" else "incumbent")
        result = paired(rows, k, parent)
        paired_us[k] = dict(parent=parent, rows=result)
        print(k, parent, [(n, round(r["median_us"], 1)) for n, r in result.items()])
    save(
        args.output,
        dict(
            backend=flow_version(),
            checkpoint=checkpoint,
            parent=base,
            arms=arms,
            uuid=str(torch.cuda.get_device_properties(0).uuid),
            steps=args.steps,
            repeats=args.repeats,
            seed=args.seed,
            rows=rows,
            paired=paired_us,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--prefix-bank", type=Path, required=True)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--points", type=int, nargs="+", default=[16, 2048, 131072, 1048511], choices=LENGTHS)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--repeats", type=int, default=9)
    p.add_argument("--seed", type=int, default=97247)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
