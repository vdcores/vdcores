"""Repeat full-window warp placement, profile and paired comparison on H100."""

import argparse
import json
import sys
from pathlib import Path

import torch
from warp_qwen4_compare import FACTORY, fingerprint, prompts
from warp_qwen4_prefixes import LENGTHS

sys.path.insert(0, str(FACTORY))
from inst_evolve import digest, save
from qwen4.cuda import flow_version
from qwen4.evidence import validate
from qwen4.explore import round_trip
from qwen4.prefix import shared_prefixes
from qwen4.runtime import MAX_CONTEXT, Decoder
from qwen4.tune import evaluate, read
from qwen4.weights import load

REGIONS = [
    [16, 256, 1024],
    [2048, 4096, 8192, 16384, 32768],
    [65536, 131072, 262144],
    [524288, 786432, 1048511],
]


def window(args):
    return [group for group in ([n for n in lengths if n in args.points] for lengths in REGIONS) if group]


def init(p):
    return dict(best=p, stale=0, profiles=[], rounds=[], seen=[digest(p)[:16]], visits={}, rejected={})


def seed(policy, n):
    # The last measured policy also maintains index rows at short positions.
    p = next(v for cut, v in reversed(policy) if n >= cut)
    if "index_lanes" not in p:
        p = dict(p, index_lanes=4, index_tiles=1056, hist_tiles=64)
    return dict(p, flow=p.get("flow", {}))


@torch.inference_mode()
def run(args):
    if (
        not 0 <= args.gain < 1
        or min(args.steps, args.width, args.repeats, args.confirm, args.patience, args.epochs) < 1
    ):
        raise ValueError("Invalid search budget")
    torch.set_num_threads(4)
    base = read(args.parent)
    checkpoint = fingerprint(json.loads((args.model / "model.safetensors.index.json").read_text()))
    if checkpoint != base["checkpoint"]:
        raise ValueError("Checkpoint mismatch")
    inputs = prompts(args.model, LENGTHS)
    groups = window(args)
    start = base["validation"]["policy"]
    warm = read(args.warm) if args.warm else None
    if warm and (warm["checkpoint"] != checkpoint or warm["config"]["groups"] != groups):
        raise ValueError("Mismatched transfer cases")
    parents = [s["best"] for s in warm["states"]] if warm else [seed(start, g[0]) for g in groups]
    config = dict(
        checkpoint=checkpoint,
        parent=digest(start),
        initial=digest(parents),
        backend=flow_version(),
        groups=groups,
        capacity=MAX_CONTEXT,
        seed=args.seed,
        steps=args.steps,
        width=args.width,
        repeats=args.repeats,
        confirm=args.confirm,
        gain=args.gain,
    )
    trials = [read(path) for path in args.trials]
    for report in trials:
        validate(report, config["backend"], checkpoint)
        config.setdefault("trials", []).append(digest(report))
    if args.probe:
        config["probe"] = args.probe
    if args.exchange:
        if not warm:
            raise ValueError("Supply the source policies with --warm for exchange")
        config["exchange"] = True
    if args.resume:
        result = read(args.output)
        if result["config"] != config:
            raise ValueError("Search configuration changed")
        if args.extend:
            for state in result["states"]:
                if args.reprobe:
                    state.setdefault("probes", {})[str(len(state["rounds"]))] = args.reprobe
                state["stale"] = 0
                state.pop("stop", None)
                if args.exchange:
                    state.setdefault("isolate_from", len(state["rounds"]))
        if args.exchange and all("isolate_from" in s for s in result["states"]):
            # Freeze cross-region donors for reproducible restarts even
            # when the search is interrupted halfway through the regions.
            peers = result.setdefault("peers", [s["best"] for s in result["states"]])
            parents = peers + parents
        result.pop("validation", None)
    else:
        # Carry only the schedules between code versions. Profile them
        # afresh and validate against the original pre-transfer policy.
        result = dict(
            checkpoint=checkpoint, config=config, initial=parents, states=[init(p) for p in parents]
        )
    weights = load(args.model)
    torch.cuda.empty_cache()
    m = Decoder(weights, MAX_CONTEXT)
    print("loaded", flush=True)
    available = [n for group in groups if max(group) <= args.through for n in group]
    if not available:
        raise ValueError("No complete group under --through")
    prop = torch.cuda.get_device_properties(0)
    result.setdefault("devices", {})[str(prop.uuid)] = prop.name
    snapshots = shared_prefixes(
        m,
        args.prefix_bank,
        {n: inputs[n] for n in available},
        checkpoint,
        max(16, 2 * args.steps),
        offload=True,
    )
    torch.cuda.empty_cache()
    print("restored", list(snapshots), torch.cuda.mem_get_info(), flush=True)
    for lengths, state in zip(groups, result["states"], strict=True):
        if max(lengths) > args.through:
            save(args.output, result)
            print("Saved complete groups through", max(available))
            return
        subset = {n: snapshots[n] for n in lengths}
        state.pop("stop", None)
        for snap in subset.values():
            snap.resident(True)
        stop = len(state["rounds"]) + args.epochs if args.extend else args.epochs
        while state["stale"] < args.patience and len(state["rounds"]) < stop:
            print("epoch", lengths, len(state["rounds"]), flush=True)
            round_trip(m, state, subset, args, donors=parents if args.exchange else (), trials=trials)
            save(args.output, result)
        for snap in subset.values():
            snap.resident(False)
        torch.cuda.empty_cache()
        state["stop"] = "plateau" if state["stale"] >= args.patience else "budget"
        save(args.output, result)
    # Compare every intermediate logit to the original arithmetic, with
    # enough iterations to cross the index activation boundary at 2051.
    policy = [
        [0 if not i else group[0], state["best"]]
        for i, (group, state) in enumerate(zip(groups, result["states"], strict=True))
    ]
    rows = evaluate(
        m, dict(chosen=policy), snapshots, 16, args.confirm, args.seed + 130027, True, control=start
    )
    result["validation"] = dict(implementation=m.lib.version, policy=policy, rows=rows)
    save(args.output, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", type=Path, default=FACTORY / "results/inst-qwen4-converged-h100.json.gz")
    p.add_argument(
        "--trials",
        type=Path,
        action="append",
        default=[],
        help="Propose edits using paired connection experiments (repeatable)",
    )
    p.add_argument("--warm", type=Path, help="Transfer a prior search over the same length sets")
    p.add_argument(
        "--exchange", action="store_true", help="Try new cuts and transfer placements across inputs"
    )
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--prefix-bank", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--through",
        type=int,
        default=MAX_CONTEXT,
        help="Checkpoint after all complete regions through this prefix",
    )
    p.add_argument("--points", type=int, nargs="+", choices=LENGTHS, default=LENGTHS)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--confirm", type=int, default=7)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--gain", type=float, default=0.0015)
    p.add_argument("--probe", help="Reserve up to half of the first screen for one proposal family")
    p.add_argument("--seed", type=int, default=61257)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--extend", action="store_true")
    p.add_argument(
        "--reprobe", metavar="FAMILY", help="Reserve part of the next restart for a new proposal family"
    )
    args = p.parse_args()
    if args.reprobe and not args.extend:
        p.error("--reprobe requires --resume --extend")
    if args.extend and not args.resume:
        p.error("--extend requires --resume")
    run(args)
