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
from qwen4 import span, stripe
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


def spans(m, base, workers):
    """Paired cuts and issue scopes on the same graph, including the side branch."""
    calls = skeleton(m, base)
    groups = {}
    for i, call in enumerate(calls):
        for length in (1, 2):
            kind = span.form(m, calls[i : i + length])
            if kind:
                groups.setdefault(kind, []).append(str(call.first))
        if call.s == 2 and base["flow"].get(str(call.first), {}).get("packet"):
            groups.setdefault("operand", []).append(str(call.first))

    arms, parents = {}, {}

    def arm(name, kind, config, parent="incumbent"):
        flow = base["flow"].copy()
        for pc in groups[kind]:
            if config is None:
                del flow[pc]
            else:
                flow[pc] = config
        arms[name] = dict(base, flow=flow)
        parents[name] = parent

    # Same output ownership, successive changes to the warp lifetime.
    fold = dict(link="local", length=2, warps=2, tiles=1, stage=0, direct=True)
    arm("cta", "local", fold)
    arm("cta-l2", "local", dict(fold, stage=1), "cta")
    arm("cta-register", "local", dict(fold, stage=2), "cta")
    arm("cta-smem", "local", dict(fold, stage=2, direct=False), "cta-register")
    arm("global-arrival", "local", dict(link="tile", length=2, width=32))
    hist = dict(link="history", warps=8, early=False, advance=False, reverse=False)
    arm("history", "history", hist)
    arm("history-load", "history", dict(hist, early=True), "history")
    arm("history-dot", "history", dict(hist, early=True, advance=True), "history-load")
    packed = dict(packet=True, warps=8, band=110, early=True)
    arm("unpack", "operand", packed)
    for mask in (1, 2, 3):
        arm(f"operand-{mask}", "operand", dict(packed, residual=mask), "unpack")

    # The same 512 primary and 2048 side tiles, including interleaved
    # independent CTAs and warps of a partially synchronized CTA.
    arm("separate", "interleave", None)
    shared = dict(link="interleave", length=2, warps=8, side=-1, order=0, cta=True, early=False)
    arm("block-publish", "interleave", shared, "separate")
    arm("warp-publish", "interleave", dict(shared, cta=False), "block-publish")
    for side in (0, 1, 2, 4):
        arm(f"side-{side}", "interleave", dict(shared, side=side, cta=False), "warp-publish")
    arm("reorder", "interleave", dict(shared, side=2, cta=False, order=2), "side-2")
    tile = dict(link="tile", length=2, width=32)
    arm("tile", "interleave", tile, "separate")
    for stripes in (1, 8):
        for chunk in (1, 4):
            arm(
                f"ticket-{stripes}-{chunk}",
                "interleave",
                dict(tile, queues={"0": chunk}, stripes=stripes, blocks=workers),
                "tile",
            )
    # Repeat with an unchanged launch grid. Idle workers still return a
    # terminal ticket. Contrast this with the capped grid above.
    for stripes in (1, 8):
        arm(f"full-{stripes}", "interleave", dict(tile, queues={"0": 1}, stripes=stripes), "tile")
    phase = dict(link="grid", length=2, blocks=workers // 2)
    arm("phase", "interleave", phase, "tile")
    arm("phase-atomic", "interleave", dict(phase, link="atomic"), "phase")
    for stripes in (1, 8):
        arm(f"phase-ticket-{stripes}", "interleave", dict(phase, queues={"0": 1}, stripes=stripes), "phase")
    groups["carry"] = [pc for pc, conf in base["flow"].items() if conf.get("link") == "carry"]
    if not groups["carry"]:
        raise ValueError("Expected a carry handoff for the scope comparison")
    carry = dict(link="carry", warps=4, terms=64, convert=False, broadcast=False)
    arm("carry-named", "carry", dict(carry, atomic=False))
    arm("carry-atomic", "carry", dict(carry, atomic=True), "carry-named")
    return arms, parents


def stripes(m, base, workers):
    """Match payloads and grid sizes when isolating ticket overhead."""
    calls = skeleton(m, base)
    cuts = [i for i in range(len(calls)) if stripe.cut(m, calls[i : i + 4])]
    scans = [
        i
        for i, c in enumerate(calls)
        if stripe.form(m, c) == "reuse" and stripe.form(m, calls[i + 1]) == "retain"
    ]
    if len(cuts) != 40 or len(scans) != 10:
        raise ValueError("Expected the two independent projections and packed scan")
    arms, parents = {}, {}

    def arm(name, parent="incumbent", *, cut=None, tile=None, fold=None, **opts):
        flow = base["flow"].copy()
        if cut:
            for i in cuts:
                for c in calls[i : i + 4]:
                    flow.pop(str(c.first), None)
                flow[str(calls[i].first)] = cut
        for i in scans:
            for c, cfg in zip(calls[i : i + 2], (tile, fold), strict=True):
                if cfg:
                    flow[str(c.first)] = cfg
        arms[name] = dict(base, flow=flow, **opts)
        parents[name] = parent

    middle = dict(link="stripe", length=4, front=8, warps=2, rows=8, moment=0)
    reuse = dict(link="reuse", heads=2, rows=2, warps=4, reverse=True)
    keep = dict(link="retain", copies=1, atomic=False)
    arm("early", cut=dict(middle, rows=16))
    for n in (0, 2, 4, 6, 8, 9, 10, 12, 14):
        arm(f"rows-{n}", "early", cut=dict(middle, rows=n))
    for t in (1, 2):
        arm(f"issue-{t}", "rows-8", cut=dict(middle, moment=t))
    arm("stream", "rows-8", cut=middle, preload_dn=False, early_dn=False)
    arm("retain", fold=keep)
    arm("atomic-max", "retain", fold=dict(keep, atomic=True))
    for copies in (2, 4, 8):
        arm(f"replicate-{copies}", "retain", fold=dict(keep, copies=copies))
    arm("reuse", tile=reuse)
    for h, t in ((1, 1), (4, 2), (8, 1), (2, 4), (1, 8)):
        arm(f"tile-{h}-{t}", "reuse", tile=dict(reuse, heads=h, rows=t))
    arm("reverse", "reuse", tile=dict(reuse, reverse=False))
    arm("joint", tile=reuse, fold=keep, cut=middle)
    for stage, key, cfg, orig in (("fold", "cut", middle, "rows-8"), ("pairs", "tile", reuse, "reuse")):
        fixed = stage + "-cyclic"
        arm(fixed, orig, **{key: dict(cfg, workers=workers)})
        for lanes in (1, 8):
            for prefix in (0, 1):
                arm(
                    f"{stage}-q{lanes}-p{prefix}",
                    fixed,
                    **{key: dict(cfg, workers=workers, lanes=lanes, prefix=prefix)},
                )
    return arms, parents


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
    if args.masks:
        base = version["validation"]["policy"][-1][1]
        arms, parents = {}, {}
        for direct in (8192, 0):
            for batch in (0, 1, 2, 4, 8, 16):
                name = f"limit{direct}-batch{batch}"
                arms[name] = dict(base, direct_groups=direct, mask_tiles=batch)
                parents[name] = f"limit{direct}-batch0" if batch else "incumbent"
    elif args.stripes:
        base = version["validation"]["policy"][-1][1]
        arms, parents = stripes(m, base, workers)
    elif args.spans:
        base = version["validation"]["policy"][-1][1]
        arms, parents = spans(m, base, workers)
    else:
        arms = alternatives(m, base, 12352, workers, 8)
        parents = {
            k: "static" if k.startswith("queues") else ("named" if k == "atomic" else "incumbent")
            for k in arms
        }
    snapshots = shared_prefixes(
        m,
        args.prefix_bank,
        {n: inputs[n] for n in args.points},
        checkpoint,
        args.steps,
        offload=len(args.points) > 4,
    )
    valid = prepare(m, {k: ("connection", v) for k, v in arms.items()}, dict(seen=[], visits={}, rejected={}))
    if valid.keys() != arms.keys():
        raise ValueError("Missing paired measurement")
    rows = evaluate(m, valid, snapshots, args.steps, args.repeats, args.seed, True, control=base)
    if m.flow_workspace.any():
        raise AssertionError("Nonzero counters after replay")
    paired_us = {}
    for k in arms:
        parent = parents[k]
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
    group = p.add_mutually_exclusive_group()
    group.add_argument("--masks", action="store_true", help="Measure direct scans and global arrivals")
    group.add_argument("--stripes", action="store_true", help="Measure cross-cut tiles and ticket overhead")
    group.add_argument("--spans", action="store_true", help="Measure nested folds, issue and warp ownership")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--prefix-bank", type=Path, required=True)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--points", type=int, nargs="+", default=[16, 2048, 131072, 1048511], choices=LENGTHS)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--repeats", type=int, default=9)
    p.add_argument("--seed", type=int, default=97247)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
