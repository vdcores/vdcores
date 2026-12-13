"""Measure connection changes while holding the warp payload and geometry fixed."""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path
from statistics import median

import torch
from warp_qwen4_compare import FACTORY, fingerprint, prompts
from warp_qwen4_prefixes import LENGTHS

sys.path.insert(0, str(FACTORY))
from inst_evolve import save
from qwen4 import axes, replica, span, stripe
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


def replicas(m, base, workers):
    """Isolate duplicated compute from operand issue, transfers and worker count."""
    calls = skeleton(m, base)
    types = {"ranks": [], "stripe": [], "contract": [], "replica": [], "frontier": []}
    for i, c in enumerate(calls):
        if stripe.rank_cut(m, calls[i : i + 6]):
            types["ranks"].append(i)
        if stripe.cut(m, calls[i : i + 4]):
            types["stripe"].append(i)
        if replica.private(m, calls[i : i + 2]):
            types["replica"].append(i)
        if replica.contract(m, c):
            types["contract"].append(i)
    for i, end, _ in replica.frontiers(m, calls):
        if end - i == 4:
            types["frontier"].append(i)
    if tuple(map(len, types.values())) != (40, 40, 81, 30, 10):
        raise ValueError("Missing a placement family in this parent")
    arms, parents = {}, {}

    def arm(name, config, parent="incumbent", **opts):
        flow = base["flow"].copy()
        configs = config if isinstance(config, list) else [config]
        for cfg in configs:
            for i in types[cfg["link"]]:
                for c in calls[i : i + cfg.get("length", 1)]:
                    flow.pop(str(c.first), None)
                flow[str(calls[i].first)] = cfg
        arms[name] = dict(base, flow=flow, **opts)
        parents[name] = parent

    sms = workers // 2
    back = next(stripe.placements(False, sms))
    material = dict(back, repeat=False, ahead=0)
    arm("groups", material)
    arm("publish-early", dict(material, ahead=3), "groups")
    arm("repeat", dict(back, ahead=0), "groups")
    arm("repeat-residual", dict(back, ahead=1), "repeat")
    arm("repeat-probability", dict(back, ahead=2), "repeat")
    arm("repeat-scales", dict(back, ahead=4), "repeat")
    arm("repeat-all", back, "repeat")
    arm("wait", back, "repeat-all", preload_dn=False)
    arm("serial", dict(back, load=-1), "repeat-all")
    arm("front-8", dict(back, front=8), "repeat-all")
    arm("back-2", dict(back, warps=2), "repeat-all")
    arm("reorder", dict(back, order=2), "repeat-all")
    arm("two-fold", dict(back, direct=False), "repeat-all")
    ranks = next(stripe.placements(True, sms))
    arm("defer", dict(back, ahead=5, moment=2), "repeat-all")
    arm("rank-cta", ranks, "defer")
    arm("rank-warp", dict(ranks, rank=1), "rank-cta")
    for name, plan, control in (("group", back, "repeat-all"), ("rank", ranks, "rank-cta")):
        static = name + "-cyclic"
        arm(static, dict(plan, workers=workers), control)
        for lanes in (1, 8):
            for prefix in (0, 1):
                arm(
                    f"{name}-q{lanes}-p{prefix}",
                    dict(plan, workers=workers, lanes=lanes, prefix=prefix),
                    static,
                )
    joint = dict(link="frontier", length=4, warps=1, early=True, band=110, reverse=False)
    arm("coissue", joint)
    arm("coissue-reverse", dict(joint, reverse=True), "coissue")
    arm("coissue-8", dict(joint, warps=8), "coissue")
    contract = dict(link="contract", warps=32, fold=2, stage=True)
    arm("contract", contract)
    arm("fold-1", dict(contract, fold=1), "contract")
    arm("fold-4", dict(contract, fold=4), "contract")
    private = dict(link="replica", length=2, warps=8, rows=2, offset=0, advance=True, early=True)
    arm("history-reuse", private)
    for offset in (2, 6, 8):
        arm(f"history-offset-{offset}", dict(private, offset=offset), "history-reuse")
    arm("delayed-products", dict(private, advance=False), "history-reuse")
    arm("all", [joint, back, contract, private])
    arm("all-rank", [joint, ranks, contract, private], "all")
    return arms, parents


def interactions(base, workers):
    """Repeat interventions on the current assignments, including joint changes."""
    arms, parents = {}, {}

    def edit(name, link, parent="incumbent", **delta):
        # A new plateau can omit an entire implementation. Its dependent
        # comparisons are then unavailable as well.
        if parent != "incumbent" and parent not in arms:
            return
        ref = arms.get(parent, base)
        flow = ref["flow"].copy()
        sites = [k for k, c in flow.items() if c.get("link") == link]
        if not sites:
            return
        for k in sites:
            flow[k] = dict(flow[k], **delta)
        arms[name] = dict(ref, flow=flow)
        parents[name] = parent

    # The fold handoff and the shared maximum have different synchronization
    # scopes. Measure each contrast separately at each degree of warp sharing.
    for offset in (0, 4, 8):
        shared = f"offset-{offset}"
        edit(shared, "stage", offset=offset)
        for atomic in (False, True):
            carry = f"{shared}-carry-{int(atomic)}"
            edit(carry, "carry", f"{shared}-carry-0" if atomic else shared, atomic=atomic)
            edit(carry + "-reduce", "retain", carry, atomic=False)
    limit = min((c["warps"] for c in base["flow"].values() if c.get("link") == "replica"), default=0)
    for offset in (2, 4, 6, 8, 12, 16, 24, 28):
        if offset > limit:
            continue
        for advance in (False, True):
            name = f"team-{offset}"
            parent = name if advance else "incumbent"
            edit(name + ("-early" if advance else ""), "replica", parent, offset=offset, advance=advance)
    for link in ("reuse", "ranks"):
        static = link + "-cyclic"
        edit(static, link, workers=workers)
        for queues in (1, 8):
            for prefix in (0, 1):
                edit(f"{link}-q{queues}-p{prefix}", link, static, lanes=queues, prefix=prefix)
    return arms, parents


def ablations(m, base, workers):
    sites = axes.sites(m, skeleton(m, base), base["flow"], workers // 2)
    arms, parents = {}, {}

    def add(name, plan, parent="incumbent"):
        arms[name] = dict(base, flow={**base["flow"], **plan})
        parents[name] = parent

    for kinds, plan in axes.combinations(sites):
        add("-".join(kinds), plan)

    def vary(kind, name, parent=None, **kwargs):
        cfg = dict(next(axes.layouts(kind)), **kwargs)
        add(name, axes.assign(sites, kind, cfg), parent or kind)

    vary("tree", "one", parts=1, order=0, warps=8)
    vary("tree", "four", parts=4, warps=32)
    vary("tree", "keep", keep=True)
    vary("tree", "contiguous", order=0)
    vary("tree", "gather", gather=True)
    vary("vector", "scalar", pack=1)
    vary("vector", "wide", pack=4)
    vary("vector", "split", split=2)
    vary("vector", "late", advance=False)
    vary("pair", "arrival", rank=0, publish=True)
    vary("pair", "published", "arrival", rank=0, publish=True, ahead=7)
    vary("pair", "defer", moment=2)
    vary("pair", "scores", flip=False)
    vary("pair", "narrow", width=4)
    vary("pair", "cyclic", workers=workers)
    for lanes in (1, 8):
        for prefix in (0, 1):
            vary("pair", f"queue-{lanes}-{prefix}", "cyclic", workers=workers, lanes=lanes, prefix=prefix)
    vary("signal", "coefficient", residual=1)
    vary("signal", "wait", residual=0, early=False)
    plan = axes.assign(sites, "signal", next(axes.layouts("signal")))
    add("stream", {pc: v for pc, v in plan.items() if v.get("packet")})
    parents["signal"] = "stream"
    return arms, parents


def coupled(base, workers):
    """Retime moves on the evolved schedule. Hold the neighboring regions fixed."""
    arms, parents = {}, {}

    def patch(name, link, parent="incumbent", **edits):
        source = arms.get(parent, base)
        delta = {pc: dict(v, **edits) for pc, v in source["flow"].items() if v.get("link") == link}
        if not delta or (parent != "incumbent" and parent not in arms):
            return
        arms[name] = dict(source, flow={**source["flow"], **delta})
        parents[name] = parent

    if any(v.get("pair") for v in base["flow"].values()):
        for g in (16, 8, 4):
            team = f"team-{g}"
            patch(team, "ranks", front=g)
            patch(team + "-private", "ranks", team, rank=1)
            patch(team + "-arrival", "ranks", team, rank=0, publish=True, ahead=7)
            patch(team + "-narrow", "ranks", team, warps=2)
            patch(team + "-staged", "ranks", team, direct=False)
        for when in (0, 1, 2):
            patch(f"issue-{when}", "ranks", moment=when)
            patch(f"issue-{when}-late", "ranks", f"issue-{when}", ahead=0)
        patch("cycle", "ranks", workers=workers)
        for chunk in (1, 4, 16):
            patch(f"tickets-{chunk}", "ranks", "cycle", lanes=8, chunk=chunk, prefix=1)
    for pp in (False, True):
        # All four handoffs preserve the same input and reduction tree.
        anchor = f"signal-{int(pp)}"
        patch(anchor, "carry", signal=pp)
        for atomic in (False, True):
            stage = f"{anchor}-atomic-{int(atomic)}"
            patch(stage, "carry", anchor, atomic=atomic)
            patch(stage + "-max", "retain", stage, atomic=True)
    for pack in (1, 2, 4):
        anchor = f"lanes-{pack}"
        patch(anchor, "vector", pack=pack)
        for degree in (1, 2, 4):
            patch(f"{anchor}-split-{degree}", "tree", anchor, parts=degree, warps=degree * 8)
    return arms, parents


def isolate(base, target):
    """Factor a restart winner into changes of shared placement fields at the same cuts."""
    a, b = base["flow"], target["flow"]
    if (
        a.keys() != b.keys()
        or base.keys() != target.keys()
        or any(a[pc].keys() != v.keys() or a[pc].get("link") != v.get("link") for pc, v in b.items())
    ):
        raise ValueError("Changed partition or implementation")
    fields = {(None, k) for k in base if k != "flow" and base[k] != target[k]}
    fields.update((v.get("link", "direct"), k) for pc, v in b.items() for k in v if v[k] != a[pc][k])
    if not 1 <= len(fields) <= 6:
        raise ValueError("Expected one to six changed fields")
    axes = sorted(fields, key=lambda pair: (pair[0] or "", pair[1]))
    arms = {}
    for size in range(1, len(axes) + 1):
        for edits in combinations(axes, size):
            flow = {
                pc: {k: b[pc][k] if (v.get("link", "direct"), k) in edits else x for k, x in v.items()}
                for pc, v in a.items()
            }
            patch = {k: target[k] for link, k in edits if link is None}
            name = "+".join(f"{link}.{k}" if link else k for link, k in edits)
            arms[name] = dict(base, flow=flow, **patch)
    return arms, dict.fromkeys(arms, "incumbent")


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
    if args.isolate:
        base = version["peers"][-1]
        arms, parents = isolate(base, version["validation"]["policy"][-1][1])
    elif args.coupled:
        base = version["validation"]["policy"][-1][1]
        arms, parents = coupled(base, workers)
    elif args.axes:
        base = version["validation"]["policy"][-1][1]
        arms, parents = ablations(m, base, workers)
    elif args.interactions:
        base = version["validation"]["policy"][-1][1]
        arms, parents = interactions(base, workers)
        if not arms:
            raise ValueError("The policy exposes no supported interactions")
    elif args.replicas:
        base = version["validation"]["policy"][-1][1]
        arms, parents = replicas(m, base, workers)
    elif args.masks:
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
    trial = dict(seen=[], visits={}, rejected={})
    valid = prepare(m, {k: ("connection", v) for k, v in arms.items()}, trial)
    if valid.keys() != arms.keys():
        raise ValueError(f"Missing paired measurement {trial['rejected']}")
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
    group.add_argument(
        "--isolate", action="store_true", help="Separate field changes in the last region after restart"
    )
    group.add_argument("--coupled", action="store_true", help="Retime interacting choices at a plateau")
    group.add_argument(
        "--axes", action="store_true", help="Vary output and reduction partitions and their connections"
    )
    group.add_argument("--interactions", action="store_true", help="Reprice the edges in an evolved plan")
    group.add_argument("--replicas", action="store_true", help="Measure warp replication and issue scopes")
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
