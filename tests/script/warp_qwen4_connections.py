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
from qwen4 import (
    axes,
    movement,
    registers,
    replica,
    retime,
    span,
    stripe,
    tiling,
    traffic,
)
from qwen4.cuda import flow_version
from qwen4.explore import binding_groups, prepare, skeleton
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


def tile_controls(m, base, workers):
    calls = skeleton(m, base)
    sites = tiling.sites(m, calls)
    joint = next(tiling.teams())
    stream = next(tiling.columns(workers // 2))
    arms, parents = {}, {}
    # A local handoff also owns the former reader. Remove both old owners.
    downstream = {str(calls[i + 1].first) for i, c in enumerate(calls) if str(c.first) in sites["joint"]}

    def add(name, parent="incumbent", mask=None, **layouts):
        flow = base["flow"].copy()
        if "joint" in layouts:
            for pc in downstream:
                flow.pop(pc, None)
        flow.update(tiling.bind(sites, **layouts))
        arms[name] = dict(base, flow=flow)
        if mask is not None:
            arms[name]["mask_columns"] = mask
        parents[name] = parent

    add("joint", joint=joint)
    for name, kwargs in [
        ("cta", dict(sync=0)),
        ("fold-group", dict(sync=1)),
        ("load-group", dict(sync=2)),
        ("linear", dict(interleave=False, sync=1)),
        ("fold-xor", dict(fold=0)),
        ("fold-half", dict(fold=2)),
        ("late", dict(advance=False)),
        ("wide", dict(pack=4)),
        ("scalar", dict(pack=1)),
        ("split", dict(parts=2)),
        ("owner", dict(gather=False)),
    ]:
        add(name, "fold-group" if name == "linear" else "joint", joint=dict(joint, **kwargs))
    add("columns", columns=stream)

    def vary(name, parent="columns", **kwargs):
        add(name, parent, columns=dict(stream, **kwargs))

    vary("no-hint", prefetch=0)
    vary("fine", prefetch=4096)
    vary("stream", handoff=False)
    vary("plain", "no-hint", handoff=False, prefetch=0)
    vary("warp-private", rank=1)
    vary("published", rank=0, publish=True)
    vary("residual", "published", rank=0, publish=True, ahead=7)
    vary("bf16", encoding=0)
    vary("strided", encoding=1)
    vary("broadcast", shuffle=False)
    vary("serial", distribution=1)
    vary("reverse", "serial", distribution=2)
    vary("two", columns=2)
    vary("neighbors", "two", columns=2, consecutive=True)
    vary("gated", "two", columns=2, gated=True)
    vary("four", "two", columns=4)
    vary("cyclic", workers=workers)
    for lanes, prefix in ((1, 0), (8, 0), (1, 1), (8, 1)):
        vary(f"queue-{lanes}-{prefix}", "cyclic", workers=workers, lanes=lanes, prefix=prefix)
    add("combined", "columns", joint=joint, columns=stream)
    for columns in (1, 2, 4, 8, 16):
        add(f"mask-{columns}", mask=columns)
    add("all", "combined", joint=joint, columns=stream, mask=4)
    add("mask-columns", "columns", columns=stream, mask=4)
    return arms, parents


def queue_controls(base, sms):
    """Price the worker cap, queue count and offline prefix independently."""
    sites = {
        k: v
        for k, v in base["flow"].items()
        if v.get("link") == "ranks"
        and v.get("columns") == 1
        and v.get("pair")
        and v.get("rank")
        and v.get("handoff")
        and not v.get("workers")
    }
    if not sites:
        raise ValueError("Expected a full grid of single-column tiles with private ranks")
    arms, parents = {}, {}

    def add(name, parent="incumbent", **delta):
        plan = {k: dict(v, **delta) for k, v in sites.items()}
        arms[name] = dict(base, flow={**base["flow"], **plan})
        parents[name] = parent

    add("stream", handoff=False)
    # Atomic publication replaces the local lookups. Retain the consumer
    # fold and read timing even when the lookup teams disappear.
    add("published", publish=True, rank=0)
    for k in sites:
        cfg = arms["published"]["flow"][k]
        if "sharing" in cfg:
            keep = {a: b for a, b in cfg.pop("sharing").items() if a in ("folders", "gather")}
            if keep:
                cfg["sharing"] = keep
    # 512 independent output tiles and one probability job. At full
    # coverage only terminal claims remain. Keep the static loop as the
    # counterfactual even when all the work has been assigned offline.
    for count in sorted({min(512, sms * n) for n in (1, 2, 3)} | {512}):
        ref = f"static-{count}"
        add(ref, workers=count)
        for lanes in (1, 8, 32):
            for prefix in (0, 1, (513 + count - 1) // count):
                add(
                    f"w{count}-q{lanes}-p{prefix}",
                    ref,
                    workers=count,
                    lanes=lanes,
                    prefix=prefix,
                )
    return arms, parents


def controlled_edits(base):
    """Apply single or joint edits relative to an explicit matched control."""
    arms, parents = {}, {}

    def add(name, parent="incumbent", *, edits=None, **patch):
        ref = base if parent == "incumbent" else arms[parent]
        arms[name] = dict(ref, flow={**ref["flow"], **(edits or {})}, **patch)
        parents[name] = parent

    return arms, parents, add


def reprice_links(arms, parents, joint, sms, prefix=""):
    """Compare the same handoff, publication and worker choices on each new placement."""
    plans, refs = queue_controls(arms[joint], sms)
    count = min(2 * sms, 512)
    for name in ("stream", "published", f"static-{count}", f"w{count}-q8-p1", "static-512", "w512-q1-p1"):
        arms[prefix + name] = plans[name]
        parents[prefix + name] = joint if refs[name] == "incumbent" else prefix + refs[name]


def team_controls(base, sms):
    """Factor hidden work, local publication, and sharing across the outer grid."""
    arms, parents, add = controlled_edits(base)
    group = {k: v for k, v in base["flow"].items() if v.get("link") == "ranks"}
    if not group or any(v.get("warps") != 4 or v.get("sharing") for v in group.values()):
        raise ValueError("Expected a private four-warp projection per rank")

    def place(name, parent="incumbent", **cfg):
        add(name, parent, edits={k: dict(v, sharing=cfg) for k, v in group.items()})

    lookup = dict(teams=4, leader=6)
    overlap = dict(lookup, side=1)
    finish = dict(folders=4, gather=True)
    joint = {**overlap, **finish}
    place("lookup", **lookup)
    place("overlap", "lookup", **overlap)
    place("read", gather=True)
    place("fold", folders=4)
    place("tail", "fold", **finish)
    place("joint", **joint)
    place("late", "joint", **overlap, folders=4)
    place("direct", "joint", **overlap, gather=True)
    place("serial", "joint", **lookup, **finish)
    place("cta", "joint", **joint, whole=True)
    place("striped", "joint", **dict(joint, side=2))
    place("same", "joint", **dict(joint, leader=0))
    for groups in (1, 2, 8):
        place(f"teams-{groups}", "joint", **dict(joint, teams=groups, leader=32 // groups - 2))
    for n in (1, 2):
        place(f"fold-{n}", "joint", **dict(joint, folders=n))
    for key, cfg in (("no-hint", dict(prefetch=0)), ("early", dict(announce=0))):
        add(key, "joint", edits={k: dict(v, sharing=joint, **cfg) for k, v in group.items()})
    reprice_links(arms, parents, "joint", sms, "link-")
    return arms, parents


def read_controls(base, sms):
    """Vary cache retention separately for independent operands and connection choices."""
    arms, parents, add = controlled_edits(base)

    for field, pc, mode, edits in traffic.proposals(base["flow"]):
        add(f"{field}{pc}-{mode}", edits=edits)
    # Measure the read hint at fixed geometry, then retile the same
    # reads. Include next-trip issue on its own and with streaming.
    for threads, blocks in [(0, 0), (128, 8), (192, 4), (256, 3), (320, 2), (384, 3), (512, 2)]:
        ref = "incumbent"
        prefix = ""
        if threads:
            ref = f"t{threads}-b{blocks * sms}"
            prefix = ref + "-"
            add(ref, index_threads=threads, index_tiles=blocks * sms, hist_tiles="cta")
        for mode in ("stream", "ahead", "stream_ahead"):
            add(prefix + mode, ref, index_read=mode)
    for mode in traffic.POLICIES[1:]:
        add("joint-" + mode, "all-" + mode, index_read="stream")
    reprice_links(arms, parents, "joint-no_allocate", sms, "link-")
    return arms, parents


def binding_sites(calls, base):
    """Factor recoding a physical launch from folding its scalar settings."""
    groups = binding_groups(calls, base["flow"])
    arms, parents, add = controlled_edits(base)
    for (indexed, _), group in groups.items():
        if indexed:
            continue
        name = f"pc{next(iter(group))}"
        ref = "incumbent"
        if any(k not in base["flow"] for k in group):
            ref = name + "-runtime"
            add(ref, edits={k: dict(v, bind=[]) for k, v in group.items()})
        for tag, fields in (("all", ["flags", "n", "s"]), ("flags", ["flags"])):
            add(f"{name}-{tag}", ref, edits={k: dict(v, bind=fields) for k, v in group.items()})
    return arms, parents


def binding_controls(calls, base, sms, dense=False):
    """Keep job ownership fixed while moving scalar dispatch into the emitter."""
    arms, parents, add = controlled_edits(base)
    groups = binding_groups(calls, base["flow"])
    full = ["flags", "n", "s"]
    joint = {}
    for indexed, label in ((False, "body"), (True, "sparse")):
        if indexed and dense:
            continue
        same = [g for (index, _), g in groups.items() if index == indexed]
        sites = {k: cfg for g in same for k, cfg in g.items()}
        if not sites:
            continue
        joint.update(sites)
        for fields in (full, ["s"], ["flags"], ["flags", "s"], ["n"]):
            tag = "all" if fields == full else "-".join(fields)
            add(f"{label}-{tag}", edits={k: dict(v, bind=fields) for k, v in sites.items()})
        if indexed:
            for group in same:
                for fields in ([], full, ["s"], ["flags"], ["flags", "s"]):
                    tag = "all" if fields == full else "-".join(fields) or "runtime"
                    add(f"pc{next(iter(group))}-{tag}", edits={k: dict(v, bind=fields) for k, v in group.items()})
    if dense:
        target = "body-all"
    else:
        add("joint", edits={k: dict(v, bind=full) for k, v in joint.items()})
        target = "joint"
    reprice_links(arms, parents, target, sms, "link-")
    return arms, parents


def rank_controls(base, sms, direct):
    """Vary one histogram, scan or publication choice on a fixed input layout."""
    arms, parents, add = controlled_edits(base)
    if direct:
        add("prefix", rank_prefix=True)
        add("warp", rank_warp=True)
        add("prefix-warp", "prefix", rank_prefix=True, rank_warp=True)
        for batch in (2, 4, 8, 16):
            name = f"tiles-{batch}"
            add(name, mask_tiles=batch)
            add(name + "-prefix", name, mask_tiles=batch, rank_prefix=True)
            add(name + "-both", name + "-prefix", mask_tiles=batch, rank_prefix=True, rank_warp=True)
        add("combined", "prefix-warp", mask_tiles=8, rank_prefix=True, rank_warp=True, index_tiles=sms)
    else:
        add("reuse", rank_reuse=True)
        add("vote", mask_vote=True)
        add("combined", "vote", rank_reuse=True, mask_vote=True)
        for batch in (1, 2, 8, 16):
            name = f"tiles-{batch}"
            add(name, mask_tiles=batch)
            add(name + "-reuse", name, mask_tiles=batch, rank_reuse=True)
            add(name + "-both", name + "-reuse", mask_tiles=batch, rank_reuse=True, mask_vote=True)
    reprice_links(arms, parents, "combined", sms, "link-")
    return arms, parents


def timing_controls(base, sms):
    """Reprice the same warp assignment under four different publication scopes."""
    arms, parents, add = controlled_edits(base)
    flow = base["flow"]

    def update(kind, **patch):
        return {pc: dict(v, **patch) for pc, v in flow.items() if v.get("link") == kind}

    for kind in ("ranks", "contract", "joint", "packet"):
        for slot in (1, 2, 3, 4):
            edits = update(kind, announce=slot)
            if kind == "packet":
                edits = {pc: dict(v, announce=slot) for pc, v in flow.items() if v.get("packet")}
            add(f"{kind}-{slot}", edits=edits)
    group = {pc: cfg for pc, cfg in flow.items() if cfg.get("link") == "replica"}
    for groups in (1, 2, 4, 8):
        # At fixed producer count, change the carrier for exactly one tile edge.
        control = f"split-{groups}"
        split = {pc: dict(cfg, warps=16, rows=8 // groups) for pc, cfg in group.items()}
        add(control, edits=split)
        for edge in (("cta",) if groups == 1 else ("arrival", "cluster")):
            for eager in (False, True):
                edits = {pc: retime.finish(cfg, 16, groups, edge, 15, eager) for pc, cfg in group.items()}
                key = f"{edge}-{groups}"
                add(key + ("-early" if eager else ""), key if eager else control, edits=edits)
    add("carry-long", edits=update("carry", terms=128))
    add("carry-long-atomic", "carry-long", edits=update("carry", terms=128, atomic=True))
    add("hold", index_read="hold")
    add("stream_hold", index_read="stream_hold")
    add("combined", "ranks-1", edits=update("carry", terms=128), index_read="stream_hold")
    reprice_links(arms, parents, "combined", sms, "link-")
    return arms, parents


def wave_controls(base, resources, sms):
    """Test wave headroom, counter placement and ownership on the same causal inputs."""
    arms, parents, add = controlled_edits(base)

    groups = sorted(resources.values(), key=lambda g: int(g["sites"][0][1]))
    spare = list(registers.slack(groups, sms))
    for group, cap in spare:
        pc = group["sites"][0][1]
        for step in range((group["registers"] + 7) // 8 * 8 + 8, min(65, cap), 8):
            add(f"pc{pc}-r{step}", edits=registers.bind(base["flow"], [(group, step)]))
        add(f"pc{pc}-fit", edits=registers.bind(base["flow"], [(group, cap)]))
    add("all-fit", edits=registers.bind(base["flow"], spare))

    add("private", hist_tiles="cta")
    for threads in range(128, 513, 64):
        for n in (1, 2, 3, 4, 6, 8):
            add(f"t{threads}-b{n * sms}", index_threads=threads, index_tiles=n * sms, hist_tiles="cta")
    shape = dict(index_threads=256, index_tiles=3 * sms)
    add("split", **shape)
    add("global", "split", hist_tiles=0)
    for tiles in (1, 2, 4, 8, 16):
        ref = "incumbent"
        if tiles != base["mask_tiles"]:
            ref = f"pairs-b{tiles}"
            add(ref, mask_tiles=tiles)
        add(f"vote-b{tiles}", ref, mask_vote=True)
    # Reprice queue bookkeeping with the same geometry and altered register pressure.
    joint = f"t256-b{3 * sms}"
    add("joined", joint, edits=registers.bind(base["flow"], spare), mask_vote=True, mask_tiles=8)
    reprice_links(arms, parents, "joined", sms)
    return arms, parents


def register_controls(base, resources, sms):
    """Reconstruct the original high-register controls for earlier archives."""
    groups = sorted(resources.values(), key=lambda g: int(g["sites"][0][1]))
    hot = [g for g in groups if g["registers"] > 32 and registers.ceiling(g) > 64]
    arms, parents = {}, {}

    def add(name, placements):
        flow = base["flow"]
        delta = registers.bind(flow, placements)
        arms[name] = dict(base, flow={**flow, **delta})
        parents[name] = "incumbent"

    for group in hot:
        pc = group["sites"][0][1]
        for cap in (40, 48, 56, 64, 72, 80, 96):
            if cap <= registers.ceiling(group):
                add(f"pc{pc}-r{cap}", [(group, cap)])
    for i, placements in enumerate(registers.orders(hot, sms)):
        add(f"group-{i}", placements)
    return arms, parents


def movement_controls(m, base, workers):
    """Price issue distance, reader and writer ownership, and publication on the same inputs."""
    calls = skeleton(m, base)
    original = base["flow"]
    candidates = movement.clusters(m, calls, original)
    sites = next(
        v for (slots, d, _, packed), v in candidates.items() if len(slots) > 2 and d == 1 and packed
    )
    arms, parents = {}, {}

    def add(key, parent="incumbent", edits=None, **patch):
        ref = arms.get(parent, base)
        arms[key] = dict(ref, flow={**ref["flow"], **(edits or {})}, **patch)
        parents[key] = parent

    def issue(key, parent="before-sync", **options):
        add(key, parent, movement.issue(sites, **options))

    issue("before-sync", "incumbent")
    for slot in (0, 1, 2, 4):
        issue(f"slot-{slot}", at=slot)
    for size in (1, 2, 3, 5, 6, 8, 12):
        issue(f"size-{size}", amount=size * movement.MIB)
    issue("one-warp", streams=1)
    issue("late-warps", warp=24, streams=8)
    issue("wide", chunk=32768)
    issue("logical", physical=False)
    for (slots, d, _, _), targets in candidates.items():
        if len(slots) > 2 and d > 1:
            add(f"ahead-{d}", edits=movement.issue(targets))
    add("writers", edits=movement.writers(calls, original))
    for w, g, order in ((8, 8, 2), (16, 2, 2), (16, 16, 0), (16, 16, 1), (32, 32, 2)):
        add(f"tail-{w}-{g}-{order}", "writers", movement.writers(calls, original, w, g, order))
    add("joint", "before-sync", movement.writers(calls, original))
    for width, rows in ((4, 2), (8, 1), (8, 2), (8, 4), (16, 4)):
        add(f"rows-{width}-{rows}", index_lanes=width, index_rows=rows)
    for size in (1, 2, 4, 8, 16):
        add(f"pairs-{size}", mask_pairs=True, mask_tiles=size)
    add("combined", "joint", index_rows=2, index_lanes=8, mask_pairs=True, mask_tiles=4)
    routed = {k: v for k, v in original.items() if v.get("link") == "ranks"}
    for name, ref, delta in [
        ("stream", "combined", dict(handoff=False)),
        ("published", "combined", dict(publish=True, rank=0)),
        ("cyclic", "combined", dict(workers=workers)),
        ("queue", "cyclic", dict(workers=workers, lanes=1, prefix=0)),
        ("queues", "cyclic", dict(workers=workers, lanes=8, prefix=1)),
    ]:
        add(name, ref, {k: dict(v, **delta) for k, v in routed.items()})
    return arms, parents


def issuer_controls(m, base, workers):
    """Separate launch width, fold placement, and hint coverage."""
    sms = workers // 2
    sites = list(tiling.followers(m, skeleton(m, base)))
    arms, parents = {}, {}

    def add(name, parent="incumbent", **options):
        assignment = tiling.issue(sites, sms, **options)
        arms[name] = dict(base, flow={**base["flow"], **assignment})
        parents[name] = parent

    add("half-grid", scope=0, transpose=False, chunk=0)
    add("pair-sync", "half-grid", transpose=False, chunk=0)
    add("lane-order", "pair-sync", chunk=0)
    for route in ("odd", "even", "sm", "cta"):
        add(route, "lane-order", route=route)
        add(f"{route}-8", route, route=route, chunk=8192)
        add(f"{route}-4", f"{route}-8", route=route, chunk=4096)
        add(f"{route}-forward", route, route=route, late=False)
        add(f"{route}-last", route, route=route, warp=15)
    add("unpacked", "odd", physical=False)
    add("cta-sync", "odd", scope=0)
    add("group-4", "odd", scope=4)
    add("linear-order", "odd", transpose=False)
    add("late-read", "odd", stage=False)
    add("narrow", "odd", warps=8)
    add("wide", "odd", warps=32)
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


def factor_restart(version, region):
    """Separate changes to a repeated placement from changes to each input geometry."""
    if "peers" not in version or not 0 <= region < len(version["states"]):
        raise ValueError("Choose a region from a resumed search")
    state = version["states"][region]
    return factor_promotion(version["peers"][region], state["rounds"][state["isolate_from"] :])


def factor_first(version, region):
    """Separate a promotion before the first regional exchange."""
    state = version["states"][region]
    return factor_promotion(version["initial"][region], state["rounds"][: state.get("isolate_from")])


def factor_promotion(base, rounds):
    step = next((r for r in rounds if r.get("promotion")), None)
    if step is None:
        raise ValueError("No promotion in the requested interval")
    target = step["candidates"][step["promotion"]][1]

    def placements(options):
        return {pc: (cfg.get("link"), cfg.get("length", 1)) for pc, cfg in options["flow"].items()}

    if placements(base) != placements(target):
        raise ValueError("Changed ownership cannot be separated at individual sites")

    def groups(options):
        out = {}
        for k, v in options.items():
            if k == "flow":
                for pc, cfg in v.items():
                    out.setdefault("site." + cfg.get("link", "direct"), {})[pc] = cfg
            elif k == "tile_warps":
                for shape, width in v.items():
                    out["width." + shape] = width
            else:
                out.setdefault("options", {})[k] = v
        return out

    a, b = groups(base), groups(target)
    if a.keys() != b.keys():
        raise ValueError("Missing layout or width assignment")
    axes = sorted(k for k in a if a[k] != b[k])
    if not 1 <= len(axes) <= 6:
        raise ValueError("Factor one to six simultaneous edits")
    arms = {}
    for n in range(1, len(axes) + 1):
        for fields in combinations(axes, n):
            merged = {k: b[k] if k in fields else v for k, v in a.items()}
            flow = {pc: cfg for k, v in merged.items() if k.startswith("site.") for pc, cfg in v.items()}
            options = dict(merged["options"], flow=flow)
            if "tile_warps" in target:
                options["tile_warps"] = {k[6:]: v for k, v in merged.items() if k.startswith("width.")}
            arms["+".join(fields)] = options
    assert options == target
    return base, arms, dict.fromkeys(arms, "incumbent")


def marginals(version, region):
    """Price each edit alone and each omission in O(number of edits) replays."""
    from qwen4.evidence import changes, revise

    step = next((s for s in version["states"][region]["rounds"] if s.get("promotion")), None)
    if step is None:
        raise ValueError("Select a region with a promotion")
    base = version["initial"][region]
    target = step["candidates"][step["promotion"]][1]
    if base["flow"].keys() != target["flow"].keys():
        raise ValueError("Marginals require identical placement boundaries")
    # Tie identical edits at repeated sites. Register keys are absolute
    # instruction offsets, so compare those relative to the owning cut.
    edits = {}
    names = {}

    def signature(pc, k, value):
        if k == "registers" and isinstance(value, dict):
            value = {int(addr) - int(pc): cap for addr, cap in value.items()}
        return json.dumps(value, sort_keys=True)

    for pc in sorted(base["flow"], key=int):
        a, b = base["flow"][pc], target["flow"][pc]
        if a.get("length", 1) != b.get("length", 1):
            raise ValueError("Marginals require identical placement boundaries")
        for k in sorted(changes(a, b)):
            group = k, signature(pc, k, a.get(k)), signature(pc, k, b.get(k))
            name = names.setdefault(group, f"{k}-{pc}")
            edits.setdefault(name, []).append((pc, k))
    for k in sorted(changes(base, target).keys() - {"flow"}):
        edits[k] = [(None, k)]

    def apply(src, dst, fields):
        out = dict(src, flow=src["flow"].copy())
        for pc, field in fields:
            a, b = (src, dst) if pc is None else (src["flow"][pc], dst["flow"][pc])
            patch = {field: changes(a, b)[field]}
            if pc is None:
                out = revise(out, patch)
            else:
                out["flow"][pc] = revise(out["flow"][pc], patch)
        return out

    arms, parents = {"full": target}, {"full": "incumbent"}
    for name, fields in edits.items():
        arms["only-" + name] = apply(base, target, fields)
        arms["omit-" + name] = apply(target, base, fields)
        parents["only-" + name] = "incumbent"
        parents["omit-" + name] = "full"
    return base, arms, parents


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
    binding = next((v for v in (args.teams, args.bind_sites, args.bindings) if v is not None), None)
    factor = any(
        x is not None for x in (args.factor_restart, args.factor_first, args.marginals, args.isolate_region, binding)
    )
    dense = factor and max(args.points) + args.steps <= 2051
    if not factor:
        base = dict(version["validation"]["policy"][-1][1], stage_in=False)
    workers = 2 * torch.cuda.get_device_properties(0).multi_processor_count
    if args.factor_restart is not None:
        base, arms, parents = factor_restart(version, args.factor_restart)
    elif args.factor_first is not None:
        base, arms, parents = factor_first(version, args.factor_first)
    elif args.isolate or args.isolate_region is not None:
        region = args.isolate_region if args.isolate_region is not None else len(version["peers"]) - 1
        if not 0 <= region < len(version["peers"]):
            raise ValueError("Choose a region from a resumed search")
        base = version["peers"][region]
        arms, parents = isolate(base, version["validation"]["policy"][region][1])
    elif args.coupled:
        base = version["validation"]["policy"][-1][1]
        arms, parents = coupled(base, workers)
    elif args.marginals is not None:
        base, arms, parents = marginals(version, args.marginals)
    elif binding is not None:
        policies = version["validation"]["policy"]
        if not 0 <= binding < len(policies):
            raise ValueError("Binding region outside the measured policy")
        base = policies[binding][1]
        info = registers.inspect(m, base)
        calls = skeleton(m, base)
        if args.teams is not None:
            arms, parents = team_controls(base, workers // 2)
        elif args.bind_sites is not None:
            arms, parents = binding_sites(calls, base)
        else:
            arms, parents = binding_controls(calls, base, workers // 2, dense)
    elif args.refine:
        direct = args.refine == "direct"
        base = version["validation"]["policy"][1 if direct else -1][1]
        arms, parents = rank_controls(base, workers // 2, direct)
    elif args.timing:
        base = version["validation"]["policy"][-1][1]
        info = registers.inspect(m, base)
        arms, parents = timing_controls(base, workers // 2)
    elif args.reads:
        base = version["peers"][-1] if "peers" in version else version["validation"]["policy"][-1][1]
        arms, parents = read_controls(base, workers // 2)
    elif args.queue_costs:
        base = version["validation"]["policy"][-1][1]
        arms, parents = queue_controls(base, workers // 2)
    elif args.registers or args.waves:
        base = version["validation"]["policy"][-1][1]
        info = registers.inspect(m, base)
        generate = wave_controls if args.waves else register_controls
        arms, parents = generate(base, info, workers // 2)
    elif args.movement:
        base = version["validation"]["policy"][-1][1]
        arms, parents = movement_controls(m, base, workers)
    elif args.issuers:
        base = version["validation"]["policy"][-1][1]
        arms, parents = issuer_controls(m, base, workers)
    elif args.tiles:
        base = version["validation"]["policy"][-1][1]
        arms, parents = tile_controls(m, base, workers)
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
    rows = evaluate(
        m, valid, snapshots, args.steps, args.repeats, args.seed, True, control=base, dense=dense
    )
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
            **(
                dict(
                    sms=workers // 2,
                    resources={
                        "incumbent": info,
                        **{key: registers.inspect(m, options) for key, options in arms.items()},
                    },
                )
                if args.registers or args.waves or args.timing or binding is not None
                else {}
            ),
            **({"dense": dense} if factor else {}),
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
        "--queue-costs", action="store_true", help="Factor worker count, queue count and offline coverage"
    )
    group.add_argument(
        "--isolate", action="store_true", help="Separate field changes in the last region after restart"
    )
    group.add_argument(
        "--isolate-region", type=int, metavar="REGION", help="Separate field changes in a region after restart"
    )
    group.add_argument(
        "--marginals", type=int, metavar="REGION", help="Test each edit alone and omitted from a promotion"
    )
    group.add_argument(
        "--teams", type=int, metavar="REGION", help="Compare local sharing and launch connections"
    )
    group.add_argument(
        "--bind-sites", type=int, metavar="REGION", help="Separate launch replacement from scalar binding"
    )
    group.add_argument(
        "--bindings", type=int, metavar="REGION", help="Compare static and runtime dispatch on a placement"
    )
    group.add_argument(
        "--refine", choices=("direct", "published"), help="Compare cutoff selection on local and global tiles"
    )
    group.add_argument(
        "--timing", action="store_true", help="Compare issue points, CTA arrivals and cluster handoffs"
    )
    group.add_argument(
        "--reads", action="store_true", help="Measure cache policy at fixed placement and after retiling"
    )
    group.add_argument(
        "--waves", action="store_true", help="Price grid headroom and private vs shared updates"
    )
    group.add_argument(
        "--registers", action="store_true", help="Price register budgets with fixed CTA ownership"
    )
    group.add_argument(
        "--movement",
        action="store_true",
        help="Measure cross-cut loads, distributed writes and sparse pair publication",
    )
    group.add_argument(
        "--tiles", action="store_true", help="Measure in-CTA handoffs, lane packets and issue edges"
    )
    group.add_argument(
        "--issuers",
        action="store_true",
        help="Reprice subgroup barriers and cross-cut physical weight hints",
    )
    group.add_argument(
        "--factor-first",
        type=int,
        choices=range(4),
        help="Retime all subsets of the first promoted placement before a regional restart",
    )
    group.add_argument(
        "--factor-restart",
        type=int,
        choices=range(4),
        help="Factor the first promotion after a regional restart",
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
