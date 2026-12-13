"""Retile the continuation of a reduction and retime outstanding grid issues."""

from collections import defaultdict
from itertools import product

from . import replica


def finish(cfg, width, groups, edge, owner, eager):
    """Choose a warp to continue an ordered tile. Keep any independent read hints."""
    result = dict(
        cfg, length=3, finish=edge, owner=owner, eager=eager, warps=width, rows=128 // (groups * width)
    )
    result["offset"] = min(cfg["offset"], width - 4)
    if "at" in cfg.get("hint", {}):
        hint = cfg["hint"]
        start = min(hint.get("warp", 0), width - 1)
        result["hint"] = dict(hint, warp=start, streams=min(width - start, hint.get("streams", width)))
    # The earlier register limit was priced for a different instruction stream.
    result.pop("registers", None)
    return result


def continuations(m, calls, flow, sms):
    sites = {}
    for i, c in enumerate(calls):
        pc = str(c.first)
        cfg = flow.get(pc, {})
        if replica.continuation(m, calls[i : i + 3]):
            sites[pc] = (
                cfg
                if cfg.get("link") == "replica"
                else dict(link="replica", offset=0, early=False, advance=True)
            )
    if not sites:
        return
    # Try the closest complete wave first. The whole tile may also run on one
    # CTA. Only a grid of independent arrivals can exceed portable DSM size.
    sizes = sorted((1, 2, 4, 8, 16, 32), key=lambda n: abs(n * 32 - sms))
    for groups in sizes:
        for w in (16, 32, 8, 4):
            if not 1 <= 128 // (groups * w) <= 16:
                continue
            edges = ("cta",) if groups == 1 else ("arrival", "cluster") if groups <= 8 else ("arrival",)
            for eager, owner, edge in product((False, True), (w - 1, 0), edges):
                yield edge, {k: finish(v, w, groups, edge, owner, eager) for k, v in sites.items()}


def issue_points(cfg):
    return cfg.get("packet") or cfg.get("link") in ("joint", "contract", "ranks", "stripe")


def groups(flow, info, compiled):
    """Keep the same issue site separate when a different grid follows it."""
    owners = {pc: root for group in info.values() for root, pc in group["sites"]}
    result = defaultdict(dict)
    for src, dst in zip(compiled, compiled[1:], strict=False):
        if not (src.flags & 2 and dst.flags & 1):
            continue
        root = owners.get(str(src.first))
        if root is None or not issue_points(flow[root]):
            continue
        # A multi-grid partition exposes its final outgoing edge. Internal
        # launches cannot forward a trigger before acquiring their inputs.
        if owners.get(str(dst.first)) == root:
            continue
        result[(src.name, src.grid, dst.name, dst.grid)][root] = flow[root]
    return result


def issues(flow, info, compiled, costs):
    """One action on a dependency can be moved without replacing its owner."""
    edges = groups(flow, info, compiled)
    pressure = {
        (pc, name.partition("/")[0]): g["threads"] * g["registers"]
        for name, g in info.items()
        for pc, _ in g["sites"]
    }

    def order(item):
        (name, *_), sites = item
        return sum(costs.get(pc, 0) * pressure[pc, name] for pc in sites)

    for _, group in sorted(edges.items(), key=order, reverse=True):
        for slot in (1, 2, 3, 4, 0):
            edits = {}
            for pc, cfg in group.items():
                if slot == cfg.get("announce", 0):
                    continue
                edits[pc] = dict(cfg, announce=slot)
                if not slot:
                    del edits[pc]["announce"]
            if edits:
                yield edits
