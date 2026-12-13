"""Place a repeated lookup, independent rows and an ordered fold on one warp grid."""

from collections import defaultdict
from itertools import product


def split(tiles, width, rows):
    """Try balanced teams first. A reader of a tile stays with its lookup.

    The spare work can occupy a prefix of each team, striped warps in the
    same team, or a different phase. Prefer a free warp near the end so
    the two instruction streams can start together. Overlap is optional.
    """
    sizes = [n for n in range(1, tiles + 1) if tiles % n == 0]
    for groups in sorted(sizes, key=lambda n: abs(n * n - tiles)):
        warps = width * (tiles // groups)
        variants = [0]
        if rows and rows % groups == 0 and (warps * groups) % rows == 0:
            variants = [1, 2, 0]
        for side in variants:
            for leader in dict.fromkeys((max(0, warps - 2), warps - 1, 0, *range(warps))):
                yield dict(teams=groups, leader=leader, side=side)


def options(conf):
    """Lower the team's ranges after the caller has validated the operand cut."""
    placement = conf["sharing"]
    if (
        not isinstance(placement, dict)
        or placement.keys() - {"teams", "leader", "side", "whole", "folders", "gather"}
        or not placement
        or not conf.get("pair")
        or not conf.get("columns")
        or conf["rows"]
    ):
        raise ValueError("Missing independent instruction range")
    groups, leader, side, folders = (placement.get(k, 0) for k in ("teams", "leader", "side", "folders"))
    whole, gather = (placement.get(k, False) for k in ("whole", "gather"))
    width = conf["warps"]
    if (
        any(type(x) is not int for x in (groups, leader, side, folders))
        or type(whole) is not bool
        or type(gather) is not bool
        or groups not in (0, 1, 2, 4, 8)
        or (not groups and (leader or side or whole))
        or (groups and (not conf.get("rank") or not 0 <= leader < 8 * width // groups))
        or side not in (0, 1, 2)
        or (side and width < 2)
        or folders not in (0, 1, 2, 4)
        or (folders and (folders > 8 * width or not conf.get("direct", True)))
        or (gather and conf.get("ahead", 0) & 2)
    ):
        raise ValueError("Uncovered readers, writers or redundant probability issue")
    return f"{groups},{leader},{side},{int(whole)},{folders},{int(gather)}"


def layouts(width):
    """Cross the coverage and continuation axes, then sample the less common assignments."""
    patterns = list(split(8, width, 16))
    # Different local consumer counts put a different number of warps
    # on the critical path. Include the direct fold as a control.
    seeds = {cfg["teams"]: cfg for cfg in reversed(patterns)}
    fold = dict(folders=4, gather=True)
    for item in seeds.values():
        yield dict(item, **fold)
    yield fold
    for item in seeds.values():
        for count, early, whole in product((4, 2, 1, 0), (True, False), (False, True)):
            if (count, early, whole) != (4, True, False):
                yield dict(item, folders=count, gather=early, whole=whole)
    for item in patterns:
        if item != seeds[item["teams"]]:
            yield dict(item, **fold)


def proposals(flow, costs):
    """Keep all other warp assignments, launch links and register limits fixed."""
    sites = defaultdict(dict)
    for pc, cfg in flow.items():
        if (
            cfg.get("link") == "ranks"
            and cfg.get("columns")
            and cfg.get("pair")
            and cfg.get("rank")
            and cfg.get("direct", True)
        ):
            sites[cfg["warps"]][pc] = cfg
    for width, group in sorted(sites.items(), key=lambda x: -sum(costs.get(k, 0) for k in x[1])):
        for layout in layouts(width):
            yield {pc: dict(cfg, sharing=layout) for pc, cfg in group.items()}
        if any("sharing" in cfg for cfg in group.values()):
            yield {pc: {k: v for k, v in cfg.items() if k != "sharing"} for pc, cfg in group.items()}
