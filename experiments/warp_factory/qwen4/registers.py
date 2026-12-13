"""Explore register ceilings for the launches actually emitted by a placement."""

from collections import defaultdict
from math import ceil

from .runtime import compile_graph


def annotate(src, threads, pc, limits):
    # Limits belong to the emitted entry PC, including internal launches.
    # Different partitions can put different entry points at the same owner.
    cap = limits.get(str(pc))
    if cap is None:
        return src
    if type(cap) is not int or not 24 <= cap <= min(255, 65536 // threads):
        raise ValueError("Invalid register ceiling for CTA width")
    if src.count("void __cluster_dims__(") == 1 and src.count(" ENTRY(") == 1:
        return src.replace(" ENTRY(", f" __maxnreg__({cap}) ENTRY(")
    if src.count("void ENTRY(") != 1:
        raise ValueError("No launch to annotate")
    return src.replace("void ENTRY(", f"void __maxnreg__({cap}) ENTRY(")


def groups(m, calls, flow, compiled):
    """Regroup identical emitted code and geometry, independent of opcode and layer."""
    entries = {}
    for i, c in enumerate(calls):
        root = str(c.first)
        cfg = flow.get(root)
        if cfg and cfg.get("link") != "ready":
            for p in calls[i : i + cfg.get("length", 1)]:
                entries.update((str(pc), root) for pc in p.instructions())
    result = {}
    for call in compiled:
        pc = str(call.first)
        if pc not in entries or not call.name.startswith("flow_"):
            continue
        key = f"{call.name}/{call.threads}"
        group = result.setdefault(
            f"{key}/{call.grid}",
            dict(threads=call.threads, blocks=call.grid, **m.lib.resources[key], sites=[]),
        )
        group["sites"].append([entries[pc], pc])
    return result


def inspect(m, options):
    calls = compile_graph(m, {k: v for k, v in options.items() if k != "flow"})
    return groups(m, calls, options.get("flow", {}), compile_graph(m, options))


def bind(flow, assignments):
    """Allow multiple independent ceilings within the same multi-launch owner."""
    fields = defaultdict(dict)
    for info, cap in assignments:
        for root, pc in info["sites"]:
            fields[root][pc] = cap
    changes = {}
    for root, edit in fields.items():
        current = flow[root]
        values = {**current.get("registers", {}), **edit}
        values = {pc: n for pc, n in values.items() if n}
        result = current.copy()
        if values:
            result["registers"] = values
        else:
            result.pop("registers", None)
        changes[root] = result
    return changes


def ceiling(info):
    return min(255, 65536 // info["threads"])


def wave_budget(info, sms):
    """Largest allocation step predicted to keep the same number of CTA waves.

    Estimate only. Register allocation granularity, SM subpartitions and
    overlapping grids can change residency. Query the emitted kernel and
    reprice the complete graph before accepting a move.
    """
    waves = ceil(info["blocks"] / (sms * info["active"]))
    required = ceil(info["blocks"] / (sms * waves))
    return min(255, 65536 // (info["threads"] * required) // 8 * 8)


def slack(groups, sms):
    """Group grid-limited opportunities by actual launch, even at low register counts."""
    for group in groups:
        if not group.get("active"):
            continue
        cap = wave_budget(group, sms)
        if cap >= 24 and cap > (group["registers"] + 7) // 8 * 8:
            yield group, cap


def frontier(info):
    """Test both sides of residency cliffs and allocation steps around the current count."""
    used = info["registers"]
    budget = ceiling(info)
    rounded = (used + 7) // 8 * 8
    choices = [0, rounded + 8, rounded + 24, rounded, rounded - 8]
    for n in range(1, min(32, 2048 // info["threads"]) + 1):
        edge = 65536 // (info["threads"] * n) // 8 * 8
        choices.extend((edge, edge + 8))
    return tuple(c for c in dict.fromkeys(choices) if c == 0 or 24 <= c <= budget)


def orders(groups, sms):
    # A grid smaller than one CTA per SM can spend a larger fraction
    # of each register file on ILP. Do not assume the same for a long stream.
    for low, high in ((64, 80), (64, 72), (80, 80), (56, 80), (64, 64), (48, 64), (40, 48)):
        yield [(g, min(ceiling(g), high if g["blocks"] <= sms else low)) for g in groups]


def proposals(flow, info, sms, costs):
    def priority(g):
        return sum(costs.get(pc, 0) for _, pc in g["sites"]) * (2 if g["local"] else 1)

    by_cost = sorted(info.values(), key=priority, reverse=True)
    adjustable = list(slack(by_cost, sms))
    if adjustable:
        yield bind(flow, adjustable)
        for edit in adjustable:
            yield bind(flow, [edit])
    for batch in orders(by_cost, sms):
        if batch:
            yield bind(flow, batch)
    for group in by_cost:
        for cap in frontier(group):
            yield bind(flow, [(group, cap)])
