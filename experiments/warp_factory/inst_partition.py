"""Exact cover of instruction dependencies and legal materialization choices.

No original kernel identifier or program-text interval participates in the search.
Explore every ready region on the dataflow frontier. A region may contain
noncontiguous instructions, independent producers and multiple live outputs.
"""

from collections import Counter, defaultdict
from functools import lru_cache
from inst_connections import PUBLISH, early_inputs, pdl_credit


def mask(ids):
    m = 0
    for i in ids:
        m |= 1 << i
    return m


def cover(graph, candidates, costs, strategy, sm, allow_pdl, explain=False):
    from inst_feedback import geometry

    credits=graph.schedule.get("pdl_credit_us",{})
    nodes = graph.ops
    bit = lambda i: 1 << i
    index = defaultdict(list)
    # A compiled candidate has both instruction dependencies and explicit
    # physical transfer operands. Internal transient fragments need no allocation.
    variants = []
    records = []
    rejected = Counter()
    visited = 0
    for ids, c in candidates:
        group = set(ids)
        if explain:
            records.append(
                dict(
                    choice=c.key,
                    instructions=sorted(ids),
                    cost_us=costs.get(c.key, c.cost),
                    macros=[m["kind"] for m in c.macros],
                    reads=c.reads,
                    writes=c.writes,
                    disposition="eligible",
                )
            )
        takes = []
        defined = set()
        for m in c.macros:
            takes.extend(n for n in m["inputs"] if n not in defined)
            defined.update(m["outputs"])
        needed = set(graph.boundary(ids)[1])
        if not needed.issubset(defined):
            rejected["unpublished live result"] += 1
            if explain:
                records[-1]["disposition"] = "unpublished live result"
            continue
        deps = mask(graph.defs[n] for n in takes if n in graph.defs and graph.defs[n] not in group)
        from inst_dependencies import internal_ok

        valid = True
        for edge in graph.explicit:
            u, v = edge["producer"], edge["consumer"]
            if v not in group:
                continue
            if u in group:
                if not internal_ok(edge, ids, c, graph):
                    valid = False
                    break
            else:
                deps |= bit(u)
        if not valid:
            rejected["incompatible tile synchronization"] += 1
            if explain:
                records[-1]["disposition"] = "incompatible tile synchronization"
            continue
        deps |= mask(graph.defs[n] for n in graph.boundary(ids)[0] if n in graph.defs)
        occupation = mask(ids)
        has = occupation.bit_count()
        ci = len(variants)
        variants.append((ids, c, occupation, deps, has))
        # Indexing all covered instructions allows shared-input and fan-in
        # macro bodies to extend across intervening independent instructions.
        for i in ids:
            index[i].append(ci)
    use_masks = {n: mask(users) for n, users in graph.users.items()}
    immediate = [0] * len(nodes)
    for e in graph.edges:
        immediate[e["consumer"]] |= bit(e["producer"])

    @lru_cache(maxsize=512)
    def frontier(done):
        return [i for i, need in enumerate(immediate) if not done & bit(i) and not need & ~done]

    active = defaultdict(dict)
    init = (0, (), None)
    active[0][init] = (0, None)
    for filled in range(len(nodes)):
        if filled not in active:
            continue
        for state, (score, _) in active[filled].items():
            visited += 1
            done, live, release = state
            layouts = dict(live)
            matches = []
            possible = dict.fromkeys(ci for i in frontier(done) for ci in index[i])
            for ci in possible:
                ids, c, occupied, requires, sz = variants[ci]
                if done & occupied or requires & ~done:
                    continue
                if any(layouts.get(n, "row") != layout for n, layout in c.reads.items()):
                    continue
                if (
                    c.key.startswith("sample/")
                    and strategy in ("atomic", "cuda", "live_queue")
                    and c.key.split("/")[1] != strategy
                ):
                    continue
                if c.macros[0]["kind"] == "ready_group" and strategy not in ("auto", "live_queue"):
                    continue
                if (
                    c.key.startswith("lane/")
                    and strategy in ("cuda", "live_queue", "vdcores")
                    and c.macros[0]["attrs"]["transport"] != strategy
                    and not (strategy == "live_queue" and c.macros[0]["kind"] == "ready_group")
                ):
                    continue
                matches.append(ci)
            for ci in matches:
                ids, c, occupied, requires, sz = variants[ci]
                after = done | occupied
                first = c.macros[0]
                prefetch = bool(
                    allow_pdl
                    and sm >= 90
                    and strategy not in ("cuda", "vdcores", "live_queue")
                    and release
                    and set(release).intersection(first["inputs"])
                    and early_inputs(first, graph.program["values"])
                )
                if prefetch and any(
                    e["consumer"] in ids and e["mapping"] == "whole_grid" for e in graph.explicit
                ):
                    prefetch = False
                for pdl in (
                    (True,)
                    if prefetch and strategy == "pdl"
                    else (False, True)
                    if prefetch
                    else (False,)
                ):
                    key = c.key + ("/pdl" if pdl else "")
                    charge = costs.get(
                        key,
                        max(0.0, costs.get(c.key, c.cost) - (credits.get(geometry(first),credits.get("*",pdl_credit(first))) if pdl else 0.0)),
                    )
                    layouts_after = {**layouts, **c.writes}
                    live_after = tuple(
                        sorted(
                            (n, l)
                            for n, l in layouts_after.items()
                            if use_masks.get(n, 0) & ~after and l != "row"
                        )
                    )
                    last = c.macros[-1]
                    next_release = tuple(last["outputs"]) if last["kind"] in PUBLISH else None
                    dest = (after, live_after, next_release)
                    target = active[filled + sz]
                    if score + charge < target.get(dest, (float("inf"),))[0]:
                        target[dest] = (
                            score + charge,
                            (filled, state, ci, pdl, charge, len(matches)),
                        )
    final = active[len(nodes)]
    if not final:
        raise ValueError("No executable cover of the warp instructions and live operands")
    dest, (total, back) = min(final.items(), key=lambda p: p[1][0])
    result = []
    while back:
        filled, state, ci, pdl, charge, n = back
        ids, c, *_ = variants[ci]
        result.append((ids, c, pdl, charge, n))
        back = active[filled][state][1]
    audit = dict(legal_candidates=len(variants), rejected=dict(rejected), visited_states=visited)
    if explain:
        audit["candidates"] = records
    return list(reversed(result)), total, audit
