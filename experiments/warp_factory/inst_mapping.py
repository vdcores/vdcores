"""Joint mapping of an anonymous SSA graph to CUDA launches and physical warps.

The scheduler sees integer edges and resource contracts. A launch is an
ordered list of (instruction, first warp). Width is an indivisible collective.
Renaming, relabelling or changing donor provenance cannot affect this pass.
"""

import random
from bisect import insort
from dataclasses import dataclass


@dataclass(frozen=True)
class Instruction:
    inputs: tuple
    size: int  # bytes returned per participating thread
    width: int = 1  # number of contiguous warps
    acquire: bool = False  # reads an external value pending at entry
    after: tuple = ()  # same-tile completion tokens
    grid_after: tuple = ()  # grid completion tokens
    cadence: str = "each"  # first (invariant), each, or last iteration

    @property
    def parents(self):
        return self.inputs + self.after + self.grid_after


def topology(graph, rng=None):
    # Keep the original sorted ready list for reproducible random seeds.
    # Updating successors avoids rescanning every instruction after each issue.
    pending = [len(op.parents) for op in graph]
    children = [[] for _ in graph]
    for i, op in enumerate(graph):
        for u in op.parents:
            if not 0 <= u < len(graph):
                raise ValueError("Missing predecessor or cycle")
            children[u].append(i)
    ready = [i for i, n in enumerate(pending) if not n]
    order = []
    while ready:
        i = ready.pop(0 if rng is None else rng.randrange(len(ready)))
        order.append(i)
        for j in children[i]:
            pending[j] -= 1
            if pending[j] == 0:
                insort(ready, j)
    if len(order) != len(graph):
        raise ValueError("Missing predecessor or cycle")
    return order


def compile_mapping(graph, schedule, *, acquire=False, trigger=False, limit=227 * 1024):
    """Derive all storage and synchronization from the proposed placement."""
    groups, links = schedule["groups"], schedule["links"]
    if not groups or len(links) != len(groups) - 1 or any(link not in ("cuda", "pdl") for link in links):
        raise ValueError("Supply one legal connection between each pair of launches")
    # CTA rank is local to a tile, warp number is local to that CTA.
    ranks = schedule.get("ctas", [0] * len(graph))
    fabrics = schedule.get("fabrics", ["cluster"] * len(groups))
    if len(ranks) != len(graph) or any(type(r) is not int or r < 0 for r in ranks):
        raise ValueError("Expected one nonnegative CTA rank per instruction")
    if len(fabrics) != len(groups) or set(fabrics) - {"cluster", "grid"}:
        raise ValueError("Expected a cluster or cooperative grid per launch")
    location, plans, transfers = {}, [], []
    for g, group in enumerate(groups):
        if not group:
            raise ValueError("Empty launch")
        plan = {
            "ops": [],
            "threads": 0,
            "shared": {},
            "sync": [],
            "acquire": acquire if not g else links[g - 1] == "pdl",
            "trigger": trigger if g == len(links) else links[g] == "pdl",
            "wait": len(group),
        }
        plans.append(plan)
        published = -1
        for pos, (i, w) in enumerate(group):
            if type(i) is not int or i in location or not 0 <= i < len(graph):
                raise ValueError("Each instruction must be placed exactly once")
            op = graph[i]
            if (
                type(w) is not int
                or type(op.width) is not int
                or op.width < 1
                or w < 0
                or w % op.width
                or w + op.width > 32
                or type(op.size) is not int
                or op.size < 0
                or op.size % 4
            ):
                raise ValueError("Invalid warp range, collective alignment or fragment size")
            if op.cadence not in ("first", "each", "last"):
                raise ValueError("Unknown instruction cadence")
            if op.acquire and (g == 0 or all(x == "pdl" for x in links[:g])):
                plan["wait"] = min(plan["wait"], pos)
            for src in dict.fromkeys(op.parents):
                if src not in location:
                    raise ValueError("Use before definition or violated completion order")
                h, j, a = location[src]
                if src not in op.grid_after and (
                    (op.cadence == "first" and graph[src].cadence != "first")
                    or (op.cadence != "last" and graph[src].cadence == "last")
                ):
                    raise ValueError("An instruction needs a value outside its lifetime")
                data = src in op.inputs
                if data and (not graph[src].size or graph[src].width != op.width):
                    raise ValueError("A lane transfer needs equal extents and a nonempty fragment")
                if h != g:
                    mode = links[g - 1] if h + 1 == g else "global"
                    plan["wait"] = min(plan["wait"], pos)
                elif src in op.grid_after:
                    raise ValueError("Required grid barrier falls inside a launch")
                elif ranks[src] != ranks[i]:
                    if fabrics[g] == "cluster":
                        mode = "dsm" if data else "cluster"
                    else:
                        mode = "global" if data else "grid"
                    # A CTA barrier cannot serve a remote reader.
                    stops = plan.setdefault("remote_sync", [])
                    if not stops or stops[-1] <= j:
                        stops.append(pos)
                elif w == a and graph[src].width == op.width and (op.width == 1 or src not in op.after):
                    mode = "register" if data else "order"
                else:
                    mode = "shared" if data else "cta"
                    if j > published:
                        plan["sync"].append(pos)
                        published = pos - 1
                transfers.append({"src": src, "dst": i, "data": data, "transport": mode})
            location[i] = g, pos, w
            plan["ops"].append([i, w])
            plan["threads"] = max(plan["threads"], 32 * (w + op.width))
        active = {ranks[i] for i, _ in group}
        if active != set(range(len(active))) or (fabrics[g] == "cluster" and len(active) > 16):
            raise ValueError("Invalid CTA ranks or cluster too large")
        if len(active) > 1:
            plan.update(ctas={i: ranks[i] for i, _ in group}, ranks=len(active), fabric=fabrics[g])
    if len(location) != len(graph):
        raise ValueError("Incomplete instruction placement")
    global_offsets = {}
    for edge in transfers:
        if not edge["data"]:
            continue
        i = edge["src"]
        g = location[i][0]
        if edge["transport"] in ("shared", "dsm"):
            plans[g]["shared"][i] = 0
        elif edge["transport"] == "global" or location[edge["dst"]][0] != g:
            global_offsets[i] = 0

    def allocate(values):
        offset = 0
        for i in values:
            values[i] = offset
            offset += graph[i].size * 32 * graph[i].width
        return offset

    for p in plans:
        p["sync_when"] = {}
        p["reuse"] = False
    for e in transfers:
        if e["transport"] not in ("cta", "shared"):
            continue
        src, dst = e["src"], e["dst"]
        g, j, _ = location[src]
        p = plans[g]
        # A publication can serve several readers. An invariant value only
        # needs publication once. A final reader only needs the last write.
        pos = next(k for k in p["sync"] if k > j)
        cadence = "first" if graph[src].cadence == "first" else graph[dst].cadence
        old = p["sync_when"].get(pos, cadence)
        p["sync_when"][pos] = cadence if old == cadence else "each"
        if cadence == "each" and e["data"]:
            p["reuse"] = True
    for p in plans:
        if "ctas" in p:
            offsets = [0] * p["ranks"]
            for i in p["shared"]:
                r = ranks[i]
                p["shared"][i] = offsets[r]
                offsets[r] += graph[i].size * 32 * graph[i].width
            p["shared_bytes"] = max(offsets)
        else:
            p["shared_bytes"] = allocate(p["shared"])
        if p["shared_bytes"] > limit:
            raise ValueError("Shared storage exceeds the CTA budget")
    stride = allocate(global_offsets)
    return {"macros": plans, "edges": transfers, "spill": global_offsets, "stride": stride}


def feasible_groups(graph, order, cuts):
    """Additional boundaries needed to satisfy explicit grid ordering."""
    groups, current = [], []
    for index, i in enumerate(order):
        if current and (
            index in cuts or (graph[i].grid_after and set(current).intersection(graph[i].grid_after))
        ):
            groups.append(current)
            current = []
        current.append(i)
    return [*groups, current]


def _layout(graph, group, width, rng):
    # For a given warp budget, favor locality on high-volume edges.
    # Independent ready instructions can always reuse an occupied warp.
    assigned = {}
    loads = [0] * width
    for i in group:
        op = graph[i]
        choices = range(0, width - op.width + 1, op.width)

        def cost(w, op=op):
            exchanged = sum(graph[u].size for u in op.inputs if u in assigned and assigned[u] != w)
            return sum(loads[w : w + op.width]) + exchanged / 16

        start = (
            rng.choice(choices)
            if rng and rng.random() < 0.4
            else min(choices, key=lambda w: (cost(w), rng.random() if rng else w))
        )
        assigned[i] = start
        for w in range(start, start + op.width):
            loads[w] += 1
    return [[i, w] for i, w in assigned.items()]


def cluster(graph, group, width):
    """Co-locate high-volume edges, discounting values with many readers."""
    import math
    from collections import Counter

    if any(graph[i].width != 1 for i in group):
        return _layout(graph, group, width, None)
    members = {i: {i} for i in group}
    fanout = Counter(u for i in group for u in graph[i].inputs)
    affinity = sorted(
        (graph[u].size / (fanout[u] * len(graph[i].inputs)), u, i)
        for i in group
        for u in graph[i].inputs
        if u in members
    )
    capacity = math.ceil(len(group) / width)
    for _, a, b in reversed(affinity):
        combined = members[a] | members[b]
        if len(combined) <= capacity:
            for i in combined:
                members[i] = combined
    load = [0] * width
    assigned = {}
    for i in sorted(group, key=lambda i: -len(members[i])):
        if i not in assigned:
            owner = min(range(width), key=lambda w: load[w])
            load[owner] += len(members[i])
            assigned.update(dict.fromkeys(members[i], owner))
    return [[i, assigned[i]] for i in group]


def compact_order(graph, group):
    """Schedule ready operations to shorten lane-fragment live ranges."""
    from collections import Counter

    uses = Counter(u for i, _ in group for u in graph[i].inputs)
    pending = dict(group)
    order = []
    while pending:
        ready = [i for i in pending if pending.keys().isdisjoint(graph[i].parents)]

        def delta(i):
            op = graph[i]
            freed = sum(graph[u].size for u in op.inputs if uses[u] == 1)
            return (op.size - freed, -uses[i], i)

        i = min(ready, key=delta)
        order.append([i, pending.pop(i)])
        uses.subtract(graph[i].inputs)
    return order


def explore(graph, budget, *, seed=0, incumbent=None, max_warps=32, **constraints):
    """Seed by edge volume, then perturb placements, order, cuts and links.

    The measured incumbent is a starting point for mutations. Fresh samples
    retain support for any legal topological order, group size and owner.
    """
    if not graph or budget < 1 or not 1 <= max_warps <= 32 or max_warps < max(n.width for n in graph):
        raise ValueError("Bad search or collective budget")
    rng = random.Random(seed)
    canonical = topology(graph)
    count = len(graph)
    seen = set()
    candidates = []

    def add(groups, links):
        key = tuple(tuple(map(tuple, group)) for group in groups), tuple(links)
        if key in seen or len(candidates) >= budget:
            return
        seen.add(key)
        schedule = {"groups": groups, "links": links}
        try:
            plan = compile_mapping(graph, schedule, **constraints)
        except ValueError:
            return
        if max(m["threads"] for m in plan["macros"]) <= max_warps * 32:
            candidates.append(schedule)

    def propose(order, cuts, widths, randomize):
        groups = feasible_groups(graph, order, cuts)
        mapped = []
        for j, group in enumerate(groups):
            width = max(widths[j % len(widths)], max(graph[i].width for i in group))
            mapped.append(_layout(graph, group, width, rng) if randomize else cluster(graph, group, width))
        links = [rng.choice(("cuda", "pdl")) for _ in mapped[1:]]
        add(mapped, links)
        if links:
            add(mapped, ["cuda" if x == "pdl" else "pdl" for x in links])

    if incumbent is None:
        # Powers of two are seeds only. Uniform sampling below includes odd widths.
        for w in (4, 2, 8, 1):
            if w <= max_warps:
                propose(canonical, set(), [w], False)
        if count > 1:
            forced = {g[0] for g in feasible_groups(graph, canonical, set())[1:]}
            options = [j for j in range(1, count) if canonical[j] not in forced]

            def volume(k):
                left = set(canonical[:k])
                live = {u for i in canonical[k:] for u in graph[i].inputs if u in left}
                return sum(graph[i].size for i in live)

            k = min(options or [count // 2], key=lambda j: (volume(j), abs(j - count / 2)))
            propose(canonical, {k}, [min(4, max_warps), min(2, max_warps)], False)
            # A second, potentially non-contiguous cut comes from an independent
            # ordering of the ready set. Probe both connections at the same layout.
            order = topology(graph, rng)
            propose(order, {count // 2}, [min(3, max_warps), min(5, max_warps)], False)
    else:
        compile_mapping(graph, incumbent, **constraints)
        add(incumbent["groups"], incumbent["links"])
        add([compact_order(graph, g) for g in incumbent["groups"]], incumbent["links"])
        for j, group in enumerate(incumbent["groups"]):
            if j < len(incumbent["links"]):
                links = list(incumbent["links"])
                links[j] = "cuda" if links[j] == "pdl" else "pdl"
                add(incumbent["groups"], links)
            if len(incumbent["groups"]) > 1:
                width = max(w + graph[i].width for i, w in group)
                for size in (max(1, width // 2), min(max_warps, width * 2)):
                    groups = list(incumbent["groups"])
                    if size >= max(graph[i].width for i, _ in group):
                        groups[j] = cluster(graph, [i for i, _ in group], size)
                        add(groups, incumbent["links"])
        if len(incumbent["groups"]) == 1:
            width = max(w + graph[i].width for i, w in incumbent["groups"][0])
            for size in (width + 1, width * 2):
                if size <= max_warps:
                    add([compact_order(graph, cluster(graph, canonical, size))], [])
    for turn in range(50 * budget):
        if len(candidates) >= budget:
            break
        if not candidates or turn % 4 == 3:
            order = topology(graph, rng)
            cuts = set(rng.sample(range(1, count), rng.randrange(count)))
            propose(order, cuts, [rng.randint(1, max_warps) for _ in order], True)
            continue
        base = incumbent if incumbent is not None and turn % 4 != 2 else rng.choice(candidates)
        groups = [[list(pair) for pair in g] for g in base["groups"]]
        links = list(base["links"])
        j = rng.randrange(len(groups))
        group = groups[j]
        action = rng.randrange(6)
        if action == 0 and len(group) > 1:
            cut = rng.randrange(1, len(group))
            groups[j : j + 1] = [group[:cut], group[cut:]]
            links.insert(j, rng.choice(("cuda", "pdl")))
        elif action == 1 and links:
            k = rng.randrange(len(links))
            groups[k : k + 2] = [groups[k] + groups[k + 1]]
            links.pop(k)
        elif action == 2 and links:
            k = rng.randrange(len(links))
            links[k] = "pdl" if links[k] == "cuda" else "cuda"
        elif action == 3 and len(group) > 1:
            k = rng.randrange(len(group) - 1)
            group[k], group[k + 1] = group[k + 1], group[k]
        else:
            pair = rng.choice(group)
            width = graph[pair[0]].width
            bound = min(max_warps, max(w + graph[i].width for i, w in group) + width)
            pair[1] = width * rng.randrange(bound // width)
        add(groups, links)
    return candidates
