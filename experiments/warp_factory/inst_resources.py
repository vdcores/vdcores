"""Resource scheduling of anonymous instruction DAGs.

Service is unit occupancy in cycles per warp or collective. Latency is
issue-to-result time and can exceed service by hundreds of cycles. Inputs
are positional physical formats, never operation names.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import ceil

from inst_mapping import feasible_groups, topology


@dataclass(frozen=True)
class Device:
    sms: int = 132
    registers: int = 65536
    shared: int = 228 * 1024
    warps: int = 64
    blocks: int = 32
    # Sustainable bytes per cycle of one SM, under full-chip contention.
    bandwidth: float = 12.0
    issue: int = 4

    def __post_init__(self):
        if (
            min(self.sms, self.registers, self.shared, self.warps, self.blocks, self.bandwidth, self.issue)
            <= 0
        ):
            raise ValueError("Resource capacities must be positive")

    def resident(self, warps, registers, shared):
        regs = ceil(registers / 8) * 256 * warps
        pages = ceil((1024 + shared) / 128) * 128
        return min(self.blocks, self.warps // warps, self.registers // max(1, regs), self.shared // pages)


@dataclass(frozen=True)
class Variant:
    inputs: tuple
    output: str
    service: tuple  # (unit, occupied cycles); several units may be busy at once
    latency: int
    registers: int  # transient per thread, in addition to live operands
    width: int = 1
    shared: int = 0  # bytes per CTA
    traffic: int = 0  # bytes of global traffic
    space: str = "register"
    view: int = -1  # coalescible adjacent slices of one external buffer
    persist: int = 0  # recurrence state per lane

    def __post_init__(self):
        if (
            self.width < 1
            or self.width > 32
            or min(self.latency, self.registers, self.shared, self.traffic, self.persist) < 0
        ):
            raise ValueError("Invalid hardware footprint")
        if len(dict(self.service)) != len(self.service) or "hbm" in dict(self.service):
            raise ValueError("Specify each unit once and express global traffic in bytes")
        if any(v < 0 for _, v in self.service) or self.space not in (
            "register",
            "shared",
            "replicate",
            "global",
        ):
            raise ValueError("Invalid physical resource")


def analyze(graph, variants):
    """Compute independent ready sets, transitive precedence and bottom levels."""
    order = topology(graph)
    if len(graph) != len(variants) or any(not v for v in variants):
        raise ValueError("Each numerical instruction needs a nonempty variant domain")
    parents = [set() for _ in graph]
    children = [set() for _ in graph]
    depth, levels = {}, defaultdict(list)
    for i in order:
        if any(len(v.inputs) != len(graph[i].inputs) for v in variants[i]):
            raise ValueError("Mismatched physical operands")
        if any(v.width % graph[i].width for v in variants[i]):
            raise ValueError("Implementation splits an indivisible instruction")
        for u in graph[i].parents:
            parents[i].add(u)
            parents[i].update(parents[u])
            children[u].add(i)
        depth[i] = max((depth[u] + 1 for u in graph[i].parents), default=0)
        levels[depth[i]].append(i)
    critical = [0] * len(graph)
    for i in reversed(order):
        critical[i] = min(v.latency for v in variants[i]) + max((critical[j] for j in children[i]), default=0)
    return {"levels": list(levels.values()), "ancestors": [sorted(s) for s in parents], "critical": critical}


def reserve(units, lanes, start, v, owner, device):
    """Issue into the first free lane of each execution unit."""
    service = dict(v.service)
    service["issue"] = max(1, service.get("issue", 1))
    ids = {}
    start = max(start, max(lanes[owner : owner + v.width]))
    for unit in service:
        available = units.setdefault(
            unit, [0] * (device.issue if unit in ("issue", "fp32", "sfu", "shuffle") else 1)
        )
        count = min(v.width, len(available)) if unit == "issue" else 1
        ids[unit] = sorted(range(len(available)), key=available.__getitem__)[:count]
        start = max(start, max(available[j] for j in ids[unit]))
    resources = {**units}
    for unit, d in service.items():
        resources[unit] = units[unit].copy()
        for j in ids[unit]:
            resources[unit][j] = start + d
    warps = lanes.copy()
    warps[owner : owner + v.width] = [start + service["issue"]] * v.width
    end = start + max(v.latency, max(service.values()))
    if v.traffic:
        # Queued memory transactions occupy the fabric without blocking
        # the issue lane for the full memory round trip.
        drained = max(start, units.get("hbm", [0])[0]) + ceil(v.traffic / device.bandwidth)
        resources["hbm"] = [drained]
        end = max(end, drained)
    return resources, warps, start, end


def place(graph, variants, warps, *, device=Device(), beam=16):
    """Beam list scheduling. Branch over implementation and aligned warp ranges.

    Edges with different formats cannot be silently reinterpreted. Keep live
    values until their last reader. Each state has independent unit calendars.
    """
    if not 1 <= warps <= 32 or beam < 1:
        raise ValueError("Invalid physical search budget")
    info = analyze(graph, variants)
    ready = set()
    order = []
    while len(order) < len(graph):
        i = max(
            (i for i in range(len(graph)) if i not in ready and ready.issuperset(graph[i].parents)),
            key=lambda i: (info["critical"][i], -i),
        )
        ready.add(i)
        order.append(i)
    if any(op.grid_after for op in graph):
        raise ValueError("Place one index space per call")
    uses = Counter(u for op in graph for u in op.inputs)
    states = [({}, [0] * warps, {}, 0, 0, {})]
    for i in order:
        choices = []
        op = graph[i]
        for units, lanes, assigned, peak, shared, live in states:
            for k, v in enumerate(variants[i]):
                if any(
                    variants[u][assigned[u][0]].output != fmt
                    for u, fmt in zip(op.inputs, v.inputs, strict=True)
                ):
                    continue
                for w in range(0, warps - v.width + 1, v.width):
                    ready_at = max((assigned[u][3] for u in op.parents), default=0)
                    exposed = shared + v.shared
                    extra = {}
                    for u in set(op.inputs):
                        variant, prev, _, end = assigned[u]
                        source = variants[u][variant]
                        if source.space == "register" and (prev != w or source.width != v.width):
                            if source.width != v.width:
                                break
                            if not live[u][1]:
                                exposed += graph[u].size * 32 * source.width
                            extra[u] = (live[u][0], True)
                            ready_at = max(ready_at, end + 32)
                    else:
                        current = [0] * warps
                        for u, (variant, owner, *_) in assigned.items():
                            source = variants[u][variant]
                            for m in range(owner, owner + source.width):
                                current[m] += source.persist
                        for u, (registers, _) in live.items():
                            variant, owner, *_ = assigned[u]
                            for m in range(owner, owner + variants[u][variant].width):
                                current[m] += registers
                        result = ceil(op.size / 4) if v.space == "register" else 0
                        regs = max(peak, max(current[w : w + v.width]) + result + v.registers + v.persist)
                        resident = device.resident(warps, regs, exposed)
                        if not resident or regs > 255 or exposed > 227 * 1024:
                            continue
                        calendar, after, begin, end = reserve(units, lanes, ready_at, v, w, device)
                        kept = {**live, **extra, i: (result, False)}
                        for u in set(op.inputs):
                            if uses[u] == op.inputs.count(u):
                                kept.pop(u)
                        if not uses[i]:
                            kept.pop(i)
                        placement = {**assigned, i: (k, w, begin, end)}
                        span = max(t[3] for t in placement.values())
                        rank = (
                            span + max(0, end + info["critical"][i] - v.latency - span) + span / resident,
                            sum(after),
                            exposed,
                            regs,
                        )
                        choices.append((rank, (calendar, after, placement, regs, exposed, kept)))
        if not choices:
            raise ValueError("No resource- and format-compatible assignment")
        states = [s for _, s in sorted(choices, key=lambda x: x[0])[:beam]]
        uses.subtract(op.inputs)
    _, _, assignment, peak, shared, _ = states[0]
    return {
        "assignment": assignment,
        "registers": peak,
        "shared": shared,
        "cycles": max(t[3] for t in assignment.values()),
        "resident": device.resident(warps, peak, shared),
        "levels": info["levels"],
    }


def domains(graph):
    return feasible_groups(graph, topology(graph), set())


def parallel_sets(graph, costs):
    """Maximal independent runs between shared-memory or global frontiers.

    Walk backwards from each leaf through single-use register edges. An
    independent stream is free to share a warp with an earlier transfer.
    """
    families = domains(graph)
    depths = analyze(graph, [[v] for v in costs])["levels"]
    uses = Counter(u for op in graph for u in op.inputs)
    root = {}
    for i in topology(graph):
        local = [u for u in graph[i].inputs if costs[u].space == "register" and uses[u] == 1]
        root[i] = root[local[0]] if len(local) == 1 else i
    plans = []
    for family in families:
        clusters = []
        for level in depths:
            columns = defaultdict(list)
            for i in level:
                if i in family and i == root[i] and costs[i].view < 0 and costs[i].space != "replicate":
                    columns[costs[i].output].append(i)
            clusters.extend(columns.values())
        width = max((len(c) for c in clusters), default=1)
        views = sorted({costs[i].view for i in family if costs[i].view >= 0})
        plans.append((family, root, clusters, width, views))
    return plans


def folded(graph, costs, extra, *, spread=1, rotation=0, affine=True):
    """Schedule independent streams by descending critical path on the least loaded warp.

    Replicable values execute locally on each reader. Adjacent slices may
    use an existing issue lane or any of the additional issue lanes.
    """
    info = analyze(graph, [[v] for v in costs])
    groups = []
    for group, root, clusters, width, views in parallel_sets(graph, costs):
        loads = [0] * width
        owners = {}
        for cluster in clusters:
            available = list(range(width))
            if affine and len(cluster) == width:
                loads[:] = [0] * width
            for i in sorted(cluster, key=lambda i: -info["critical"][i]):
                w = min(available, key=lambda w: (loads[w], w))
                owners[i] = w
                available.remove(w)
                loads[w] += sum(costs[j].latency for j in group if root[j] == i)
        for i in group:
            v = costs[i]
            if v.view >= 0:
                k = views.index(v.view)
                if extra:
                    same = [j for j in group if costs[j].view == v.view]
                    part = same.index(i) * max(1, extra // len(views)) // len(same)
                    owners[i] = width + (k + part * len(views)) % extra
                else:
                    owners[i] = ((k % spread) + rotation) % width
            if v.space == "replicate":
                owners[i] = min(owners[root[j]] for j in group if i in graph[j].inputs)
        groups.append([[i, owners[root[i]]] for i in group])
    return groups


def predict(graph, costs, schedule, blocks, iterations, device=Device(), compiled=None):
    """List simulate per-CTA issue with overlapped copies and pressure limits.

    Both operand and ordering edges constrain readiness. A stage has to be
    released by all of its readers before the next generation may begin.
    """
    count = schedule.get("execution", {}).get("slots", 1)
    result = []
    if len(costs) != len(graph):
        raise ValueError("Missing hardware contracts")
    if (
        len(blocks) != len(schedule["groups"])
        or len(iterations) != len(blocks)
        or min(*iterations, *blocks, count) < 1
    ):
        raise ValueError("Invalid grid or iteration extents")
    for index, group in enumerate(schedule["groups"]):
        measured = None if compiled is None else compiled[index]
        result.append(
            _simulate(graph, costs, group, blocks[index], iterations[index], count, device, measured)
        )
    return result


def _simulate(graph, costs, group, ctas, steps, count, device, measured):
    owners = dict(group)
    warps = max(w + costs[i].width for i, w in group)
    registers = [0] * warps
    live = [0] * warps
    last = {u: j for j, (i, _) in enumerate(group) for u in graph[i].inputs}
    readers = defaultdict(set)
    for i, w in group:
        for u, fmt in zip(graph[i].inputs, costs[i].inputs, strict=True):
            if costs[u].output != fmt:
                raise ValueError("Incompatible physical operands")
            readers[u].add(w)
    for i, w in group:
        v = costs[i]
        for t in readers[i] if v.space == "replicate" else [w]:
            live[t] += v.persist
    for j, (i, w) in enumerate(group):
        v = costs[i]
        registers[w] = max(
            registers[w], live[w] + v.registers + ceil(graph[i].size / 4) * (v.space == "register")
        )
        if v.space == "register" and readers[i]:
            live[w] += ceil(graph[i].size / 4)
        for u in set(graph[i].inputs):
            if u in owners and last[u] == j and costs[u].space == "register":
                live[owners[u]] -= ceil(graph[u].size / 4)
    # Slot reuse and epilogue scratch are disjoint in time.
    slots = count if any(costs[i].view >= 0 for i in owners) else 1
    tile = sum(costs[i].shared for i in owners if costs[i].view >= 0)
    exchange = sum(costs[i].shared for i in owners if costs[i].view < 0)
    lane_shared = sum(
        graph[i].size * costs[i].width * 32
        for i in owners
        if costs[i].space == "register" and any(w != owners[i] for w in readers[i])
    )
    smem = lane_shared + max(exchange, slots * (tile + 16 if tile else 0))
    regs = max(registers)
    if measured:
        if measured["threads"] != 32 * warps:
            raise ValueError("Compiled launch width differs from placement")
        regs = measured["registers"]
        smem = measured["shared"]
    resident = device.resident(warps, regs, smem)
    if not resident or regs > 255 or smem > 227 * 1024:
        raise ValueError("Unschedulable occupancy")
    units, lanes = {}, [0] * warps
    events, finish, release = [], {}, [0] * slots
    busy = Counter()
    loads = [i for i in owners if costs[i].view >= 0]
    followers = {i for i in owners if set(graph[i].inputs).intersection(loads)}

    def issue(i, it, w, ready_at):
        nonlocal units, lanes
        v = costs[i]
        units, lanes, start, end = reserve(units, lanes, ready_at, v, w, device)
        events.append([i, it, w, start, end])
        busy.update(dict(v.service))
        busy["hbm"] += ceil(v.traffic / device.bandwidth)
        finish[i, w] = end

    copies = {}

    def fill(it):
        for i in loads:
            issue(i, it, owners[i], release[it % slots])
            copies[i, it] = finish[i, owners[i]]

    for it in range(min(slots, steps)):
        fill(it)
    for it in range(steps):
        for i in loads:
            finish[i, owners[i]] = copies[i, it]
        for i, w in group:
            if (
                i in loads
                or (graph[i].cadence == "first" and it)
                or (graph[i].cadence == "last" and it != steps - 1)
            ):
                continue
            for t in sorted(readers[i]) if costs[i].space == "replicate" else [w]:
                ready_at = 0
                for u in graph[i].parents:
                    if u in owners:
                        sender = t if costs[u].space == "replicate" else owners[u]
                        ready_at = max(ready_at, finish[u, sender] + (24 if sender != t else 0))
                if (i, w) in finish and costs[i].persist:
                    ready_at = max(ready_at, finish[i, w])
                issue(i, it, t, ready_at)
        release[it % slots] = max((finish[i, owners[i]] for i in followers), default=0)
        if it + slots < steps:
            fill(it + slots)
    span = max(event[4] for event in events)
    waves = ceil(ctas / (resident * device.sms))
    # Include the exposed tail of the final wave even at the bandwidth floor.
    tail = max(0, span - units.get("hbm", [0])[0])
    estimate = max(waves * span, ceil(busy["hbm"] * ctas / device.sms) + tail)
    return {
        "warps": warps,
        "resident": resident,
        "registers": regs,
        "shared": smem,
        "span": span,
        "cycles": estimate,
        "service": dict(busy),
        "timeline": events,
        "waves": waves,
    }


def frontiers(graph, costs, blocks, iterations, max_slots, device=Device()):
    """Explore overlap against wave count for repeated independent streams."""
    families = parallel_sets(graph, costs)
    views = max(len(v) for _, _, _, _, v in families)
    if not views:
        return []
    ranked = []
    for extra in range(views + 1):
        for affine in (False, True):
            groups = folded(graph, costs, extra, spread=views, affine=affine)
            for n in range(1, max_slots + 1):
                schedule = {"groups": groups, "links": ["pdl"] * (len(groups) - 1), "execution": {"slots": n}}
                try:
                    estimate = predict(graph, costs, schedule, blocks, iterations, device)
                except ValueError:
                    continue
                # Break equal bandwidth bounds by CTA span and register pressure.
                rank = sum(row["cycles"] + row["span"] / row["resident"] for row in estimate)
                ranked.append((rank, extra, affine, schedule))
    return sorted(ranked, key=lambda row: row[0])


def direct(graph, costs, device=Device()):
    """Use the general list scheduler on the same graph with lane formats."""
    from dataclasses import replace

    groups = []
    for group in domains(graph):
        index = {i: n for n, i in enumerate(group)}
        sub = []
        for i in group:
            op = graph[i]
            sub.append(
                replace(
                    op,
                    inputs=tuple(index[j] for j in op.inputs),
                    after=tuple(index[j] for j in op.after if j in index),
                    grid_after=(),
                )
            )
        options = [[costs[i]] for i in group]
        width = max(map(len, analyze(sub, options)["levels"]))
        trace = place(sub, options, min(32, width), device=device)
        groups.append([[group[i], w] for i, (_, w, _, _) in trace["assignment"].items()])
    return {"groups": groups, "links": ["pdl"] * (len(groups) - 1)}


def colocate(graph, costs, schedule):
    """Move local definitions to the warp supplying the same consumers.

    A single shared transaction completion can publish both values. A view
    spread over several issue warps has no unique publication owner.
    """
    groups = []
    for group in schedule["groups"]:
        owners = dict(group)
        for i, _ in group:
            if costs[i].space != "shared" or costs[i].view >= 0 or graph[i].parents:
                continue
            uses = [graph[j] for j in owners if i in graph[j].inputs]
            peers = [{owners[u] for u in op.inputs if u in owners and costs[u].view >= 0} for op in uses]
            if peers and len(peers[0]) == 1 and all(p == peers[0] for p in peers):
                owners[i] = next(iter(peers[0]))
        groups.append([[i, owners[i]] for i, _ in group])
    return dict(schedule, groups=groups)
