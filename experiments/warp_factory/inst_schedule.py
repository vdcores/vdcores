"""Resource calendars for anonymous lane values, ordered effects and collectives.

The importer's CUDA expressions and the identities of the supplying kernels
are deliberately absent from this interface. Time is in SM core cycles.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from math import ceil
from random import Random

from inst_mapping import compile_mapping, topology
from inst_resources import Device, Variant


@dataclass(frozen=True)
class Machine:
    device: Device = Device()
    # Operations retired per SM cycle, expressed in full warp instructions.
    rates: dict = field(
        default_factory=lambda: dict(
            issue=1,
            alu=2,
            fp32=4,
            tensor=1,
            lsu=1,
            shuffle=1,
            sfu=0.5,
            tma=0.25,
            smem=1,
            barrier=0.5,
            atomic=0.25,
        )
    )
    l2: float = 32
    local: int = 30
    remote: int = 145
    global_ns: int = 1000
    mhz: int = 1800
    dram: int = 510
    hit: int = 185

    def service(self, units):
        return tuple((k, ceil(n / self.rates[k])) for k, n in units.items() if n)


@dataclass(frozen=True)
class Contract:
    """One possible implementation. Format equality is necessary at every use."""

    value: Variant
    l2: int = 0
    transactions: int = 0
    async_bytes: int = 0


def analyze(graph, costs):
    if not graph or len(costs) != len(graph):
        raise ValueError("Incomplete instruction costs")
    order = topology(graph)
    children = [[] for _ in graph]
    depth = [0] * len(graph)
    for i in order:
        op = graph[i]
        v = costs[i].value
        if (
            op.width != v.width
            or tuple(costs[u].value.output for u in op.inputs) != v.inputs
        ):
            raise ValueError("Mismatched warp extent or operand format")
        for u in op.parents:
            children[u].append(i)
    for i in reversed(order):
        depth[i] = costs[i].value.latency + max(
            (depth[j] for j in children[i]), default=0
        )
    return children, depth


def service(machine, contract, w, release, cal):
    """Find first simultaneous issue on a scheduler partition and all required units.

    Memory queues drain independently of dependent arithmetic. Keep the
    per-warp scoreboard separate from the pipe reservation.
    """
    v = contract.value
    use = dict(v.service)
    issue = use.pop("issue", 1)
    if contract.async_bytes:
        use["tma"] = max(use.get("tma", 0), ceil(contract.async_bytes / 128))
    if v.width > machine.device.issue:
        issue *= ceil(v.width / machine.device.issue)
    for lane in range(w, w + v.width):
        use["warp", lane] = issue
        use["dispatch", lane % machine.device.issue] = issue
    start = max([release] + [cal.get(u, 0) for u in use])
    updates = {u: start + n for u, n in use.items()}
    finish = max(start + v.latency, max(updates.values()))
    for unit, n, rate in (
        ("hbm", v.traffic, machine.device.bandwidth),
        ("l2", contract.l2 + v.traffic, machine.l2),
        ("sectors", contract.transactions, 4),
    ):
        if n:
            updates[unit] = max(start, cal.get(unit, 0)) + ceil(n / rate)
            finish = max(finish, updates[unit])
    return start, finish, updates


def arrange(
    graph,
    costs,
    machine,
    *,
    warps=1,
    ranks=1,
    seed=0,
    pressure=1.0,
    spread=0,
    jitter=0.0,
):
    """List schedule by critical path with randomized slack and optional load spreading."""
    children, depth = analyze(graph, costs)
    if not (1 <= warps <= 32 and 1 <= ranks <= 32):
        raise ValueError("Invalid tile extent")
    rng = Random(seed)
    priorities = [d * (1 + jitter * rng.random()) for d in depth]
    pending = [len(op.parents) for op in graph]
    ready = {i for i, x in enumerate(pending) if not x}
    calendars = [{} for _ in range(ranks)]
    end = {}
    slots = {}
    group = []
    while ready:
        # A large latency should pull independent work into the gap.
        i = max(ready, key=lambda j: (priorities[j], -j))
        ready.remove(i)
        op = graph[i]
        width = op.width
        best = None
        for rank, cal in enumerate(calendars):
            for w in range(0, warps - width + 1, width):
                release = 0
                size = 0
                for u in op.parents:
                    old, prev = slots[u]
                    n = graph[u].size * 32 * graph[u].width if u in op.inputs else 0
                    local = old == rank
                    same = local and w == prev and graph[u].width == width
                    cost = (
                        0
                        if same
                        else machine.local + n / 128
                        if local
                        else machine.remote + n / 32
                    )
                    release = max(release, end[u] + ceil(pressure * cost))
                    if not same:
                        size += n
                start, stop, delta = service(machine, costs[i], w, release, cal)
                # Independent options range from aggressive co-location to
                # minimizing total instruction occupancy on the critical warp.
                score = (stop + spread * cal.get(("warp", w), 0), size, start, rank, w)
                if best is None or score < best[0]:
                    best = score, rank, w, delta, stop, size
        if best is None:
            raise ValueError("Indivisible warp group exceeds CTA")
        _, rank, w, updates, end[i], size = best
        calendars[rank].update(updates)
        slots[i] = rank, w
        group.append([i, w])
        for j in children[i]:
            pending[j] -= 1
            if not pending[j]:
                ready.add(j)
    return group, [slots[i][0] for i in range(len(graph))]


def partition(graph, group, ctas, cuts=(), edge="cuda", fabric="cluster"):
    """An explicit cut or grid-wide order commits a launch. Densify only CTA ranks."""
    groups = []
    ranks = list(ctas)
    assigned = set()
    for j, (i, w) in enumerate(group):
        if j == 0 or j in cuts or assigned.intersection(graph[i].grid_after):
            groups.append([])
            assigned = set()
            ids = {}
        ranks[i] = ids.setdefault(ctas[i], len(ids))
        groups[-1].append([i, w])
        assigned.add(i)
    return dict(
        groups=groups,
        ctas=ranks,
        links=[edge] * (len(groups) - 1),
        fabrics=[fabric] * len(groups),
    )


def estimate(graph, costs, schedule, machine, tiles, copies=1, actual=()):
    """Account for register *lifetimes*, barrier stalls, pipe loads and incomplete waves."""
    analyze(graph, costs)
    plan = compile_mapping(graph, schedule)
    ranks = schedule.get("ctas", [0] * len(graph))
    stats = []
    for g, m in enumerate(plan["macros"]):
        cal = defaultdict(dict)
        finish = {}
        remain = Counter(u for i, _ in m["ops"] for u in graph[i].inputs)
        live = Counter()
        owner = dict(m["ops"])
        regs = 0
        waits = Counter()
        pipes = Counter()
        fence = defaultdict(int)
        for pos, (i, w) in enumerate(m["ops"]):
            r = ranks[i]
            if pos in m.get("remote_sync", []):
                for k in range(m["ranks"]):
                    fence[k] = max(finish.values()) + machine.remote
            elif pos in m["sync"]:
                for k in range(m.get("ranks", 1)):
                    fence[k] = (
                        max((v for j, v in finish.items() if ranks[j] == k), default=0)
                        + machine.local
                    )
            ready = max([fence[r]] + [finish.get(j, 0) for j in graph[i].parents])
            start, stop, delta = service(machine, costs[i], w, ready, cal[r])
            old = cal[r].get(("warp", w), 0)
            waits["dependency"] += max(0, ready - old)
            waits["pipe"] += max(0, start - max(old, ready))
            for k, v in delta.items():
                if isinstance(k, str):
                    pipes[k] += v - max(start, cal[r].get(k, 0))
            cal[r].update(delta)
            finish[i] = stop
            tmp = costs[i].value.registers
            for lane in range(w, w + graph[i].width):
                live[r, lane] += graph[i].size // 4
                regs = max(regs, live[r, lane] + tmp)
            for j in graph[i].inputs:
                remain[j] -= 1
                if not remain[j] and j in owner:
                    for lane in range(owner[j], owner[j] + graph[j].width):
                        live[ranks[j], lane] -= graph[j].size // 4
        warps = m["threads"] // 32 * copies
        if warps > 32:
            raise ValueError("Exceeds thread limit")
        shared = m["shared_bytes"] * copies
        compiled = actual[g] if actual else {}
        registers = compiled.get("registers", regs + 12)
        shared = compiled.get("shared", shared)
        dev = machine.device
        active = compiled.get("active", dev.resident(warps, registers, shared))
        if active < 1:
            raise ValueError("No resident worker")
        blocks = ceil(tiles / copies) * m.get("ranks", 1)
        cycles = max(finish.values())
        wave = dev.sms * active
        occupancy = warps * active / dev.warps
        cost = max(
            ceil(blocks / wave) * cycles,
            max(pipes.values(), default=0) * tiles / dev.sms,
        )
        stats.append(
            dict(
                cycles=ceil(cost),
                ns=ceil(cost * 1000 / machine.mhz) + machine.global_ns,
                registers=registers,
                shared=shared,
                resident=active,
                occupancy=occupancy,
                tail=((blocks - 1) % wave + 1) / wave,
                warps=warps,
                blocks=blocks,
                waits=dict(waits),
                pipes=dict(pipes),
                spill=compiled.get("local", 0),
            )
        )
    return stats
