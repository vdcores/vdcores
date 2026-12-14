"""Partition anonymous lane values using their data movement, lifetime and fanout.

The graph can cover multiple steps. No operation names, IR numbers,
existing launches or warp roles are inputs to the placement algorithms.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from random import Random

from inst_mapping import topology
from inst_schedule import arrange, partition


@dataclass(frozen=True)
class Access:
    # Buffers name storage, ports name the actual views passed to CUDA.
    ports: tuple
    reads: frozenset
    writes: frozenset
    rows: int
    stageable: bool = False


class Timeline:
    """Convert accesses to recycled storage into RAW, WAR and WAW dependencies."""

    def __init__(self):
        self.graph = []
        self.costs = []
        self.access = []
        self.writers = defaultdict(set)
        self.readers = defaultdict(set)

    def extend(self, graph, costs, access, forward=None):
        """Within one expression expansion effect order is explicit in the DAG."""
        refs = {}
        stores = defaultdict(set)
        loads = defaultdict(set)
        for i, (op, c, a) in enumerate(zip(graph, costs, access, strict=True)):
            if forward and i in forward:
                j = forward[i]
                if (
                    self.costs[j].value.output != c.value.output
                    or self.access[j].rows != a.rows
                ):
                    raise ValueError("Incompatible forwarded fragment")
                refs[i] = j
                continue
            j = refs[i] = len(self.graph)
            deps = {refs[k] for k in op.grid_after}
            for k in a.reads | a.writes:
                deps.update(self.writers[k])
            for k in a.reads:
                loads[k].add(j)
            for k in a.writes:
                deps.update(self.readers[k])
                stores[k].add(j)
            self.graph.append(
                replace(
                    op,
                    inputs=tuple(refs[k] for k in op.inputs),
                    after=tuple(refs[k] for k in op.after),
                    grid_after=tuple(sorted(deps)),
                )
            )
            self.costs.append(c)
            self.access.append(a)
        for k in stores:
            self.writers[k] = stores[k]
            self.readers[k].clear()
        for k in loads:
            self.readers[k].update(loads[k])
        return refs

    def local(self, ids):
        """Make a complete expression subgraph. Only global edges can leave it."""
        new = {i: j for j, i in enumerate(ids)}
        if len(new) != len(ids):
            raise ValueError("Duplicate instruction")

        def remap(op):
            return replace(
                op,
                inputs=tuple(new[i] for i in op.inputs),
                after=tuple(new[i] for i in op.after),
                grid_after=tuple(new[i] for i in op.grid_after if i in new),
            )

        return [remap(self.graph[i]) for i in ids], [self.costs[i] for i in ids]


@dataclass(frozen=True)
class Budget:
    # Limits for code size, inactive lanes and input packet space per region.
    expressions: int = 192
    padding: float = 1.25
    ports: int = 12
    lookahead: int = 24
    cross: bool = False
    diversity: float = 0.0
    seed: int = 0


def windows(net, budget):
    """Keep register edges cheap by default. A subsequent cut may spill any of them.

    Form weak components of lane edges only. Pack the ready frontier by
    shape and pipe demand. A dependent component can join the same search
    window, where its independent sources can move across publication.
    """
    if not (
        budget.expressions >= 1
        and budget.padding >= 1
        and budget.ports >= 1
        and budget.lookahead >= 1
    ):
        raise ValueError("Invalid scheduling budget")
    graph = net.graph
    order = topology(graph)
    leader = list(range(len(graph)))

    def root(i):
        while i != leader[i]:
            leader[i] = leader[leader[i]]
            i = leader[i]
        return i

    for i in order:
        for j in graph[i].inputs + graph[i].after:
            a, b = root(i), root(j)
            if a != b:
                leader[max(a, b)] = min(a, b)
    members = defaultdict(list)
    parents = defaultdict(set)
    children = defaultdict(set)
    for i in order:
        k = root(i)
        members[k].append(i)
        for j in graph[i].grid_after:
            p = root(j)
            if k != p:
                parents[k].add(p)
                children[p].add(k)
    shapes = {}
    ports = {}
    pipes = {}
    for k, ids in members.items():
        shapes[k] = max(net.access[i].rows for i in ids)
        ports[k] = {p for i in ids for p in net.access[i].ports}
        if len(ports[k]) > budget.ports:
            raise ValueError("Operand packet overflow in a connected value")
        pipes[k] = Counter()
        for i in ids:
            pipes[k].update(dict(net.costs[i].value.service))
    rng = Random(budget.seed)
    pending = {k: len(parents[k]) for k in members}
    ready = {k for k in members if not parents[k]}
    done = 0
    while ready:
        batch = []
        taken = set()
        used = set()
        load = Counter()
        size = 0
        rows = 0
        while ready:
            # Bound the lookahead independently of the model size.
            fits = []
            for k in sorted(ready)[: budget.lookahead]:
                independent = taken.isdisjoint(parents[k])
                if batch and (
                    not budget.cross
                    and not independent
                    or len(batch) + len(members[k]) > budget.expressions
                    or len(used | ports[k]) > budget.ports
                ):
                    continue
                height = max(rows, shapes[k])
                work = size + shapes[k] * len(members[k])
                padding = height * (len(batch) + len(members[k])) / work
                if batch and padding > budget.padding:
                    continue
                overlap = sum((load & pipes[k]).values()) / max(
                    1, sum(pipes[k].values())
                )
                cost = padding - 1 + overlap * 0.15 - 0.08 * len(used & ports[k])
                if budget.diversity:
                    cost += rng.random() * budget.diversity
                fits.append((cost, k, height, work))
                if not batch and not budget.diversity:
                    break
            if not fits:
                break
            _, k, rows, size = min(fits)
            ready.remove(k)
            taken.add(k)
            used.update(ports[k])
            load.update(pipes[k])
            batch.extend(members[k])
            done += 1
            for j in children[k]:
                pending[j] -= 1
                if not pending[j]:
                    ready.add(j)
        if not batch:
            raise ValueError("No legal ready instruction")
        yield tuple(batch)
    if done != len(members):
        raise ValueError("A grid effect forms a cycle after grouping local values")


def place(
    graph,
    costs,
    access,
    hw,
    *,
    warps=1,
    ranks=1,
    copies=None,
    stages=0,
    pressure=1.0,
    spread=0.0,
    seed=0,
    jitter=0.0,
    cuts=(),
    edge="cuda",
    fabric="cluster",
    **kwargs,
):
    """Choose local resources independently in each window."""
    order, ctas = arrange(
        graph,
        costs,
        hw,
        warps=warps,
        ranks=ranks,
        pressure=pressure,
        spread=spread,
        seed=seed,
        jitter=jitter,
    )
    plan = partition(graph, order, ctas, cuts=cuts, edge=edge, fabric=fabric)
    rows = max(a.rows for a in access)
    return dict(
        plan,
        copies=min(rows, max(1, 8 // warps)) if copies is None else copies,
        stages=stages,
        **kwargs,
    )
