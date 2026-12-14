"""Import the full decode loop before selecting launch, CTA and warp boundaries."""

import re
from dataclasses import replace

from inst_network import Access, Timeline, windows
from inst_schedule import Machine, arrange, partition

from . import flow, lane_ops, schedule, streams
from .runtime import schedule_edges


def import_sites(model):
    """Bind arithmetic against the operand SSA, including scratch internal to attention."""
    ops = model.actions["instructions"]
    choices = {}
    for b in schedule.bindings(model):
        if b.pc not in choices or b.end < choices[b.pc].end:
            choices[b.pc] = b

    def names(i, key="inputs"):
        return tuple(v.split("@")[0] for v in ops[i][key])

    def outputs(i):
        return names(i, "outputs")

    pc = 0
    while pc < len(ops):
        if pc in choices:
            b = choices[pc]
        else:
            op = ops[pc]["op"]

            def site(kind, count, ports, pc=pc):
                return schedule.Binding(pc, pc + count, kind, ports)

            x = names(pc)
            if op == "load.bf16":
                b = site("project", 4, x + names(pc + 1)[1:] + outputs(pc + 3))
            elif op == "load.group":
                b = site("norm", 3, x + outputs(pc + 2))
            elif op == "silu.lowrank":
                b = site("activate", 2, x + outputs(pc + 1))
            elif op == "dot.query.key":
                b = site("ple_gate", 3, x + outputs(pc + 2))
            elif op == "conv.dilated":
                b = site("ple_add", 2, x)
            elif op == "conv.causal":
                b = site(
                    "convolve",
                    4,
                    x + names(pc + 3)[1:] + outputs(pc + 2) + outputs(pc + 3),
                )
            elif op == "head.rms":
                b = site("rotate", 3, x + outputs(pc + 2)[:1])
            elif op == "index.key.mean":
                b = site("rotate", 4, x + outputs(pc + 3)[:1])
            elif op == "index.dot":
                b = site("scores", 2, x + outputs(pc + 1))
            elif op == "select.top512":
                b = site("select", 1, x + names(pc - 2)[2:] + outputs(pc))
            elif op == "kv.load":
                ports = (
                    names(pc + 1)[1],
                    x[0],
                    names(pc + 3)[2],
                    x[1],
                    outputs(pc + 3)[0],
                    "partial",
                    *x[2:],
                )
                yield site("dot_qk", 2, ports)
                pc += 2
                yield site("softmax", 1, ports, pc)
                pc += 1
                b = site("dot_pv", 1, ports, pc)
            elif op == "top8.select":
                b = site("route", 3, x + outputs(pc)[:1] + outputs(pc + 2))
            elif op == "silu.mul":
                b = site("shared_act", 1, x + outputs(pc))
            elif op == "argmax.local":
                b = site("sample", 2, x + outputs(pc + 1))
            elif op == "token.publish":
                b = site("advance", 2, x)
            else:
                raise ValueError(f"Unimplemented instruction {pc} {op}")
        yield b
        pc = b.end


GET = re.compile(r"(a\.get(?:<[^>]+>)?\()(\d+)(\))")


def shape_options(model, b):
    if b.kind == "activate":
        key = model.actions["instructions"][b.pc - 4]["inputs"][0].split("@")[0]
        return {"rows": model.buf[key].shape[0]}
    return {}


def lower(model, b, hw, **params):
    params.update(shape_options(model, b))
    if b.kind == "expert":
        params["groups"] = model.buf[b.ports[0]].shape[-1] // 128
    if b.kind in ("scores", "rotate"):
        params["reverse"] = model.reverse_index
    if b.kind == "rotate":
        params["pooled"] = b.end - b.pc == 4
    if hasattr(lane_ops, b.kind):
        t = getattr(lane_ops, b.kind)(
            hw, b.pc, tuple(model.buf[k] for k in b.ports), **params
        )
    else:
        t = b.tile(model, hw, params)
    # Delay all mutable references including in-place writes across PDL.
    # Immutable parameters can be staged ahead of an incoming publication.
    mutable = {i for i, k in enumerate(b.ports) if k not in model.weights}
    for i, e in enumerate(t.expressions):
        if any(int(m[2]) in mutable for m in GET.finditer(e.body)):
            t.graph[i] = replace(t.graph[i], acquire=True)
    return t


def split_control(model, hw=None, warps=1):
    """Unfused differential control for checking every imported tensor."""
    hw = hw or Machine()
    cache = {}
    pending = []
    for site in import_sites(model):
        key = (
            site.kind,
            site.end - site.pc,
            tuple(shape_options(model, site).items()),
            tuple(model.buf[k].shape for k in site.ports),
        )
        if key not in cache:
            t = lower(model, site, hw)
            order, ranks = arrange(t.graph, t.costs, hw, warps=warps)
            plan = partition(t.graph, order, ranks)
            plan.update(copies=min(t.tiles, 8 // warps))
            cache[key] = t.tiles, tuple(streams.emit(t, plan))
        pending.append((site, cache[key]))
    flow.build(k.source for _, seq in cache.values() for k in seq)
    calls = []
    for b, (tiles, kernels) in pending:
        t = streams.Tile(tiles, [model.buf[k] for k in b.ports], hw)
        calls.extend(streams.bind(model, t, kernels, b.pc, b.end))
    schedule_edges(model.actions, calls)
    return calls


class Program:
    """Bind opaque addresses and lane expressions outside the scheduling interface."""

    def __init__(self, model, hw=None, *, steps=1, recipes=None, forward=True):
        self.model = model
        self.hw = hw or Machine()
        self.net = Timeline()
        self.expressions = []
        self.pointers = []
        self.by_id = {}
        self.aliases = {}
        self.actions = len(model.actions["instructions"])
        self.steps = steps
        if type(steps) != int or steps < 1:
            raise ValueError("Expected positive unroll count")
        cache = {}
        self.forwarded = 0
        self.views = {}
        for step in range(steps):
            for b in import_sites(model):
                params = (recipes or {}).get(b.pc, {})
                # Build fresh addresses on every occurrence. The cache
                # contains only the expression bodies and their contracts.
                key = (
                    b.kind,
                    b.end - b.pc,
                    tuple(shape_options(model, b).items()),
                    tuple(model.buf[k].shape for k in b.ports),
                )
                if key not in cache or params:
                    t = lower(model, b, self.hw, **params)
                    if not params:
                        cache[key] = t
                else:
                    t = cache[key]
                delta = step * self.actions + b.pc - t.expressions[0].pc
                ports = [model.buf[k] for k in b.ports] if not params else t.ports
                self.extend(b, t, ports, delta, forward)
        if len(self.expressions) != len(self.net.graph):
            raise ValueError("Incomplete program")

    def port(self, tensor):
        if id(tensor) not in self.by_id:
            port = self.by_id[id(tensor)] = len(self.pointers)
            self.pointers.append(tensor)
            # A port is a view. Aliases including low/coeff share the
            # allocation even when their view identities differ.
            self.aliases[port] = tensor.untyped_storage()._cdata
        return self.by_id[id(tensor)]

    def extend(self, b, t, ports, delta, forward):
        ids = [self.port(x) for x in ports]
        writable = set()
        for op in self.model.actions["instructions"][b.pc : b.end]:
            for dst in op["outputs"]:
                name = dst.split("@")[0]
                if name in self.model.buf:
                    writable.add(self.aliases[self.port(self.model.buf[name])])
        if b.kind in ("dot_qk", "softmax"):
            writable.add(self.aliases[ids[5]])
        accesses = []
        reuse = {}
        for i, e in enumerate(t.expressions):
            actual = tuple(
                sorted({int(m[2]) for m in GET.finditer(e.body + " " + e.address)})
            )
            views = tuple(ids[j] for j in actual)
            reads = frozenset(self.aliases[p] for p in views)
            stores = reads & writable if not e.dtype else frozenset()
            accesses.append(Access(views, reads, stores, e.extent, bool(e.address)))
            if forward and i in t.reads:
                p, view = t.reads[i]
                src = self.views.get((ids[p], view))
                if src is not None and self.net.access[src].rows == e.extent:
                    reuse[i] = src
                    continue
            self.expressions.append((replace(e, pc=e.pc + delta), ids))
        refs = self.net.extend(t.graph, t.costs, accesses, reuse)
        self.forwarded += len(reuse)
        for key in list(self.views):
            if self.aliases[key[0]] in writable:
                del self.views[key]
        for (p, view), i in t.writes.items():
            self.views[ids[p], view] = refs[i]

    def materialize(self, ids):
        graph, costs = self.net.local(ids)
        access = [self.net.access[i] for i in ids]
        ports = list(dict.fromkeys(p for a in access for p in a.ports))
        if len(ports) > 12:
            raise ValueError("Operand packet overflow")
        new = {p: j for j, p in enumerate(ports)}
        t = streams.Tile(
            max(a.rows for a in access), [self.pointers[p] for p in ports], self.hw
        )
        t.graph = graph
        t.costs = costs
        for i in ids:
            e, old = self.expressions[i]

            def map_port(m, old=old):
                return m[1] + str(new[old[int(m[2])]]) + m[3]

            t.expressions.append(
                replace(
                    e,
                    body=GET.sub(map_port, e.body),
                    address=GET.sub(map_port, e.address),
                )
            )
        return t, access


def inventory(program, budget):
    """Validate the complete order, then expire the physical reads of an operand."""
    groups = list(windows(program.net, budget))
    owner = {}
    for j, group in enumerate(groups):
        for i in group:
            if i in owner or any(p not in owner for p in program.net.graph[i].parents):
                raise ValueError("Invalid global issue order")
            owner[i] = j
    if len(owner) != len(program.net.graph):
        raise ValueError("Incomplete instruction graph")
    return groups


def compile_program(program, budget, decide, *, edge="cuda"):
    """A per-window policy selects ranks, order, copies, cuts and transports."""
    pending = []
    model = program.model
    groups = inventory(program, budget)
    last = {}
    cache = {}
    previous = False
    for j, ids in enumerate(groups):
        tile, access = program.materialize(ids)
        for e in tile.expressions:
            last[e.pc] = j
        trigger = (
            (edge(j, ids) if callable(edge) else edge)
            if j + 1 < len(groups)
            else "cuda"
        )
        if trigger not in ("cuda", "pdl"):
            raise ValueError("Invalid grid edge")
        plan = decide(j, tile, access)
        key = (
            tuple(tile.graph),
            tuple(replace(e, pc=0) for e in tile.expressions),
            repr(plan),
            previous,
            trigger,
        )
        if key not in cache:
            cache[key] = tuple(streams.emit(tile, plan, previous, trigger == "pdl"))
        pending.append((tile, cache[key]))
        previous = trigger == "pdl"
    flow.build(k.source for ks in cache.values() for k in ks)
    # A PC can span several grids or be forwarded, so record its logical
    # completion no earlier than the availability of its operand versions.
    publish = [[] for _ in pending]
    edges = []
    if set(last) != set(range(program.actions * program.steps)):
        raise ValueError("Missing realization of a logical instruction")
    for step in range(program.steps):
        offset = step * program.actions
        if step:
            for dep in model.actions["feedback"]:
                a = dep["producer"] + offset - program.actions
                b = dep["consumer"] + offset
                edges.append(dict(dep, producer=a, consumer=b))
                last[b] = max(last[b], last[a])
        for edge_record in model.actions["edges"]:
            a, b = (offset + edge_record[k] for k in ("producer", "consumer"))
            edges.append(dict(edge_record, producer=a, consumer=b))
            last[b] = max(last[b], last[a])
        for pc in range(offset, offset + program.actions):
            publish[last[pc]].append(pc)
    calls = []
    for j, ((tile, kernels), pcs) in enumerate(zip(pending, publish, strict=True)):
        # Worker state must be private to the actual launch group, even
        # when several groups hold only internal values of the same PC.
        calls_for_tile = streams.bind(model, tile, kernels, j, j)
        if pcs:
            ranges = []
            for pc in pcs:
                if ranges and ranges[-1][1] == pc:
                    ranges[-1] = (ranges[-1][0], pc + 1)
                else:
                    ranges.append((pc, pc + 1))
            lo, hi = ranges[0]
            calls_for_tile[-1] = replace(
                calls_for_tile[-1], first=lo, end=hi, extra=tuple(ranges[1:])
            )
        calls.extend(calls_for_tile)
    schedule_edges(
        {
            "instructions": model.actions["instructions"] * program.steps,
            "edges": edges,
            "feedback": [],
        },
        calls,
    )
    return calls
