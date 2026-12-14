"""Select implementations by SSA coverage and lower scheduled fragments on Hopper."""

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from inst_evolve import digest
from inst_schedule import Machine

from . import flow, fragments, iteration, joint, streams
from .cuda import InfeasiblePlacement
from .runtime import compile_graph, index_stage, schedule_edges

HERE = Path(__file__).resolve().parent


def version():
    h = hashlib.sha256(joint.version().encode())
    for name in (
        "schedule.py",
        "iteration.py",
        "streams.py",
        "streams.cuh",
        "fragments.py",
        "../inst_mapping.py",
        "../inst_schedule.py",
        "../inst_resources.py",
    ):
        h.update((HERE / name).read_bytes())
    return h.hexdigest()


@dataclass(frozen=True)
class Placement(joint.Placement):
    maps: tuple = ()
    repeat: int = 1
    join: str = "graph"
    entry_warps: int = 8
    broadcast_rows: int = 1
    disjoint: bool = False
    ahead: int = 0
    ahead_pc: int = -1
    route: str = "cta"

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "maps", tuple(self.maps))
        if not all(
            type(x) is int
            for x in (self.ahead_pc, self.ahead, self.repeat, self.broadcast_rows)
        ):
            raise ValueError("Expected integer feedback parameters")
        if type(self.disjoint) is not bool or self.route not in (
            "cta",
            "even",
            "odd",
            "sm",
        ):
            raise ValueError("Invalid feedback routing")
        if self.join not in ("fold", "pdl", "graph") or self.repeat not in (
            1,
            2,
            3,
            4,
            8,
        ):
            raise ValueError("Invalid feedback connection")
        if self.join != "graph" and (self.repeat == 1 or not self.advance):
            raise ValueError("A linked iteration needs a producer and consumer")
        if self.join == "fold" and self.retire:
            raise ValueError("Duplicate commit")
        if (
            self.ahead not in (0, 1, 2, 4, 8, 16)
            or self.ahead
            and (self.join == "graph" or self.ahead_pc < 0)
        ):
            raise ValueError("Invalid speculative read")
        if (
            self.broadcast_rows not in (1, 2, 4)
            or type(self.entry_warps) != int
            or not 1 <= self.entry_warps <= 32
        ):
            raise ValueError("Invalid replay geometry")


@dataclass(frozen=True)
class Binding:
    pc: int
    end: int
    kind: str
    ports: tuple

    def tile(self, model, hw, params):
        if self.kind == "splice":
            left, right = self.ports
            return streams.splice(
                left.tile(model, hw, params["left"]),
                right.tile(model, hw, params["right"]),
            )
        values = tuple(model.buf[k] for k in self.ports)
        if self.kind == "project" and params.get("packet"):
            values += flow.encoded(model, values[0], params.get("band", 110))
        return getattr(fragments, self.kind)(hw, self.pc, values, **params)


def bindings(model):
    """Recover arithmetic from versions and ports, without using launch names or roles."""
    ops = model.actions["instructions"]

    def source(n):
        return n.split("@", 1)[0]

    def inputs(i):
        return tuple(map(source, ops[i]["inputs"]))

    def out(i):
        return tuple(map(source, ops[i]["outputs"]))

    for i, node in enumerate(ops):
        op = node["op"]
        if op == "load.bf16":
            ports = inputs(i) + inputs(i + 1)[1:] + out(i + 3)
            if model.buf[ports[0]].shape[0] == 248320:
                continue
            yield Binding(i, i + 4, "project", ports)
            if (
                ops[i + 4]["op"] == "inject.residual"
                and ops[i + 3]["outputs"][0] in ops[i + 4]["inputs"]
            ):
                yield Binding(
                    i, i + 5, "project", (*ports, inputs(i + 4)[0], inputs(i + 4)[2])
                )
        elif op == "expert.select":
            yield Binding(
                i,
                i + 6,
                "expert",
                (
                    inputs(i + 1)[1],
                    inputs(i + 3)[2],
                    inputs(i + 2)[1],
                    inputs(i + 3)[3],
                    inputs(i)[0],
                    out(i + 5)[0],
                ),
            )
        elif op == "head.rms" and ops[i + 1]["op"] == "gate.sigmoid":
            yield Binding(i, i + 2, "gated", inputs(i) + out(i + 1))
        elif op == "state.load":
            yield Binding(
                i,
                i + 6,
                "delta",
                (inputs(i)[0], inputs(i + 2)[1], inputs(i + 1)[1], out(i + 5)[0]),
            )
        elif op == "absmax.128" and ops[i - 1]["op"] != "silu.mul":
            yield Binding(i, i + 3, "quantize", inputs(i) + out(i + 2))
        elif op == "silu.mul" and ops[i + 1]["op"] == "absmax.128":
            yield Binding(i, i + 4, "quantize", inputs(i) + out(i + 3))
        elif op == "sigmoid.gate":
            yield Binding(
                i, i + 2, "pointwise", inputs(i) + inputs(i + 1)[1:] + out(i + 1)
            )
        elif op == "weighted.reduce":
            yield Binding(i, i + 2, "combine", inputs(i) + out(i + 1))
        elif op == "inject.residual":
            yield Binding(i, i + 1, "inject", inputs(i))
        elif op == "embedding.load":
            yield Binding(
                i,
                i + 3,
                "embedding",
                inputs(i) + out(i) + inputs(i + 1)[2:] + inputs(i + 2)[1:] + out(i + 2),
            )


def capture_calls(model, calls):
    model.reset([42])
    stream = model.stream
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for c in calls:
            c.invoke(stream.cuda_stream)
    stream.synchronize()
    model.reset([42])
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        for c in calls:
            c.invoke(stream.cuda_stream)
    return g


class Compiler(joint.Compiler):
    def __init__(self, model):
        super().__init__(model)
        self.hw = Machine()
        self.available = {(b.pc, b.end): b for b in bindings(model)}
        for left in list(self.available.values()):
            for end in range(left.end + 1, left.end + 7):
                right = self.available.get((left.end, end))
                if (
                    right
                    and right.kind != "splice"
                    and (left.pc, end) not in self.available
                ):
                    self.available[left.pc, end] = Binding(
                        left.pc, end, "splice", (left, right)
                    )
        self.model.sms = torch.cuda.get_device_properties(0).multi_processor_count
        self.kernel_cache = {}
        self.fallback = None
        self.ordinary = {}

    def prepare(self, plans):
        super().prepare(plans)
        flow.build(src for p in plans for src in iteration.code(p))

    def materialize(self, b, layout, incoming, outgoing):
        params = layout["params"]
        self.validate(b, params)
        t = b.tile(self.model, self.hw, params)
        key = (
            digest(layout),
            t.tiles,
            b.kind,
            tuple((tuple(v.shape), v.dtype) for v in t.ports),
            incoming,
            outgoing,
        )
        if key not in self.kernel_cache:
            self.kernel_cache[key] = tuple(
                streams.emit(t, layout["plan"], incoming, outgoing)
            )
        return t, self.kernel_cache[key]

    def validate(self, b, params):
        if b.kind == "splice":
            self.validate(b.ports[0], params["left"])
            self.validate(b.ports[1], params["right"])
        if b.kind == "project" and bool(params.get("inject")) != (b.end == b.pc + 5):
            raise ValueError("Mismatched residual ownership")
        if (
            b.kind == "expert"
            and params.get("groups") != self.model.buf[b.ports[0]].shape[-1] // 128
        ):
            raise ValueError("Mismatched matrix tile")

    def overlay(self, calls, p, prepare=None):
        if not p.maps:
            return calls
        # Index the actual covered instructions, including noncontiguous
        # consumers. The importer is used only for remaining work.
        by_pc = {i: j for j, c in enumerate(calls) for i in c.instructions()}
        edits = {}
        dirty = set()
        taken = set()
        for layout in p.maps:
            for begin, end in layout["pcs"]:
                b = self.available[begin, end]
                ids = set(range(begin, end))
                if taken & ids:
                    raise ValueError("Overlapping stream assignments")
                taken.update(ids)
                edits[begin] = b, layout
                slots = {by_pc[i] for i in ids}
                if len(slots) > 1 or ids != set(calls[by_pc[begin]].instructions()):
                    dirty.update(slots)
        # A cut through a private implementation dissolves all of its
        # producers, consumers and private temporaries, never an arbitrary
        # prefix of the enclosing calls. Close over the split operand ABI.
        if dirty:
            if self.fallback is None:
                self.fallback = compile_graph(self.model, {})
            native = {i: c for c in self.fallback for i in c.instructions()}
            while True:
                touched = {pc for j in dirty for pc in calls[j].instructions()}
                for pc in list(touched):
                    touched.update(native[pc].instructions())
                spans = []
                for j in sorted(dirty):
                    a = list(calls[j].instructions())
                    if a:
                        spans.append((min(a), max(a)))
                # Two disjoint projections in different layers should
                # never force all the work between them to be dissolved.
                for a, z in spans:
                    touched.update(range(a, z + 1))
                more = {by_pc[pc] for pc in touched}
                if more <= dirty:
                    break
                dirty.update(more)
            seen = set()
            fresh = []
            for j, c in enumerate(calls):
                if j not in dirty:
                    fresh.append(c)
                    continue
                for pc in sorted(c.instructions()):
                    if pc in seen:
                        continue
                    if pc in edits:
                        b, _ = edits[pc]
                        fresh.append(
                            replace(c, first=b.pc, end=b.end, extra=(), flags=0)
                        )
                        seen.update(range(b.pc, b.end))
                    elif pc not in taken:
                        raw = native[pc]
                        if set(raw.instructions()) & taken:
                            raise InfeasiblePlacement("Partial native collective")
                        fresh.append(raw)
                        seen.update(raw.instructions())
            # Restore SSA order inside each contiguous replacement. A
            # specialized launch can have covered a later branch early.
            calls = fresh
            i = 0
            while i < len(calls):
                if calls[i].first not in touched:
                    i += 1
                    continue
                j = i + 1
                while j < len(calls) and calls[j].first in touched:
                    j += 1
                calls[i:j] = sorted(calls[i:j], key=lambda v: v.first)
                if j < len(calls) and calls[j].flags & 1:
                    # CUDA discharges a programmatic predecessor at kernel
                    # completion even when its body issues no early trigger.
                    calls[j - 1] = replace(calls[j - 1], flags=calls[j - 1].flags | 2)
                i = j
        result = []
        for c in calls:
            if c.first not in edits or not c.end:
                result.append(c)
                continue
            b, layout = edits.pop(c.first)
            if list(c.instructions()) != list(range(b.pc, b.end)):
                raise InfeasiblePlacement("Unsupported crossed owner")
            t, kernels = self.materialize(
                b,
                layout,
                bool(c.flags & 1 and layout.get("acquire", True)),
                bool(c.flags & 2),
            )
            if prepare is not None:
                prepare.update(k.source for k in kernels)
            else:
                flow.build(k.source for k in kernels)
                result.extend(streams.bind(self.model, t, kernels, b.pc, b.end))
        if edits:
            raise ValueError("Unbound expression")
        if prepare is None:
            schedule_edges(self.model.actions, result)
        return result

    def base(self, options, p):
        reduced = joint.Placement(
            **{
                k: v
                for k, v in p.record().items()
                if k in joint.Placement.__dataclass_fields__
            }
        )
        key = digest(options), digest(reduced.record())
        if key not in self.ordinary:
            if len(self.ordinary) >= 12:
                self.ordinary.pop(next(iter(self.ordinary)))
            self.ordinary[key] = super().calls(options, reduced)
        return self.ordinary[key]

    def calls(self, options, p):
        return self.overlay(self.base(options, p), p)

    def capture(self, options, p, dense=False):
        calls = [x for x in self.calls(options, p) if not dense or not index_stage(x)]
        one = capture_calls(self.model, calls)
        if p.repeat == 1:
            return one
        if not isinstance(self.model, iteration.Decoder):
            raise ValueError("Linked capture requires the multi-step decoder")
        linked = iteration.chain(self, calls, p)
        return iteration.Group(one, capture_calls(self.model, linked), p.repeat)
