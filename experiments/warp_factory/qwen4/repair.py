"""Revisit packet reads after placing the terminal reduction.

Keep the original flow backend and full-projection archives independently
usable. Only direct, losslessly packed dot tiles get another lowering here.
"""

import ctypes as C
import hashlib
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from . import flow, greedy, span
from .cuda import Args, InfeasiblePlacement, substitute
from .runtime import compile_graph, schedule_edges


def version():
    return hashlib.sha256(Path(__file__).read_bytes() + greedy.version().encode()).hexdigest()


@dataclass(frozen=True)
class Placement(greedy.Placement):
    # Index by the number of 2048-column pieces contributing to each row.
    # Empty fields preserve the original lowering independently at each site.
    one: str = ""
    two: str = ""

    def __post_init__(self):
        super().__post_init__()
        for choice in (self.one, self.two):
            if choice:
                decode(choice)


def decode(choice):
    memory, traversal, ceiling = choice.split("/")
    if memory not in ("local", "global", "stream") or traversal not in ("linear", "paired"):
        raise ValueError(f"Invalid record assignment {choice}")
    cap = int(ceiling)
    if cap not in (0, 56, 64, 72, 80, 88, 96):
        raise ValueError(f"Unknown register budget {cap}")
    return memory, traversal, cap


@lru_cache(None)
def header():
    """Specialize only the access to a correction and the order of independent restores."""
    raw = Path(__file__).with_name("flow.cuh").read_text()
    first = raw.index("template <unsigned Base>\nD uint4 restore_fragment")
    last = raw.index("// Duplicate cheap producers", first)
    # Reuse the common weight_packet helper from the base header.
    helper = raw.index("template <int Read> D uint4 weight_packet", first)
    dot = raw.index("template <int Parts, unsigned Base,", helper)
    snippet = raw[first:helper] + raw[dot:last]
    snippet = substitute(snippet, "template <unsigned Base>", "template <int Read, unsigned Base>")
    snippet = substitute(
        snippet, "    if (c == 0xffffffffu)\n        return __ldcg(repairs + d.x * 32 + lane);", ""
    )
    snippet = substitute(snippet, "    return make_uint4(", "    auto unpacked = make_uint4(")
    snippet = substitute(
        snippet,
        "0x7362));\n}",
        """0x7362));
    if (c == 0xffffffffu) {
        auto ptr = repairs + d.x * 32 + lane;
        if constexpr (Read == 0) return *ptr;
        if constexpr (Read == 1) return __ldcg(ptr);
        if constexpr (Read == 2) return __ldcs(ptr);
    }
    return unpacked;
}""",
    )
    snippet = substitute(
        snippet,
        "template <int Parts, unsigned Base,",
        "template <int Repair, bool Paired, int Parts, unsigned Base,",
    )
    snippet = substitute(
        snippet,
        """    for (int i = 0; i < 8; ++i)
        w[i] = restore_fragment<Base>(parts[i % 2], a.get<uint4>(10), i / 2);""",
        """    for (int j = 0; j < 8; ++j) {
        int i = Paired ? j / 4 + (j % 4) * 2 : j;
        w[i] = restore_fragment<Repair, Base>(parts[i % 2], a.get<uint4>(10), i / 2);
    }""",
    )
    # The fragment index for each original K term is unchanged. Keep the
    # demand loads, incoming wait, sequential FP32 fold and publication.
    return (
        "\n#ifndef WF_PACKET_REPAIR\n#define WF_PACKET_REPAIR\nnamespace repair {\n"
        + snippet
        + "\n}\n#endif\n"
    )


def emit(view, raw, cfg, placement):
    """Return a launch only for a recognized, unchanged packet ABI."""
    if not cfg.get("packet") or cfg.get("hint") or cfg.get("length", 1) != 1:
        return None
    shape = flow.packet(view, raw, 1)
    if not shape or shape[0][0] != 2048:
        return None
    choice = {1: placement.one, 2: placement.two}.get(shape[0][2])
    if not choice:
        return None
    memory, order, cap = decode(choice)
    registers = {str(raw.first): cap} if cap else {}
    codes = set()
    flow.lower(view, [raw], dict(cfg, registers=registers), codes)
    (src,) = codes
    index = ("local", "global", "stream").index(memory)
    return header() + substitute(
        src, "packet_dot<", f"repair::packet_dot<{index},{int(order == 'paired')},"
    )


def bind(view, call, raw, cfg, code):
    """Bind the same row operands and PDL flags to the specialized entry."""
    if call.extra or raw.end != call.end or call.flags != raw.flags & 3 or len(raw.operands) > 9:
        raise ValueError("Incompatible packed tile")
    payload = flow.encoded(view, raw.operands[0], cfg.get("band", 108))
    a = Args((C.c_void_p * 12)(*(v.data_ptr() for v in raw.operands)), raw.n, 0, raw.s, raw.flags)
    a.p[9], a.p[10] = (t.data_ptr() for t in payload)
    scratch = C.c_void_p(view.flow_workspace[raw.first].data_ptr())
    params = (C.c_void_p * 2)(C.addressof(a), C.addressof(scratch))
    mod, fn = flow._MODULES[code]
    info = (C.c_int * 4)()
    if mod.issue(fn, 1, call.threads, 0, 0, None, None, info):
        raise RuntimeError("Could not query packet occupancy")
    if not info[3]:
        raise InfeasiblePlacement(call.first)
    name = "repair_" + hashlib.sha256(code.encode()).hexdigest()[:12]
    view.lib.resources[f"{name}/{call.threads}"] = dict(
        zip(("registers", "shared", "local", "active"), info, strict=True)
    )

    def invoke(stream, keep=(a, scratch, payload)):
        if mod.issue(fn, call.grid, call.threads, 0, call.flags & 1, params, stream, None):
            raise RuntimeError(f"Packet issue failed at {call.first}")

    return replace(call, name=name, invoke=invoke)


class Compiler(greedy.Compiler):
    def __init__(self, model):
        super().__init__(model)
        self.raw = {}

    def tiles(self, options, p):
        from inst_evolve import digest

        key = digest(options), p.hint
        if key not in self.raw:
            opts, layout = self.layout(options, p)
            calls = compile_graph(self.view, opts)
            span.signal(calls, layout)
            flow.protect(self.view, calls, layout)
            span.connect(self.view, calls, layout)
            self.raw[key] = {
                c.first: (c, layout[str(c.first)])
                for c in calls
                if layout.get(str(c.first), {}).get("packet")
            }
        return self.raw[key]

    def prepare_tiles(self, options, plans):
        flow.build(
            {
                code
                for p in plans
                for raw, cfg in self.tiles(options, p).values()
                if (code := emit(self.view, raw, cfg, p))
            }
        )

    def calls(self, options, p):
        calls = super().calls(options, p)
        if not p.one and not p.two:
            return calls
        tiles = self.tiles(options, p)
        programs = {pc: code for pc, (raw, cfg) in tiles.items() if (code := emit(self.view, raw, cfg, p))}
        flow.build(programs.values())
        result = [
            bind(self.view, c, *tiles[c.first], programs[c.first]) if c.first in programs else c
            for c in calls
        ]
        if sum(c.name.startswith("repair_") for c in result) != len(programs):
            raise ValueError("A packet was absorbed by another launch")
        schedule_edges(self.model.actions, result)
        return result
