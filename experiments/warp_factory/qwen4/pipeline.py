"""Schedule advisory reads inside existing warp streams, including loop iterations."""

import ctypes as C
import hashlib
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from . import flow, repair, span
from .cuda import Args, InfeasiblePlacement, substitute
from .runtime import compile_graph, schedule_edges

HERE = Path(__file__).parent
MIB = 1 << 20


def version():
    return hashlib.sha256(
        Path(__file__).read_bytes()
        + (HERE / "pipeline.cuh").read_bytes()
        + repair.version().encode()
    ).hexdigest()


@dataclass(frozen=True)
class Move:
    # Group equivalent issue slots by the structure of the executing team.
    site: str
    at: int
    mib: int
    route: str = "all"
    first: int = 0
    count: int = 1
    kib: int = 16
    reverse: bool = False
    distance: int = 1

    def __post_init__(self):
        if self.site not in ("local", "cyclic", "warp16", "warp32"):
            raise ValueError("Unknown issue site")
        if self.route not in ("all", "even", "odd") or type(self.reverse) is not bool:
            raise ValueError("Invalid block assignment")
        for k, domain in (
            ("at", range(64 if self.site == "cyclic" else 4)),
            ("mib", range(65)),
            ("first", range(32)),
            ("count", range(1, 33)),
            ("kib", (4, 8, 16, 32)),
            ("distance", range(1, 17)),
        ):
            if type(getattr(self, k)) is not int or getattr(self, k) not in domain:
                raise ValueError(f"Invalid movement field {k}")

    def arguments(self):
        return (
            self.at,
            ("all", "even", "odd").index(self.route),
            self.first,
            self.count,
            self.kib * 1024,
            self.mib * MIB,
            int(self.reverse),
        )


@dataclass(frozen=True)
class Placement(repair.Placement):
    moves: tuple = ()
    # Zero group preserves the original cyclic mapping.
    group: int = 0
    terms: int = 128
    atomic: bool = False
    broadcast: bool = False
    writer: int = -1
    slot: int = 2
    send: int = -1
    forward: int = -1

    def __post_init__(self):
        super().__post_init__()
        for k, valid in (
            ("writer", range(-1, 32)),
            ("slot", range(4)),
            ("send", range(-1, 5)),
            ("forward", range(-1, 5)),
        ):
            if type(getattr(self, k)) is not int or getattr(self, k) not in valid:
                raise ValueError(f"Unknown placement {k}")
        moves = tuple(m if isinstance(m, Move) else Move(**m) for m in self.moves)
        if len({m.site for m in moves}) != len(moves):
            raise ValueError("Overlapping issuers")
        object.__setattr__(self, "moves", tuple(sorted(moves, key=lambda x: x.site)))
        if (
            type(self.group) is not int
            or self.group not in (0, 2, 4, 8, 16)
            or type(self.terms) is not int
            or self.terms not in (32, 64, 128)
            or type(self.atomic) is not bool
            or type(self.broadcast) is not bool
        ):
            raise ValueError("Invalid cyclic team")


# The adapter exposes insertion points, independently of the consumer.
# The optimizer only sees resource geometry, phase and lookahead.
ADAPTERS = {
    "contract": (
        "replica.cuh",
        "squeeze",
        "template <int W,",
        "// One or several independent output",
    ),
    "joint": ("axes.cuh", "split_dot", "template <int G,", "// Split one projection"),
    "carry": ("carry.cuh", "ordered_fold", "template <int G,", None),
}


@lru_cache(None)
def header(link):
    file, name, start, end = ADAPTERS[link]
    raw = (HERE / file).read_text()
    a = raw.rindex(start, 0, raw.index("D void " + name))
    body = raw[a : raw.index(end, a) if end else None]
    body = substitute(
        body,
        "template <",
        "template <int When, int Route, int First, int Count, int Bytes, int Limit, bool Reverse, int Blocks, ",
    )
    body = substitute(body, "void " + name, "void phased_" + name)
    issue = "move_stripes<Route,First,Count,Bytes,Limit,Reverse,Blocks>(a);"
    if link == "carry":
        issue = (
            """{
            if constexpr (First == 0 && Count == G && !Reverse && !Route) {
                if (!lane)
                    for (int i = blockIdx.x + warp * Blocks; i < Limit / Bytes; i += Blocks * G)
                        asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;" ::
                                     "l"(a.get<char>(11) + i * Bytes),"n"(Bytes) : "memory");
            } else """
            + issue
            + "}"
        )
        wait = "        if (!block)\n            wait_in(a);"
        body = substitute(
            body, wait, "        if (block == When * G * W) " + issue + "\n" + wait
        )
    else:
        for i in range(4):
            mark = f"    announce<Send, {i}>(a);"
            body = substitute(
                body, mark, mark + f"\n    if constexpr (When == {i}) " + issue
            )
    guard = f"WF_PHASED_{name.upper()}"
    return (
        "\n#ifndef WF_MOVE_STRIPES\n#define WF_MOVE_STRIPES\n"
        + (HERE / "pipeline.cuh").read_text()
        + "\n#endif\n"
        + f"#ifndef {guard}\n#define {guard}\n"
        + body
        + "\n#endif\n"
    )


def emit(view, parts, cfg, move):
    """Generate the parent arithmetic with the selected independent issue."""
    programs = set()
    flow.lower(view, parts, {k: v for k, v in cfg.items() if k != "hint"}, programs)
    (src,) = programs
    if not move or not move.mib:
        return src
    link = cfg["link"]
    symbol = ADAPTERS[link][1] + "<"
    if link == "contract" and move.count == 1:
        from inst_sm import prefetch

        mark = f"    announce<Send, {move.at}>(a);"
        hint = prefetch(
            "a.get(11)",
            move.mib * MIB,
            move.kib * 1024,
            256,
            route="cta" if move.route == "all" else move.route,
            warp=move.first,
            late=move.reverse,
        )
        suffix = hashlib.sha256((hint + mark).encode()).hexdigest()[:12]
        raw = (HERE / "replica.cuh").read_text()
        begin = raw.rindex("template <int W,", 0, raw.index("D void squeeze"))
        body = raw[begin : raw.index("// One or several independent output", begin)]
        body = substitute(body, mark, mark + hint)
        body = substitute(body, "void squeeze", "void issue_" + suffix)
        guard = f"WF_ONE_{suffix}"
        return f"\n#ifndef {guard}\n#define {guard}\n{body}\n#endif\n" + substitute(
            src, symbol, f"issue_{suffix}<"
        )
    args = ",".join(
        map(str, (*move.arguments(), parts[0].grid if link == "carry" else 0))
    )
    return header(link) + substitute(src, symbol, "phased_" + symbol + args + ",")


def target(view, layout, call, move):
    op = view.actions["instructions"][call.first]
    if not op["inputs"] or op["inputs"][0] not in view.weights:
        raise InfeasiblePlacement("Lookahead requires an immutable input")
    w = view.weights[op["inputs"][0]]
    consumer = layout.get(str(call.first), {})
    if consumer.get("packet"):
        w = flow.encoded(view, w, consumer.get("band", 108))[0]
    if not w.is_contiguous() or w.data_ptr() % 16 or w.nbytes < move.mib * MIB:
        raise InfeasiblePlacement(
            f"Lookahead beyond {op['inputs'][0]} at {call.first}, {w.nbytes} bytes"
        )
    return w


def bind(view, call, parts, program, threads, operand):
    expected = tuple((c.first, c.end) for c in parts[1:]) + tuple(
        r for c in parts for r in c.extra
    )
    # The ranked partition also retires the deferred conversion and
    # side range. Reuse its previously validated physical owner.
    if len(parts) == 2 and len(parts[0].operands) == 10:
        expected = ((parts[1].first, parts[1].end),) + parts[0].extra + parts[1].extra
        if not all(r in call.extra for r in expected):
            raise ValueError("Missing publication range")
        expected = call.extra
    if (
        call.extra != expected
        or call.end != parts[0].end
        or len(parts[-1].operands) > 11
    ):
        raise ValueError(
            f"Mismatched issuing team {call.first}, {call.extra} vs {expected}"
        )
    args = [
        Args(
            (C.c_void_p * 12)(*(t.data_ptr() for t in c.operands)), c.n, 0, c.s, c.flags
        )
        for c in parts
    ]
    if operand is not None:
        args[-1].p[11] = operand.data_ptr()
    counter = C.c_void_p(view.flow_workspace[call.first].data_ptr())
    params = (C.c_void_p * (len(args) + 1))(*(C.addressof(a) for a in (*args, counter)))
    mod, fn = flow._MODULES[program]
    name = "phase_" + hashlib.sha256(program.encode()).hexdigest()[:12]
    key = f"{name}/{threads}"
    if key not in view.lib.resources:
        info = (C.c_int * 4)()
        if mod.issue(fn, 1, threads, 0, 0, None, None, info):
            raise RuntimeError("Failed to query issue resources")
        view.lib.resources[key] = dict(
            zip(("registers", "shared", "local", "active"), info, strict=True)
        )
    if not view.lib.resources[key]["active"]:
        raise InfeasiblePlacement(key)

    def invoke(stream, keep=(args, counter, operand)):
        if mod.issue(fn, call.grid, threads, 0, call.flags & 1, params, stream, None):
            raise RuntimeError(f"Phased issue failed at {call.first}")

    return replace(call, name=name, threads=threads, invoke=invoke)


@lru_cache(None)
def writer_header():
    """Move the early reads and their register-resident epilogue together."""
    text = (HERE / "span.cuh").read_text()
    body = text[
        text.index("template <int W, int Early") : text.index("// Map a side stream")
    ]
    body = substitute(
        body, "template <int W,", "template <int Writer, int Slot, int W,"
    )
    body = substitute(body, "void reduce_experts", "void phased_reduce")
    body = substitute(
        body, "    int expert;", "    static_assert(J == 1 && W == 4);\n    int expert;"
    )
    # A reader of shared partials must participate in their publication.
    # Rotate the whole named-barrier team so the reader is always rank zero.
    body = substitute(
        body,
        "if (warp < Folders) {",
        "int member = (warp + 32 - Writer) & 31;\n        if (member < Folders) {",
    )
    body = substitute(body, "int h = tid / 16;", "int h = member * 2 + lane / 16;")
    body = substitute(
        body, "    if (tid < J * 16)", "    if (warp == Writer && lane < 16)"
    )
    body = substitute(body, "int j = tid / 16, c = tid % 16;", "int j = 0, c = lane;")
    body = (
        body.replace("16 + tid", "16 + lane")
        .replace("tid < N", "lane < N")
        .replace("sh[tid]", "sh[lane]")
    )
    if body.count("if (tid < 16)") != 2:
        raise ValueError("Changed early or dependent reader")
    body = body.replace("if (tid < 16)", "if (warp == Writer && lane < 16)")
    # The residual and coefficients are already certified early inputs by
    # stripe.partition. Gathered probabilities stay behind the original wait.
    a = body.index("    B saved[4]")
    b = body.index("    if constexpr (Ahead & 3)", a)
    c = body.index("    float scales[Groups]", b)
    setup = body[a:b] + "    auto fetch = [&]() {\n" + body[b:c] + "    };\n"
    body = body[:a] + body[c:]
    body = substitute(body, "    int expert;", setup + "    int expert;")
    for phase, mark in enumerate(
        (
            "    int expert;",
            "    uint4 data[Groups][4];",
            "    float scales[Groups];",
            "    wait_in(a);",
        )
    ):
        body = substitute(
            body, mark, f"    if constexpr (Slot == {phase}) fetch();\n" + mark
        )
    return (
        "\n#ifndef WF_PHASED_REDUCE\n#define WF_PHASED_REDUCE\n" + body + "\n#endif\n"
    )


def writer(view, group, cfg, p):
    """Recover the same logical row and side inputs as stripe.partition."""
    if not (
        len(group) == 6
        and cfg.get("rank")
        and cfg.get("pair")
        and cfg.get("repeat")
        and cfg.get("warps") == 4
        and cfg.get("rows") == 0
        and cfg.get("direct")
        and cfg.get("ahead") == 5
    ):
        raise InfeasiblePlacement(
            "Needs independent residual inputs and a 32-warp team"
        )
    _, route, up, _, down, out = group
    ports = down.operands + up.operands[6:8] + (up.operands[5], route.operands[0])
    parts = [replace(down, operands=ports), out]
    codes = set()
    if p.send >= 0:
        cfg = dict(cfg, announce=p.send)
    flow.lower(view, parts, dict(cfg, link="stripe_back"), codes)
    (src,) = codes
    if p.writer >= 0:
        src = writer_header() + substitute(
            src, "reduce_experts<", f"phased_reduce<{p.writer},{p.slot},"
        )
    return parts, src, 1024, None


class Compiler(repair.Compiler):
    def __init__(self, model):
        super().__init__(model)
        self.sites = {}

    def streams(self, options, p):
        from inst_evolve import digest

        key = digest(options), p.hint, p.bits
        if key not in self.sites:
            opts, layout = self.layout(options, p)
            raw = compile_graph(self.view, opts)
            span.signal(raw, layout)
            flow.protect(self.view, raw, layout)
            span.connect(self.view, raw, layout)
            result = []
            for i, c in enumerate(raw):
                cfg = layout.get(str(c.first), {})
                link = cfg.get("link")
                if link == "ranks":
                    result.append(("writers", raw[i : i + cfg["length"]], cfg, []))
                    continue
                if link not in ADAPTERS:
                    continue
                n = cfg.get("length", 1)
                if link == "contract":
                    site = f"warp{cfg['warps']}"
                else:
                    site = "local" if link == "joint" else "cyclic"
                # Count immutable input streams, skipping intermediate activations.
                future = []
                for other in raw[i + n : i + n + 32]:
                    ins = self.view.actions["instructions"][other.first]["inputs"]
                    if ins and ins[0] in self.view.weights:
                        future.append(other)
                result.append((site, raw[i : i + n], cfg, future))
            self.sites[key] = layout, result
        return self.sites[key]

    def programs(self, options, p):
        self.view.weights[self.mv.reads[0]] = (
            self.encoded[p.bits][0] if p.hint == "codes" else self.operands[0]
        )
        layout, streams = self.streams(options, p)
        moves = {m.site: m for m in p.moves}
        found = set()
        result = {}
        for site, parts, cfg, future in streams:
            if site == "writers":
                if p.writer >= 0 or p.send >= 0:
                    result[parts[-2].first] = writer(self.view, parts, cfg, p)
                continue
            move = moves.get(site)
            if site == "local" and p.forward >= 0:
                cfg = dict(cfg, announce=p.forward)
            elif site == "cyclic" and p.group:
                cfg = dict(
                    cfg,
                    warps=p.group,
                    terms=p.terms,
                    atomic=p.atomic,
                    broadcast=p.broadcast,
                )
            elif not move:
                continue
            warps = 32 // cfg["pack"] if site == "local" else cfg["warps"]
            operand = None
            if move and move.mib:
                if move.first + move.count > warps or move.distance > len(future):
                    raise InfeasiblePlacement("No such warp or future operand")
                if site == "cyclic" and move.at * warps * cfg["terms"] >= 2048:
                    raise InfeasiblePlacement("Missing loop iteration")
                operand = target(self.view, layout, future[move.distance - 1], move)
            found.add(site)
            result[parts[0].first] = (
                parts,
                emit(self.view, parts, cfg, move),
                warps * 32,
                operand,
            )
        if moves.keys() - found or (p.group and "cyclic" not in found):
            raise InfeasiblePlacement("Unavailable issuing stream")
        return result

    def calls(self, options, p):
        calls = super().calls(options, p)
        if not p.moves and not p.group and max(p.writer, p.send, p.forward) < 0:
            return calls
        programs = self.programs(options, p)
        flow.build(x[1] for x in programs.values())
        result = [
            bind(self.view, c, *programs[c.first]) if c.first in programs else c
            for c in calls
        ]
        if len(programs) != sum(c.name.startswith("phase_") for c in result):
            raise ValueError("Overlapping issue slots")
        schedule_edges(self.model.actions, result)
        return result
