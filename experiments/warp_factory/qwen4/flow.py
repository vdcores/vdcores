"""Lower warp actions into mixed static, persistent and queued CUDA launches."""

import ctypes as C
import hashlib
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import torch
from inst_sm import prefetch

from . import packets, replica, span, stripe, traffic
from .cuda import (
    Args,
    InfeasiblePlacement,
    actions,
    compile_cuda,
    index_actions,
    substitute,
    virtual_actions,
)
from .runtime import Call, compile_graph, index_stage, schedule_edges


@lru_cache(None)
def header():
    # The same device code runs under a virtual CTA rank and width. Named
    # barrier 1 covers the active warps, barrier 0 covers the entire worker.
    src = substitute(virtual_actions(), "#define nt int(blockDim.x)", "#define nt (a.flags>>8)")
    src = src.replace("blocksum(", "blocksum(a,").replace(
        "float blocksum(a,float x)", "float blocksum(Args a,float x)"
    )
    src = src.replace("__syncthreads();", 'asm volatile("bar.sync 1, %0;" :: "r"(nt) : "memory");')
    return (
        packets.source()
        + "\n#include <cuda/atomic>\n#include <cooperative_groups.h>\n"
        + src
        + "\n#undef cta\n#undef nt\n#undef idx\n"
        + Path(__file__).with_suffix(".cuh").read_text()
        + Path(__file__).with_name("carry.cuh").read_text()
        + Path(__file__).with_name("replica.cuh").read_text()
        + Path(__file__).with_name("axes.cuh").read_text()
        + Path(__file__).with_name("span.cuh").read_text()
        + Path(__file__).with_name("stripe.cuh").read_text()
        + Path(__file__).with_name("launch.cuh").read_text()
    )


@dataclass(frozen=True)
class Phase:
    name: str
    grid: int
    threads: int
    flags: int
    fragment: tuple = ()
    issue: int = 0
    quantum: int = 0
    stripes: int = 1
    waves: int = 0

    @property
    def warps(self):
        return self.threads // 32


def packet(model, c, streams):
    """Resolve a warp tile's operand shape from its input port and fragment layout."""
    ops = [model.actions["instructions"][pc]["op"] for pc in c.instructions()]
    if ops[:4] != ["load.bf16", "dot.f32", "reduce.k", "store.bf16"]:
        return None
    rows, k = c.operands[0].shape
    if k == 256 and ops[4:] == ["sigmoid.gate", "mix.four"]:
        if streams not in (1, 2, 4):
            raise ValueError("Expected a divisor of four")
        return (256, streams, 0), rows // streams
    splits = {2048: 1, 4096: 2, 8192: 8}
    if k not in splits or ops[4:] not in (
        [],
        ["silu.lowrank", "sigmoid.inject"],
        ["inject.residual"],
    ):
        return None
    if c.flags & 56:
        return None
    return (k // splits[k], 1, splits[k]), rows * splits[k]


@lru_cache(None)
def natives():
    return set(re.findall(r"^KERNEL\((\w+)\)", actions(), re.M))


def resolve(model, calls, conf):
    phases = []
    for i, c in enumerate(calls):
        if not c.operands or c.threads % 32:
            raise ValueError("A host primitive is a launch boundary")
        f = conf.get("fragments", {}).get(str(i))
        width = c.threads
        grid = c.grid
        desc = ()
        issue = i
        if f is not None:
            form = packet(model, c, f.get("streams", 1))
            if not form:
                raise ValueError("Missing register tile variant")
            desc, teams = form
            width = 32 * f.get("warps", width // 32)
            if (
                not 32 <= width <= 1024
                or teams % (width // 32)
                or (width // 32) % (desc[2] or (4 // desc[1]))
            ):
                raise ValueError("Partition splits a collective")
            grid = teams // (width // 32)
            issue = f.get("issue", i)
            if not 0 <= issue <= i:
                raise ValueError("Late or out-of-range issue")
            output = model.actions["instructions"][c.first]
            if any(n not in model.weights for n in output["inputs"]):
                raise ValueError("Only immutable inputs may cross a cut")
        q = conf.get("queues", {}).get(str(i), 0)
        stripes = conf.get("stripes", 1) if q else 1
        if q not in (0, 1, 2, 4, 8, 16) or stripes not in (1, 2, 4, 8, 16):
            raise ValueError("Bad queue geometry")
        if q and issue != i:
            raise ValueError("Runtime ticket must precede a register load")
        name = c.name
        if name not in natives():
            raise ValueError("Unavailable device primitive")
        if str(i) in conf.get("redux", []):
            name = {"dispatch": "ordered_join", "route": "ordered"}[name]
        waves = conf.get("waves", 0) if q else 0
        if type(waves) is not int or not 0 <= waves <= 16:
            raise ValueError("Bad number of offline waves")
        phases.append(Phase(name, grid, width, c.flags, desc, issue, q, stripes, waves))
    return tuple(phases)


def load_code(i, p, j, decl):
    cols, streams, parts = p.fragment
    rank = f"(({j})*{p.warps}+warp)"
    row = rank if parts else f"({rank}/{4 // streams}+({rank}%{4 // streams})*{streams * 2048})"
    return (f"Fragments<{cols},{streams}> f{i};" if decl else "") + f"f{i}.issue(a{i}.get(0),{row},2048);"


def body(i, p, j, first=False):
    rank = f"(({j})*{p.warps}+warp)"
    if not p.fragment:
        code = f"a{i}.k={j};run_{p.name}(a{i});"
    else:
        cols, streams, parts = p.fragment
        code = "" if first else load_code(i, p, j, True)
        code += (
            f"split_dot<{cols},{parts}>(a{i},f{i},{rank});"
            if parts
            else f"mix_dot<{streams}>(a{i},f{i},{rank});"
        )
    return f"if(tid<{p.threads}){{{code}}}"


def emit(phases, link, hint=""):
    """A link is emitted at a data frontier, independently of who takes each job."""
    if link not in ("atomic", "grid", "last", "none"):
        raise ValueError(link)
    if link == "last" and len(phases) != 2:
        raise ValueError("Last arrival owns only one continuation")
    if link == "none" and len(phases) != 1:
        raise ValueError("Missing connection")
    if len(phases) > 16:
        raise ValueError("Counter workspace too small")
    lines = [
        "__global__ void ENTRY(" + ",".join(f"Args a{i}" for i in range(len(phases))) + ", unsigned *sync){",
        "int worker=blockIdx.x; [[maybe_unused]] int workers=gridDim.x;",
    ]
    if hint:
        lines.append(hint)
    if link == "none" and not phases[0].quantum and not phases[0].fragment:
        p = phases[0]
        lines.append(f"a0.flags={p.flags}|({p.threads}<<8);a0.k=worker;run_{p.name}(a0);}}")
        return "\n".join(lines)
    for i, p in enumerate(phases):
        lines.append(f"a{i}.flags={p.flags & ~3}|({p.threads}<<8);")
        if p.fragment:
            cols, streams, _ = p.fragment
            lines.append(f"Fragments<{cols},{streams}> f{i};")
    for i, p in enumerate(phases):
        if i == len(phases) - 1 and p.flags & 2:
            lines.append("cudaTriggerProgrammaticLaunchCompletion();")
        for j, target in enumerate(phases):
            if target.fragment and target.issue == i and not target.quantum:
                lines.append(
                    f"if(worker<{target.grid} && tid<{target.threads}){{"
                    + load_code(j, target, "worker", False)
                    + "}"
                )
        if i == 0 and p.flags & 1:
            lines.append("cudaGridDependencySynchronize();")
        if p.quantum:
            q = p.quantum
            if p.waves:
                lines.extend(
                    [
                        f"for(int job=worker;job<min({p.grid},workers*{p.waves});job+=workers){{",
                        body(i, p, "job"),
                        "__syncthreads();}",
                    ]
                )
            lines.extend(
                [
                    f"{{ constexpr int stripes={p.stripes}, jobs={p.grid}, quantum={q};",
                    "int laneq=worker%stripes, count=(workers+stripes-1-laneq)/stripes;",
                    f"int prefix=min(jobs,workers*{p.waves});",
                    "int chunks=((jobs-prefix+quantum-1)/quantum+stripes-1-laneq)/stripes;",
                    f"while(true){{int t=claim(sync+{32 * i}+laneq,chunks,count); if(t>=chunks)break;",
                    "int begin=prefix+(t*stripes+laneq)*quantum;",
                    "for(int job=begin;job<min(begin+quantum,jobs);++job){",
                    body(i, p, "job"),
                    "__syncthreads();}}}",
                ]
            )
        else:
            lines.append(f"if(worker<{p.grid}){{" + body(i, p, "worker", bool(p.fragment)) + "}")
            lines.append(
                f"for(int job=worker+workers;job<{p.grid};job+=workers){{__syncthreads();"
                + body(i, p, "job")
                + "}"
            )
        if i + 1 < len(phases):
            if link == "atomic":
                lines.append(f"rendezvous(sync+{32 * i + 16});")
            elif link == "grid":
                lines.append("cooperative_groups::this_grid().sync();")
            elif link == "last":
                lines.append("if(!last_arrival(sync+16))return;worker=0;workers=1;")
    lines.append("}")
    return "\n".join(lines)


def constants(src, calls, fields):
    """Fold an immutable subset of each launch packet after placement and PDL repair."""
    if not fields:
        return src
    if not isinstance(fields, list) or any(f not in ("n", "s", "flags") for f in fields):
        raise ValueError("Only immutable launch scalars can be bound")
    signature, brace, body = src.partition("{")
    names = re.findall(r"\bArgs\s+(\w+)", signature)
    if not brace or len(names) != len(calls):
        raise ValueError("Expected one argument packet per placed action")
    setup = []
    for name, c in zip(names, calls, strict=True):
        for field in sorted(set(fields)):
            setup.append(f"{name}.{field}={int(getattr(c, field))};")
    return signature + brace + "".join(setup) + body


def index_header():
    # The sparse launches use physical CTA size, rank and barriers. The
    # virtual launch convention encodes width in high flag bits instead.
    return (
        "namespace indexed {\n#define cta int(blockIdx.x)\n#define nt int(blockDim.x)\n"
        "#define idx (cta*nt+tid)\n" + index_actions() + "\n#undef cta\n#undef nt\n#undef idx\n}\n"
    )


_MODULES = {}


def build(programs):
    """Batch code generation so that repeated placements share one translation unit."""
    missing = sorted(set(programs) - _MODULES.keys())
    if not missing:
        return
    cu = [header()]
    if any("indexed::run_" in src for src in missing):
        cu.append(index_header())
    for i, src in enumerate(missing):
        cu.append(src.replace("ENTRY", f"execute{i}"))
        cu.append(f'extern "C" const void* get{i}(){{return (void*)execute{i};}}')
    path = compile_cuda("\n".join(cu))
    module = C.CDLL(str(path))
    module.issue.argtypes = [
        C.c_void_p,
        C.c_int,
        C.c_int,
        C.c_int,
        C.c_int,
        C.POINTER(C.c_void_p),
        C.c_void_p,
        C.POINTER(C.c_int),
    ]
    for i, src in enumerate(missing):
        get = getattr(module, f"get{i}")
        get.restype = C.c_void_p
        _MODULES[src] = (module, get())


def encoded(model, w, band):
    if not hasattr(model, "packets"):
        model.packets = {}
    key = (w.data_ptr(), band)
    if key not in model.packets:
        model.packets[key] = packets.encode(w, band)
    return model.packets[key]


def single_hint(hp, size, conf, link, phases, calls):
    w = hp.get("warp", 0)
    if w >= (conf["warps"] if link == "contract" else phases[0].warps) or len(calls[0].operands) > 11:
        raise ValueError("Missing issuer")
    return prefetch(
        "a0.get(11)",
        size,
        hp.get("packet", 16384),
        hp.get("issuers", 132),
        route=hp.get("route", "cta"),
        late=hp.get("late", True),
        warp=w,
    )


def lower(model, calls, conf, prepare, operand=None):
    link = conf.get("link", "none")
    indexed = link == "indexed"
    if indexed:
        if (
            len(calls) != 1
            or not index_stage(calls[0])
            or conf.keys() - {"link", "bind", "registers", "length"}
        ):
            raise ValueError("A physical index launch needs an unchanged grid")
        c = calls[0]
        phases = (Phase(c.name, c.grid, c.threads, c.flags),)
    else:
        phases = resolve(model, calls, conf)
    slot = conf.get("announce", 0)
    if type(slot) is not int or slot not in range(5):
        raise ValueError("Invalid PDL announcement point")
    if link == "last" and (phases[1].issue == 0 or phases[1].stripes > 1):
        raise ValueError("Last arrival changes worker ownership")
    hint = ""
    if operand is not None:
        hp = conf["hint"]
        size = operand.numel() * operand.element_size()
        size = min(size, hp.get("bytes", size)) // 16 * 16
        if "at" in hp:
            if len(calls[0].operands) > 11:
                raise ValueError("Missing transfer operand")
        else:
            hint = single_hint(hp, size, conf, link, phases, calls)
    shape_blocks = None
    if indexed:
        threads = c.threads
        src = f"__global__ void ENTRY(Args a0,unsigned *sync){{indexed::run_{c.name}(a0);}}"
    elif conf.get("packet"):
        if link != "none" or len(calls) != 1 or phases[0].quantum or phases[0].fragment:
            raise ValueError("Expected one direct register stage")
        c = calls[0]
        desc = packet(model, c, 1)
        if not desc or desc[0][0] != 2048 or c.n % 16:
            raise ValueError("No packet variant")
        parts = desc[0][2]
        stage = conf.get("residual", 0)
        if stage and (stage not in (1, 2, 3) or parts != 2 or c.s != 2 or len(c.operands) < 5):
            raise ValueError("No independent residual ports")
        threads = conf.get("warps", c.threads // 32) * 32
        if not 32 <= threads <= 1024 or threads // 32 % parts or desc[1] % (threads // 32):
            raise ValueError("Expected a full grid")
        group = conf.get("writers", 0)
        order = conf.get("mapping", 0)
        if (
            type(group) is not int
            or type(order) is not int
            or order not in (0, 1, 2)
            or (order and not group)
            or group
            and (
                group < 2
                or group % 2
                or (threads // 32) % group
                or parts != 2
                or c.s != 2
                or len(c.operands) < 5
            )
        ):
            raise ValueError("Output handoff needs aligned two-warp rows")
        read = traffic.operand(conf, "weight_read")
        tail = f",{group},{order},{read}" if read else (f",{group},{order}" if group else "")
        if slot:
            tail = f",{group},{order},{read},{slot}"
        trigger = "" if slot else "start(a0);"
        band = conf.get("band", 108)
        base = packets.constant(band)
        early = int(bool(conf.get("early")))
        src = (
            "__global__ void ENTRY(Args a0,unsigned *sync){"
            + hint
            + trigger
            + f"packet_dot<{parts},{base}u,{early},{stage}{tail}>(a0);}}"
        )
    elif link in ("local", "history", "interleave", "retain", "reuse", "stripe_front", "stripe_back"):
        if any(p.quantum or p.fragment for p in phases):
            raise ValueError("Conflicting warp assignment")
        emit_layout = span.emit if link in ("local", "history", "interleave") else stripe.emit
        src, threads, shape_blocks = emit_layout(model, calls, conf, hint)
    elif link in ("replica", "contract", "ranges"):
        if (hint and link != "contract") or any(p.quantum or p.fragment for p in phases):
            raise ValueError("Conflicting job ownership")
        if link == "ranges":
            src, threads, shape_blocks = replica.ranges(model, calls, conf)
        else:
            src, threads, shape_blocks = replica.emit(model, calls, conf, hint)
    elif link in ("tree", "vector", "pair_rows", "joint"):
        from .axes import emit_axes

        if hint or any(p.quantum or p.fragment for p in phases):
            raise ValueError("Conflicting collective assignments")
        src, threads, shape_blocks = emit_axes(model, calls, conf)
    elif link == "carry":
        group, width = conf["warps"], conf["terms"]
        convert = int(bool(conf.get("convert")))
        broadcast = int(bool(conf.get("broadcast")))
        signal = int(bool(conf.get("atomic")))
        if (
            len(calls) != 1
            or phases[0].name not in ("window32", "window64", "window128")
            or not 2 <= group <= 16
            or width not in (32, 64, 128)
            or phases[0].quantum
            or phases[0].fragment
            or bool(calls[0].flags & 2) != bool(conf.get("signal"))
        ):
            raise ValueError("Expected an ordered, packed dot product")
        threads = group * 32
        src = (
            "__global__ void ENTRY(Args a0,unsigned *sync){"
            + hint
            + ("start(a0);" if conf.get("signal") else "")
            + f"ordered_fold<{group},{width},{convert},{broadcast},{signal}>(a0);}}"
        )
    elif link == "stage":
        if len(calls) != 1 or phases[0].fragment or phases[0].quantum:
            raise ValueError("Expected a single direct stage")
        desc = packet(model, calls[0], 1)
        if not desc or not desc[0][2]:
            raise ValueError("Unsupported staged layout")
        (cols, _, parts), teams = desc
        compute, load, offset, slots, rounds = [
            conf[k] for k in ("compute", "load", "offset", "slots", "rounds")
        ]
        threads = 32 * max(compute, offset + load)
        if not (
            compute > 0
            and load > 0
            and offset >= 0
            and slots in (1, 2)
            and slots <= rounds <= 8
            and threads <= 1024
            and compute % parts == 0
            and teams % (compute * rounds) == 0
            and 2 * cols * compute * slots <= 47104
        ):
            raise ValueError("Infeasible shared pipeline")
        src = (
            "__global__ void ENTRY(Args a0,unsigned *sync){"
            + hint
            + f"run_staged<{cols},{parts},{compute},{load},{offset},{slots},{rounds}>(a0);}}"
        )
    elif link == "bundle":
        from .ready import bundle

        src = bundle(phases, conf["spans"], hint)
        threads = phases[0].threads
    elif link == "register":
        if (
            len(calls) != 2
            or calls[0].name != "combine"
            or not calls[0].s
            or calls[1].name not in ("rms", "rms_stage")
        ):
            raise ValueError("Incompatible register sets")
        threads = 256
        src = (
            "__global__ void ENTRY(Args a0,Args a1,unsigned *sync){"
            + hint
            + "a1.flags=(256<<8)|(a1.flags&2);local_reduce(a0,a1);}"
        )
    elif link == "tile":
        from .tiles import emit_tiles

        src, threads = emit_tiles(calls, phases, conf, hint)
    else:
        threads = max(p.threads for p in phases)
        src = emit(phases, link, hint)
    if operand is not None and "at" in hp:
        from .movement import insert

        src = insert(src, hp, size, threads, link)
    src = constants(src, calls, conf.get("bind"))
    if "registers" in conf:
        from .registers import annotate

        src = annotate(src, threads, calls[0].first, conf["registers"])
    if prepare is not None:
        prepare.add(src)
        return calls[0]
    build([src])
    mod, fn = _MODULES[src]
    name = "flow_" + hashlib.sha256(src.encode()).hexdigest()[:12]
    key = f"{name}/{threads}"
    if key not in model.lib.resources:
        info = (C.c_int * 4)()
        rc = mod.issue(fn, 1, threads, 0, 0, None, None, info)
        if rc:
            raise RuntimeError(f"CUDA resource lookup {rc}")
        model.lib.resources[key] = dict(zip(("registers", "shared", "local", "active"), info, strict=True))
    resident = model.lib.resources[key]["active"]
    if not resident:
        raise InfeasiblePlacement(key)
    coop = link in ("grid", "atomic")
    if not hasattr(model, "sms"):
        model.sms = torch.cuda.get_device_properties(0).multi_processor_count
    limit = resident * model.sms
    blocks = conf.get("blocks", max(p.grid for p in phases))
    if shape_blocks is not None:
        blocks = shape_blocks
    if link == "tile" and not phases[0].quantum:
        blocks = phases[0].grid
    if link == "register":
        blocks = 4
    if link == "stage":
        blocks = teams // (compute * rounds)
    if coop:
        blocks = min(blocks, limit)
    if link == "none" and not phases[0].quantum and not phases[0].fragment and blocks != phases[0].grid:
        raise ValueError("Direct issue needs one block per job")
    if not 0 < blocks or any(p.stripes > blocks for p in phases):
        raise InfeasiblePlacement("Worker count incompatible with queue striping")
    if conf.get("packet"):
        blocks = desc[1] // (threads // 32)
    # A private workspace per region. Graph replay retains only pointers.
    if not hasattr(model, "flow_workspace"):
        model.flow_workspace = torch.zeros(
            len(model.actions["instructions"]), 512, device="cuda", dtype=torch.int
        )
    counter = C.c_void_p(model.flow_workspace[calls[0].first].data_ptr())
    args = [
        Args((C.c_void_p * 12)(*(t.data_ptr() for t in c.operands)), c.n, 0, c.s, c.flags) for c in calls
    ]
    if conf.get("packet") or (link == "ranges" and replica.ports(model, calls[0])[0] == "packet"):
        for call, arg in zip(calls, args, strict=True):
            payload = encoded(model, call.operands[0], conf.get("band", 108))
            arg.p[9], arg.p[10] = [v.data_ptr() for v in payload]
    if operand is not None:
        args[0].p[11] = operand.data_ptr()
    params = (C.c_void_p * (1 + len(calls)))(*(C.addressof(a) for a in [*args, counter]))
    flags = (calls[0].flags & 1) | (calls[-1].flags & 2)

    def invoke(stream, keep=(args, counter)):
        rc = mod.issue(fn, blocks, threads, int(coop), flags & 1, params, stream, None)
        if rc:
            raise RuntimeError(f"CUDA launch {rc} in {name}")

    ranges = [(c.first, c.end) for c in calls] + [t for c in calls for t in c.extra]
    return Call(name, invoke, blocks, threads, *ranges[0], flags, tuple(ranges[1:]), sparse=indexed)


def early_inputs(c, conf=None):
    # Operand indices actually dereferenced before cudaGridDependencySynchronize.
    if conf and conf.get("packet"):
        mask = conf.get("residual", 0)
        return (0,) + tuple(i for i in (3, 4) if mask & (1 << (i - 3)) and i < len(c.operands))
    if c.name == "gate_stage":
        return (1, 2)
    if c.name == "delta":
        return (0,)
    if c.name.startswith(("early_dn", "dn")):
        return (0, 1, 4)
    if c.name.startswith("window"):
        return (3, 7)
    if c.name == "rms_stage" or (conf and conf.get("link") in ("vector", "joint")):
        return (1,)
    return (0,)


def protect(model, calls, flow):
    """A PDL trigger conveys issue readiness only. Track all outstanding writers.

    An early read can race a writer TWO or more launches back, for example
    when contracting the projection into the producer of a recurrent update.
    """
    pending = set()
    i = 0
    while i < len(calls):
        c = calls[i]
        conf = flow.get(str(c.first), {})
        n = conf.get("length", 1)
        if type(n) != int or not 0 < n <= len(calls) - i:
            raise ValueError("Invalid extent")
        if c.flags & 1 and any(c.operands[j].data_ptr() in pending for j in early_inputs(c, conf)):
            flags = c.flags & ~1
            calls[i] = c = replace(
                c,
                flags=flags,
                invoke=model.lib.bind(c.name, c.grid, c.threads, *c.operands, n=c.n, s=c.s, flags=flags),
            )
        if not c.flags & 1:
            pending.clear()
        for part in calls[i : i + n]:
            if part.name == "scores_pack":
                pending.add(part.operands[7].data_ptr())
            for pc in part.instructions():
                for out in model.actions["instructions"][pc]["outputs"]:
                    key = out.split("@")[0]
                    if key in model.buf:
                        pending.add(model.buf[key].data_ptr())
        i += n


def compose(model, options, flow, prepare=None):
    calls = compile_graph(model, options)
    span.signal(calls, flow)
    protect(model, calls, flow)
    span.connect(model, calls, flow)
    output = []
    used = set()
    i = 0
    while i < len(calls):
        pc = str(calls[i].first)
        if pc in flow:
            conf = flow[pc]
            n = conf.get("length", 1)
            if n <= 0 or i + n > len(calls):
                raise ValueError("Invalid macro extent")
            operand = None
            if "hint" in conf:
                target = conf["hint"]["pc"]
                op = model.actions["instructions"][target]
                if len(op["inputs"]) != 1 or op["inputs"][0] not in model.weights:
                    raise ValueError("A hint needs an immutable operand")
                operand = model.weights[op["inputs"][0]]
                consumer = flow.get(str(target), {})
                if conf["hint"].get("physical") and consumer.get("packet"):
                    # The consumer sees the encoded buffer. Bound the issue by
                    # its physical size even before the allocation exists.
                    if prepare is not None:
                        operand = torch.empty((operand.numel() // 32, 12), device="meta", dtype=torch.int)
                    else:
                        operand = encoded(model, operand, consumer.get("band", 108))[0]
            if conf.get("link") == "ready":
                from .ready import weave

                output.append(weave(model, calls[i : i + n], conf, prepare))
            elif conf.get("link") == "stripe":
                output.extend(stripe.partition(model, calls[i : i + n], conf, prepare))
            elif conf.get("link") == "ranks":
                output.extend(stripe.rank_partition(model, calls[i : i + n], conf, prepare))
            elif conf.get("link") == "frontier":
                output.extend(replica.merge(model, calls[i : i + n], conf, prepare))
            elif conf.get("link") in ("bundle", "stripe_front", "stripe_back", "ranges", "pair_rows"):
                raise ValueError("Internal launch")
            else:
                output.append(lower(model, calls[i : i + n], conf, prepare, operand))
            used.add(pc)
            i += n
        else:
            output.append(calls[i])
            i += 1
    if used != set(flow):
        raise ValueError("Overlapping or unknown regions")
    if prepare is None:
        schedule_edges(model.actions, output)
    return output
