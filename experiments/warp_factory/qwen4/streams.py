"""Emit an SSA lane program for a tile. The CUDA binding supplies only expressions.

A plan specifies order, launch cuts, CTA ranks, warps, and replication. It
cannot name a device function, operand address or CUDA expression.
"""

import ctypes as C
import hashlib
import re
from dataclasses import dataclass, replace
from math import ceil
from pathlib import Path

import torch
from inst_mapping import Instruction, compile_mapping
from inst_resources import Variant
from inst_schedule import Contract

from . import flow, repair
from .cuda import Args, InfeasiblePlacement
from .runtime import Call

SIZES = {
    "L": 8,
    "unsigned": 4,
    "int": 4,
    "float": 4,
    "uint2": 8,
    "uint4": 16,
    "float4": 16,
    "float2": 8,
    "packed_packet::Quartet": 48,
    "WarpDot": 16,
    "": 0,
}


@dataclass(frozen=True)
class Expr:
    dtype: str
    body: str
    pc: int
    address: str = ""
    extent: int = 0


class Tile:
    def __init__(self, tiles, ports, hw):
        self.tiles = tiles
        self.ports = tuple(ports)
        self.hw = hw
        self.graph = []
        self.costs = []
        self.expressions = []
        self.reads = {}
        self.writes = {}

    def add(
        self,
        pc,
        dtype,
        body,
        args=(),
        *,
        after=(),
        width=1,
        acquire=False,
        traffic=0,
        cache=0,
        latency=1,
        tmp=0,
        async_bytes=0,
        address="",
        **units,
    ):
        """Each expression returns one typed fragment per participating lane."""
        if address and (width != 1 or SIZES[dtype] != 16):
            raise ValueError("Invalid async vector")
        graph = Instruction(tuple(args), SIZES[dtype], width, acquire, tuple(after))
        if any(not 0 <= k < len(self.graph) for k in graph.parents):
            raise ValueError("Use before definition")
        if {int(k) for k in re.findall(r"@(\d+)", body)} != set(range(len(args))):
            raise ValueError("Missing or extra argument")
        reads = tuple(self.expressions[u].dtype for u in args)
        timing = Variant(
            reads, dtype, self.hw.service(units), latency, tmp, width, traffic=traffic
        )
        self.graph.append(graph)
        self.costs.append(
            Contract(timing, cache, ceil((traffic + cache) / 32), async_bytes)
        )
        self.expressions.append(Expr(dtype, body, pc, address, self.tiles))
        return len(self.graph) - 1


def splice(left, right):
    """Forward equal per-lane views. Keep a full-grid edge for unresolved aliases.

    Port identity and lane view must both match. Every other independent
    root can issue before the previous stores become externally visible.
    """
    ports = list(left.ports)

    def port(j):
        for k, x in enumerate(ports):
            if x is right.ports[j]:
                return k
        ports.append(right.ports[j])
        return len(ports) - 1

    numbers = [port(j) for j in range(len(right.ports))]
    if len(ports) > 12:
        raise ValueError("Operand packet overflow")

    def rewrite(body):
        return re.sub(
            r"(a.get(?:<[^>]+>)?\()(\d+)(\))",
            lambda x: x[1] + str(numbers[int(x[2])]) + x[3],
            body,
        )

    t = Tile(max(left.tiles, right.tiles), ports, left.hw)
    t.graph = list(left.graph)
    t.expressions = list(left.expressions)
    t.costs = list(left.costs)
    writes = [i for i, op in enumerate(left.graph) if not op.size]
    refs = {}
    for i, (op, e, c) in enumerate(
        zip(right.graph, right.expressions, right.costs, strict=True)
    ):

        def renumber(args, refs=refs):
            return tuple(refs[j] for j in args)

        if i in right.reads:
            j, view = right.reads[i]
            v = left.writes.get((numbers[j], view))
            if (
                v is not None
                and left.tiles == right.tiles
                and left.expressions[v].dtype == e.dtype
            ):
                refs[i] = v
                continue
        # A view marked independent of the left outputs can be acquired
        # from the incoming edge. Everything else observes the full publication.
        aliased = op.acquire and (
            i not in right.reads or numbers[right.reads[i][0]] < len(left.ports)
        )
        wait = tuple(writes) if aliased else ()
        refs[i] = len(t.graph)
        t.graph.append(
            replace(
                op,
                inputs=renumber(op.inputs),
                after=renumber(op.after),
                grid_after=renumber(op.grid_after) + wait,
            )
        )
        t.expressions.append(
            replace(e, body=rewrite(e.body), address=rewrite(e.address))
        )
        t.costs.append(c)
    return t


def dispatch(mode, q, jobs, workers, ranks):
    """A physical SM snapshot may bias ownership. It may never drop a required job."""
    if type(q) is not int or type(workers) is not int:
        raise ValueError("Invalid worker count")
    if mode not in ("direct", "static", "rank", "claim", "resident", "queue", "hybrid"):
        raise ValueError("Unknown physical assignment")
    if (q and mode not in ("queue", "hybrid")) or not 0 <= q <= workers:
        raise ValueError("Invalid queue count")
    if ranks > 1 and mode != "direct":
        raise ValueError("Distributed tile jobs require a common job index")
    prefix = f"[[maybe_unused]] int owner=blockIdx.x/{ranks}, count=gridDim.x/{ranks};"
    if mode in ("rank", "resident", "claim"):
        prefix += """
        __shared__ unsigned slot;
        if (!tid) {
            unsigned here;
            asm volatile("mov.u32 %0, %%smid;" : "=r"(here));
            control[owner]=here;
            slot=here;
        }
        __syncthreads();"""
        if mode == "claim":
            # Epoch is per launch and the cells are stream private. A
            # matching epoch proves that a peer already claimed this slot.
            prefix += """
            if(!tid){
                unsigned round=1+unsigned(atomicAdd(reinterpret_cast<unsigned long long*>(control+2*count),1ULL)/count);
                int pos=(slot*2)%count;
                for(int attempt=0;attempt<count;attempt++){
                    if(atomicExch(control+2*count+2+pos,round)!=round){slot=pos;break;}
                    if(++pos==count)pos=0;
                }
            }"""
        else:
            prefix += """
            cooperative_groups::this_grid().sync();
            if(!warp){
                int order=0;
                unsigned me=slot;
                for(int j=lane;j<count;j+=32){
                    unsigned peer=control[j];
                    order+=(peer<me)||(peer==me && j<owner);
                }
                int pos=__reduce_add_sync(~0u,order);
                if(!lane)slot=pos;
            }"""
        prefix += """
        __syncthreads();
        if(!tid)control[count+owner]=slot;
        owner=slot;"""
    if mode in ("queue", "hybrid"):
        if not q:
            raise ValueError("No cursor")
        prefix += f"""
        constexpr int stripes={q};
        int base={"count" if mode == "hybrid" else "0"};
        int stripe=owner%stripes;
        int jobs=max(0,({jobs}-base+stripes-1-stripe)/stripes);
        int active=(count+stripes-1-stripe)/stripes;
        for(int iter=0;;iter++){{
            int job=owner;
            if(!base||iter){{
                int x=claim(control+stripe,jobs,active);
                if(x>=jobs)break;
                job=base+x*stripes+stripe;
            }}"""
    elif mode != "direct" or ranks > 1:
        prefix += f"for(int wave=0;wave<{jobs};wave+=count){{int job=wave+owner;"
    else:
        prefix += "{int job=owner;"
    return prefix


@dataclass(frozen=True)
class Kernel:
    source: str
    symbol: str
    grid: int
    threads: int
    cooperative: bool
    flags: int
    reserve: int
    ranks: int
    stride: int
    mode: str


def emit(tile, schedule, acquire=False, trigger=False):
    """Place fragments in registers, shared, distributed shared or global storage."""
    if schedule.get("barrier", "block") not in ("block", "named"):
        raise ValueError("Invalid barrier")
    if (
        schedule.get("mode", "direct") != "direct"
        and type(schedule.get("workers")) is not int
    ):
        raise ValueError("Expected an integer worker count")
    m = compile_mapping(tile.graph, schedule, acquire=acquire, trigger=trigger)
    copies = schedule.get("copies", 1)
    if type(copies) != int or not 1 <= copies <= 32:
        raise ValueError("Invalid replication")
    for p in m["macros"]:
        yield emit_grid(tile, schedule, m, copies, p)


def emit_grid(tile, schedule, m, copies, p):
    ranks = p.get("ranks", 1)
    cluster = ranks > 1 and p["fabric"] == "cluster"
    grid = ranks > 1 and not cluster
    lanes = p["threads"]
    threads = copies * lanes
    jobs = ceil(max(tile.expressions[i].extent for i, _ in p["ops"]) / copies)
    if threads > 1024:
        raise InfeasiblePlacement("CTA too wide")
    mode = schedule.get("mode", "direct")
    cooperative = grid or mode in ("rank", "resident")
    workers = jobs if mode == "direct" else min(jobs, schedule["workers"])
    q = schedule.get("queues", 0)
    if workers < 1:
        raise ValueError("No workers")
    # Copies of a multi-warp collective must agree on its alignment.
    if any(lanes % (32 * tile.graph[i].width) for i, _ in p["ops"]) and copies > 1:
        raise ValueError("Unaligned replicated collective")
    layout = p.get("ctas", {})
    here = dict(p["ops"])
    shared = p["shared_bytes"] * copies
    stages = schedule.get("stages", 0)
    if type(stages) is not int or not 0 <= stages <= 8:
        raise ValueError("Invalid stage count")
    producers = sorted({w for i, w in p["ops"] if tile.expressions[i].address})
    stage_bytes = stages * 512 * copies * len(producers)
    if shared + stage_bytes > 48 * 1024:
        raise InfeasiblePlacement("Static shared storage overflow")
    cap = schedule.get("cap", 0)
    if type(cap) != int or cap and not 24 <= cap <= 255:
        raise ValueError("Invalid register ceiling")
    dims = f"__cluster_dims__({ranks},1,1)" if cluster else ""
    bound = f"__maxnreg__({cap})" if cap else f"__launch_bounds__({threads})"
    lines = [
        f"__global__ void {dims} {bound} ENTRY(Args a, unsigned* control, char* spill){{"
    ]
    if mode == "resident":
        lines.append(
            "extern __shared__ int reserve_bytes[]; if(!tid) reserve_bytes[0]=0;"
        )
    if stage_bytes:
        lines.append(f"__shared__ uint4 landing[{stage_bytes // 16}];")
    if shared:
        lines.append(f"__shared__ __align__(16) char sm[{shared}];")
    if p["trigger"]:
        lines.append("cudaTriggerProgrammaticLaunchCompletion();")
    if cluster:
        lines.append("auto team=cooperative_groups::this_cluster();")
    if grid:
        lines.append("auto team=cooperative_groups::this_grid();")
    # Spilled storage is shared between stream-ordered calls. Acquire
    # before writing the next tile arena or entering a worker loop.
    immediate = mode != "direct" or ranks > 1 or m["stride"] > 0
    if p["acquire"] and immediate:
        lines.append("cudaGridDependencySynchronize();")
    lines.append(dispatch(mode, q, jobs, workers, ranks))
    lines.append(f"""
    int block_rank=blockIdx.x%{ranks};
    int replica=tid/{lanes}, member=(tid%{lanes})/32;
    int row=job*{copies}+replica;
    [[maybe_unused]] bool live=row<{tile.tiles};
    """)
    if shared:
        lines.append(f"char* local=sm+replica*{p['shared_bytes']};")
    if m["stride"]:
        lines.append(f"char* output=spill+size_t(row)*{m['stride']};")

    def ptr(i, base):
        off = (m["spill"] if base == "output" else p["shared"])[i]
        # Word-major layout keeps vector fragments naturally aligned
        # even when adjacent edges have different register widths.
        return f"({base}+{off})"

    def variable(j, i, w):
        if j in here and here[j] == w and layout.get(i) == layout.get(j):
            return f"v{j}"
        if j not in here or (grid and layout[j] != layout[i]):
            base = ptr(j, "output")
        else:
            base = ptr(j, "local")
            if cluster and layout[j] != layout[i]:
                base = f"team.map_shared_rank({base},{layout[j]})"
        return f"reinterpret_cast<{tile.expressions[j].dtype}*>({base})[rank]"

    for i in here:
        t = tile.expressions[i].dtype
        if t:
            lines.append(f"{t} v{i};")
    # Each issuing warp owns independent SMEM slots. Drain before
    # publishing to peers, consuming a pending value or reusing slots.
    pending = {}
    # Guards decide which rows execute. They do not allocate separate
    # landing buffers. Two different extents on one warp can both be live.
    occupied = {}

    def drain():
        for guard, loads in pending.items():
            lines.append(
                f'if({guard}){{asm volatile("cp.async.wait_group 0;":::"memory");'
            )
            for v, source, stores in loads:
                lines.append(
                    f"{{[[maybe_unused]] int rank=lane;v{v}=*reinterpret_cast<{tile.expressions[v].dtype}*>(landing+({source}));"
                )
                lines.extend(stores)
                lines.append("}")
            lines.append("}")
        pending.clear()
        occupied.clear()

    for pos, (i, w) in enumerate(p["ops"]):
        if (
            pos in p.get("remote_sync", [])
            or pos in p["sync"]
            or any(
                v in tile.graph[i].parents
                for loads in pending.values()
                for v, _, _ in loads
            )
        ):
            drain()
        if pos in p.get("remote_sync", []):
            lines.append("team.sync();")
        elif pos in p["sync"]:
            if (
                schedule.get("barrier", "block") == "named"
                and copies <= 15
                and ranks == 1
            ):
                lines.append(
                    f'asm volatile("bar.sync %0,{lanes};"::"r"(replica+1):"memory");'
                )
            else:
                lines.append("__syncthreads();")
        if p["acquire"] and not immediate and pos == p["wait"]:
            lines.append("cudaGridDependencySynchronize();")
        op = tile.graph[i]
        e = tile.expressions[i]
        guard = f"live && row<{e.extent} && block_rank=={layout.get(i, 0)} && member>={w} && member<{w + op.width}"
        stores = []
        for base, space in (("local", p["shared"]), ("output", m["spill"])):
            if i in space:
                stores.append(
                    f"reinterpret_cast<{e.dtype}*>({ptr(i, base)})[rank]=v{i};"
                )
        expression = e.address if e.address and stages else e.body
        code = re.sub(
            r"@(\d+)",
            lambda a, op=op, i=i, w=w: variable(op.inputs[int(a[1])], i, w),
            expression,
        )
        issuer = (layout.get(i, 0), w)
        if stages and e.address and occupied.get(issuer, 0) == stages:
            drain()
        lines.append(f"if({guard}){{[[maybe_unused]] int rank=tid%{lanes}-{32 * w};")
        if stages and e.address:
            active = pending.setdefault(guard, [])
            index = occupied.get(issuer, 0)
            occupied[issuer] = index + 1
            slot = f"(replica*{len(producers)}+{producers.index(w)})*{32 * stages}+{32 * index}+lane"
            lines.append(
                f"unsigned addr=unsigned(__cvta_generic_to_shared(landing+({slot})));"
            )
            lines.append(
                f'asm volatile("cp.async.cg.shared.global [%0], [%1], 16; cp.async.commit_group;"::"r"(addr),"l"({code}):"memory");'
            )
            active.append((i, slot, stores))
        else:
            lines.append(code.replace("RESULT", f"v{i}"))
            lines.extend(stores)
        lines.append("}")
    drain()
    if p["acquire"] and not immediate and p["wait"] == len(here):
        lines.append("cudaGridDependencySynchronize();")
    if ranks > 1:
        lines.append("team.sync();")
    elif mode != "direct":
        lines.append("__syncthreads();")
    lines.append("}}")
    src = (repair.header() if any("repair::" in s for s in lines) else "") + "\n".join(
        lines
    )
    symbol = "place_" + hashlib.sha256(src.encode()).hexdigest()[:18]
    host = Path(__file__).with_name("streams.cuh").read_text().replace("HOST", symbol)
    return Kernel(
        src + "\n" + host,
        symbol,
        workers * ranks,
        threads,
        cooperative,
        int(p["acquire"]) + 2 * int(p["trigger"]),
        120 * 1024 if mode == "resident" else 0,
        ranks,
        m["stride"],
        mode,
    )


def bind(model, tile, plan, pc, end, *, extra=()):
    """Bind stream-private worker state and preserve ownership through private stages."""
    args = Args(
        (C.c_void_p * 12)(*(v.data_ptr() for v in tile.ports)), tile.tiles, 0, 0, 0
    )
    out = []
    for j, k in enumerate(plan):
        mod, _ = flow._MODULES[k.source]
        fn = getattr(mod, k.symbol)
        fn.argtypes = [C.c_int] * 5 + [
            C.POINTER(C.c_void_p),
            C.c_void_p,
            C.POINTER(C.c_int),
        ]
        info = (C.c_int * 4)()
        attr = (k.threads, int(k.cooperative), k.flags & 1, k.reserve)
        rc = fn(1, *attr, None, None, info)
        if rc or not info[3]:
            raise InfeasiblePlacement(f"Cannot place {k.symbol} ({rc})")
        grid = k.grid
        if k.cooperative:
            grid = min(grid, (model.sms * info[3] // k.ranks) * k.ranks)
            if not grid:
                raise InfeasiblePlacement("Insufficient resident workers")
        name = k.symbol
        model.lib.resources[f"{name}/{k.threads}"] = dict(
            zip(("registers", "shared", "local", "active"), info, strict=True)
        )
        if k.stride:
            size = k.stride * tile.tiles
            if size > 80 * 1024**2:
                raise InfeasiblePlacement("Spill too large for full context")
            if getattr(model, "arena", None) is None:
                model.arena = torch.empty(
                    80 * 1024**2, device="cuda", dtype=torch.uint8
                )
            arena = model.arena
        else:
            arena = None
        if k.mode in ("rank", "resident", "claim", "queue", "hybrid"):
            key = pc, j, grid, k.mode
            if not hasattr(model, "ownership"):
                model.ownership = {}
            if key not in model.ownership:
                model.ownership[key] = torch.zeros(
                    3 * grid + 4, dtype=torch.int, device="cuda"
                )
            ctl = model.ownership[key]
        else:
            ctl = None
        ptr = C.c_void_p(ctl.data_ptr() if ctl is not None else 0)
        scratch = C.c_void_p(arena.data_ptr() if arena is not None else 0)
        params = (C.c_void_p * 3)(
            C.addressof(args), C.addressof(ptr), C.addressof(scratch)
        )

        def invoke(
            stream,
            fn=fn,
            grid=grid,
            attr=attr,
            params=params,
            keep=(ptr, scratch, args, ctl, arena, tile.ports),
        ):
            rc = fn(grid, *attr, params, stream, None)
            if rc:
                raise RuntimeError(f"Stream CUDA error {rc}")

        # Attribute the output to the last grid. Earlier grids only
        # materialize private fragments and carry no new external values.
        final = j == len(plan) - 1
        out.append(
            Call(
                name,
                invoke,
                grid,
                k.threads,
                pc,
                end if final else pc,
                k.flags,
                extra if final else (),
            )
        )
    return out
