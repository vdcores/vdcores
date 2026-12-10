"""Lower a connected BF16 lane-instruction DAG with different tile transports."""

from __future__ import annotations

import ctypes
import math
from pathlib import Path

from inst_graph import LANE
from inst_misc import build


def regions(graph, limit=24):
    """Grow connected subgraphs from effects and SSA edges, independently of donor."""
    valid = {
        i
        for i, op in enumerate(graph.ops)
        if op["op"] in LANE
        and all(
            graph.program["values"][n]["dtype"] == "bf16" and graph.program["values"][n]["shape"]
            for n in op["inputs"] + op["outputs"]
        )
    }
    adjacent = {i: set() for i in valid}
    for edge in graph.edges:
        a, b = edge["producer"], edge["consumer"]
        if a in valid and b in valid:
            adjacent[a].add(b)
            adjacent[b].add(a)
    seen = set()
    for root in sorted(valid):
        stack = [frozenset([root])]
        while stack:
            ids = stack.pop()
            if ids in seen:
                continue
            seen.add(ids)
            inputs, outputs = graph.boundary(sorted(ids))
            shapes = {tuple(graph.program["values"][n]["shape"]) for n in inputs + outputs}
            if len(shapes) != 1 or (
                not outputs and not any(e["producer"] in ids for e in graph.explicit)
            ):
                continue
            shape = next(iter(shapes))
            if len(shape) != 2 or shape[1] % 8:
                continue
            # Every external operand must exist before the launch. An external
            # node on a path between two members forbids fusing that subgraph.
            outside = {graph.defs[n] for n in inputs if n in graph.defs}
            pending = list(outside)
            cyclic = False
            while pending:
                node = pending.pop()
                for n in graph.ops[node]["inputs"]:
                    u = graph.defs.get(n)
                    if u in ids:
                        cyclic = True
                        break
                    if u is not None and u not in outside:
                        outside.add(u)
                        pending.append(u)
                if cyclic:
                    break
            if not cyclic:
                yield tuple(sorted(ids)), inputs, outputs, shape[1]
            if len(ids) < limit:
                for j in set.union(*(adjacent[u] for u in ids)) - ids:
                    if j > root:
                        stack.append(ids | {j})


def emit(m, batch, symbol):
    ops = m["insts"]
    names = m["inputs"] + m["outputs"]
    n = batch * m["attrs"]["width"]
    method = m["attrs"]["transport"]
    cps = m["attrs"].get("cut", 0)
    threads = 64 if method == "vdcores" else 128
    lanes = 32 if method == "vdcores" else threads
    tiles = math.ceil(n / (lanes * 8))
    inputs = dict(zip(m["inputs"], range(len(m["inputs"]))))
    outputs = {k: i + len(inputs) for i, k in enumerate(m["outputs"])}
    regs = {
        name: f"r{i}"
        for i, name in enumerate(dict.fromkeys(names + [k for op in ops for k in op["outputs"]]))
    }

    def segment(seq, in_from_slot=None, out_to_slot=None):
        slots = in_from_slot or {}
        sub = []
        loaded = set()
        for i in seq:
            pos = ops.index(i)
            for source in m["attrs"].get("await_sources", {}).get(str(pos), ()):
                thread = "lane" if method == "vdcores" and source < cps else "threadIdx.x"
                sub.append(f"wf_inst::await_completion<{source}>({thread});")
            for name in i["inputs"]:
                if name not in loaded:
                    if name in slots:
                        expr = f"slot[{slots[name]}][lane]"
                    elif name in inputs:
                        expr = f"reinterpret_cast<const uint4*>(p{inputs[name]})[base/8]"
                    else:
                        raise ValueError(f"Unavailable fragment {name}")
                    sub.append(f"V {regs[name]}; {regs[name]}.raw={expr};")
                    loaded.add(name)
            out = i["outputs"][0]
            sub.append(f"V {regs[out]};")
            args = ",".join(regs[k] + ".word[j]" for k in i["inputs"])
            sub.extend(
                [
                    "#pragma unroll",
                    f"for(int j=0;j<8;++j) {regs[out]}.word[j]=wf_inst::{i['op']}({args});",
                ]
            )
            loaded.add(out)
            if pos in m["attrs"].get("publish_tokens", ()):
                sub.append(f"wf_inst::publish_completion<{pos}>({regs[out]}.word);")
            if out in outputs:
                sub.append(f"reinterpret_cast<uint4*>(p{outputs[out]})[base/8]={regs[out]}.raw;")
            if out_to_slot and out in out_to_slot:
                sub.append(f"slot[{out_to_slot[out]}][lane]={regs[out]}.raw;")
        return "\n".join(sub)

    init = ""
    loop = ""
    endloop = ""
    if method == "vdcores":
        if not 0 < cps < len(ops):
            raise ValueError("A VDCores handoff needs two instruction groups")
        left, right = ops[:cps], ops[cps:]
        required = {n for i in right for n in i["inputs"]}
        crossing = [n for i in left for n in i["outputs"] if n in required]
        slots = {n: j for j, n in enumerate(crossing)}
        init = f"""__shared__ uint4 slot[{max(1, len(slots))}][32];
        __shared__ cuda::barrier<cuda::thread_scope_block> ready;
        __shared__ int notification;
        if(threadIdx.x==0) init(&ready,33);
        __syncthreads();
        SizeBoundedBarrierQueue<int,32> m2c{{&ready,&notification,0}};
        int lane=threadIdx.x%32;"""
        run = f"""if(threadIdx.x<32) {{
            if(base<{n}) {{
                {segment(left, out_to_slot=slots)}
            }}
            __syncwarp();
            if(lane==0) m2c.push(1);
        }} else {{
            const int mask=m2c.pop();
            if(mask==1 && base<{n}) {{
                {segment(right, in_from_slot=slots)}
            }}
        }}"""
    elif method == "live_queue":
        init = "__shared__ unsigned job; int lane=threadIdx.x;"
        loop = f"""while(true) {{
            if(!lane) job=atomicAdd(ticket,1);
            __syncthreads();
            if(job>={tiles}) return;"""
        endloop = "__syncthreads(); }"
        run = f"if(base<{n}) {{\n{segment(ops)}\n}}"
    else:
        raise ValueError(f"Unknown runtime lane placement {method}")
    job = "job" if method == "live_queue" else "blockIdx.x"
    blocks = min(132, tiles) if method == "live_queue" else tiles
    clear = (
        "if(auto e=cudaMemsetAsync(ticket,0,4,stream);e!=cudaSuccess)return e;"
        if method == "live_queue"
        else ""
    )
    params = ",".join(f"BF* p{i}" for i in range(len(names)))
    arguments = ",".join(f"(BF*)ptr[{i}]" for i in range(len(names)))
    return f"""
__global__ void run_{symbol}({params},unsigned* ticket) {{
    {init}
    {loop}
    int base=({job}*{lanes}+lane)*8;
    {run}
    {endloop}
}}
extern "C" int launch_{symbol}(void** ptr,unsigned* ticket,cudaStream_t stream) {{
    {clear}
    run_{symbol}<<<{blocks},{threads},0,stream>>>({arguments},ticket);
    return cudaGetLastError();
}}"""


class Library:
    def __init__(self, macros, batch):
        import torch

        here = Path(__file__).resolve().parent
        root = here.parents[1]
        source = '#include "pointwise.cuh"\n#include "dae/virtualcore.cuh"\n#include "dae/queue.cuh"\nusing BF=wf_inst::BF;\nunion V{uint4 raw; BF word[8]; __device__ V() {}};\n'
        variants = {}
        ids = {}
        for m in macros:
            body = emit(m, batch, "INDEX")
            ids[m["id"]] = variants.setdefault(body, len(variants))
        source += "\n".join(code.replace("INDEX", str(i)) for code, i in variants.items())
        headers = [
            here / "inst_donors/pointwise.cuh",
            *[
                root / "include/dae" / f
                for f in ("queue.cuh", "virtualcore.cuh", "context.cuh", "opcode.cuh.inc")
            ],
        ]
        self.path = build(
            source,
            includes=[here / "inst_donors", root / "include"],
            extra=b"".join(p.read_bytes() for p in headers),
            prefix=False,
        )
        self.lib = ctypes.CDLL(str(self.path))
        self.fns = {}
        self.cursors = {}
        for m in macros:
            fn = getattr(self.lib, "launch_" + str(ids[m["id"]]))
            fn.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_void_p]
            self.fns[m["id"]] = fn
            if m["attrs"]["transport"] == "live_queue":
                self.cursors[m["id"]] = torch.empty(1, device="cuda", dtype=torch.int32)

    def run(self, m, buffers, stream):
        pointers = [buffers[n].data_ptr() for n in m["inputs"] + m["outputs"]]
        cursor = self.cursors.get(m["id"])
        err = self.fns[m["id"]](
            (ctypes.c_void_p * len(pointers))(*pointers),
            cursor.data_ptr() if cursor is not None else 0,
            stream,
        )
        if err:
            raise RuntimeError(f"Lane macro launch failed with CUDA error {err}")


def compile_many(macros, model, batch, context):
    return Library(macros, batch)
