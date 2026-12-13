"""Emit lookup and greedy-reduction kernels from warp instructions."""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import math
import os
from pathlib import Path
import subprocess
import tempfile
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
KINDS = {"embed", "argmax", "argmax_tiles", "argmax_merge"}
TILES = ("argmax.load_pair", "argmax.warp_max", "argmax.cta_max")


class KernelSignature(NamedTuple):
    kind: str
    ops: tuple
    width: int
    chunk: int
    transport: str
    gather_width: int
    trigger: bool
    acquire: bool
    loads: tuple
    pair_body: str
    advance: tuple


def signature(m):
    attrs = m["attrs"]
    return KernelSignature(
        m["kind"],
        tuple(i["op"] for i in m["insts"]),
        attrs["width"],
        attrs.get("chunk", 1024),
        attrs.get("internal_transport", "cuda"),
        attrs.get("gather_width", 0),
        attrs.get("feedback_trigger", False),
        attrs.get("acquire", False),
        tuple(
            (r["bytes"], r["chunk"], r.get("route", "cta"), r.get("warp", 0), r.get("workers", 0))
            for r in m.get("early_loads", [])
        ),
        attrs.get("pair_body", "packed"),
        tuple(attrs.get("advance_decode", ())),
    )


def emit(key, batch, index):
    kind, ops, width, chunk, transport, gather, trigger, acquire, loads, pair_body, advance = key
    shards = math.ceil(width / chunk)
    name = f"macro_{index}"
    extra = ",int* position,int64_t* history,const uint4* rotary,uint4* row_data" if advance else ""
    state = ",position,history,rotary,row_data" if advance else ""
    publish = ""
    if advance:
        dim, capacity = advance
        publish = f"""
        if(threadIdx.x<32) {{
            int pos=__shfl_sync(0xffffffffu, threadIdx.x==0 ? *position : 0, 0);
            constexpr int vectors={2*dim//8};
            if(pos+1<{capacity})
                for(int j=threadIdx.x;j<vectors;j+=32) row_data[j]=rotary[(pos+1)*vectors+j];
            if(threadIdx.x==0) {{ history[pos]=*out; *position=pos+1; }}
        }}"""
    if gather:
        extra += ",const BF* table,BF* next_input"
        state += ",table,next_input"
        # Only the CTA that acquired the last partial runs this continuation.
        publish += f"""
        __shared__ int64_t winner;
        if(threadIdx.x==0) winner=*out;
        __syncthreads();
        embedding<{gather}>(&winner,table,next_input,0);"""
    prefix = f'extern "C" int {name}(void* a,void* b,void* c,void* scratch,void* counts,void* ticket{extra},cudaStream_t stream)'
    if kind == "embed":
        if ops != ("embed.gather",) or width % 8:
            raise ValueError("Expected a complete vector embedding gather")
        if acquire:
            prefetch = ""
            if loads:
                ((size, stride, *_),) = loads
                prefetch = f"""
    for(int i=threadIdx.x*{stride};i<{size};i+=blockDim.x*{stride}) {{
        unsigned bytes=min({stride},{size}-i);
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(packets+i),"r"(bytes):"memory");
    }}"""
            return f"""
__global__ void k_{index}(const int64_t* ids,const BF* w,BF* dst,const char* packets) {{
    {prefetch}
    cudaGridDependencySynchronize();
    embedding<{width}>(ids,w,dst);
}}
{prefix} {{
    cudaLaunchAttribute attr{{}};
    attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed=1;
    cudaLaunchConfig_t cfg{{}};
    cfg.gridDim=dim3({batch}); cfg.blockDim=dim3(128); cfg.stream=stream;
    cfg.attrs=&attr; cfg.numAttrs=1;
    return cudaLaunchKernelEx(&cfg,k_{index},(int64_t*)a,(BF*)b,(BF*)c,(char*)scratch);
}}"""
        return f"""
__global__ void k_{index}(const int64_t* ids,const BF* w,BF* dst) {{
    embedding<{width}>(ids,w,dst);
}}
{prefix} {{
    k_{index}<<<{batch},128,0,stream>>>((int64_t*)a,(BF*)b,(BF*)c);
    return cudaGetLastError();
}}"""
    if kind == "argmax_merge":
        if ops != ("argmax.merge",):
            raise ValueError("Expected a value/index merge")
        return f"""
__global__ void k_{index}(const Pair* pairs,int64_t* out{extra}) {{
    __shared__ Pair shared[8];
    merge_pairs<{shards}>(pairs+blockIdx.x*{shards},out+blockIdx.x,shared);
    {publish}
}}
{prefix} {{
    k_{index}<<<{batch},256,0,stream>>>((Pair*)a,(int64_t*)b{state});
    return cudaGetLastError();
}}"""
    if not 1 <= chunk <= 65535 or width <= 0:
        raise ValueError("Tile indices must fit in 16 bits")
    combined = kind == "argmax"
    if ops != TILES + (("argmax.merge",) if combined else ()):
        raise ValueError(f"Unexpected reduction sequence {ops}")
    if combined and transport not in ("atomic", "live_queue"):
        raise ValueError("A cross-CTA merge needs an atomic handoff or a queue")
    queue = transport == "live_queue"
    hint = ""
    if loads:
        from inst_sm import prefetch

        if not combined or queue:
            raise ValueError("An immutable packet hint needs the unused atomic-sampler ticket slot")
        ((size, chunk_bytes, route, warp, workers),) = loads
        hint = prefetch("ticket", size, chunk_bytes, workers, route=route, warp=warp)
    pick = (
        f"""if(threadIdx.x==0) tile=Atomic(*ticket).fetch_add(1,cuda::memory_order_relaxed);
        __syncthreads();
        if(tile>={batch * shards}) return;"""
        if queue
        else "tile=blockIdx.x;"
    )
    if not queue:
        pick = "const int tile=blockIdx.x;"
    loader = "aten_load_pair" if pair_body == "aten" else "load_pair"
    seq = {
        TILES[0]: f"unsigned local={loader}<{width},{chunk}>(input+row*{width},shard);",
        TILES[1]: "unsigned warp=warp_max(local);",
        TILES[
            2
        ]: f"unsigned reduced=cta_max(warp,shared);\nif(threadIdx.x==0) partials[tile]=global_pair<{chunk}>(reduced,shard);",
        "argmax.merge": f"""if (threadIdx.x==0)
            last=(Atomic(counts[row]).fetch_add(1,cuda::memory_order_acq_rel)=={shards - 1});
        __syncthreads();
        if (last) {{
            merge_pairs<{shards}>(partials+row*{shards},out+row,scratch);
            {publish}
            if(threadIdx.x==0) Atomic(counts[row]).store(0,cuda::memory_order_release);
        }}""",
    }
    loop_header = "while(true)" if queue else ""
    prefix_memset = (
        "auto rc=cudaMemsetAsync(ticket,0,sizeof(unsigned),stream); if(rc!=cudaSuccess) return rc;"
        if queue
        else ""
    )
    launch = min(batch * shards, 132) if queue else batch * shards
    return f"""
__global__ void k_{index}(const BF* input,Pair* partials,int64_t* out,unsigned* counts,unsigned* ticket{extra}) {{
    {"cudaTriggerProgrammaticLaunchCompletion();" if trigger else ""}
    {hint}
    __shared__ unsigned shared[8],last;
    __shared__ Pair scratch[8];
    {"__shared__ unsigned tile;" if queue else ""}
    {loop_header} {{
        {pick}
        int row=tile/{shards},shard=tile%{shards};
        {chr(10).join(seq[op] for op in ops)}
        {"__syncthreads();" if queue else ""}
    }}
}}
{prefix} {{
    {prefix_memset}
    k_{index}<<<{launch},256,0,stream>>>((BF*)a,(Pair*){"scratch" if combined else "b"},(int64_t*)b,
                                      (unsigned*)counts,(unsigned*)ticket{state});
    return cudaGetLastError();
}}"""


def build(source, *, includes=(), extra=b"", prefix=True):
    preamble = '#include "inst_misc.cuh"\nusing namespace warp_inst;\n'
    source = (preamble if prefix else "") + source
    data = (
        extra
        + source.encode()
        + (HERE / "inst_misc.cuh").read_bytes()
        + subprocess.check_output(["nvcc", "--version"])
    )
    root = (
        HERE.parents[1] / "build" / "warp_factory" / "inst" / hashlib.sha256(data).hexdigest()[:24]
    )
    root.mkdir(parents=True, exist_ok=True)
    path = root / "misc.so"
    with (root / "build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            cu = root / "misc.cu"
            cu.write_text(source)
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                out = Path(tmp) / "misc.so"
                subprocess.run(
                    [
                        "nvcc",
                        "-O3",
                        "-std=c++17",
                        "-arch=sm_90a",
                        "-shared",
                        "-Xcompiler=-fPIC",
                        "-I",
                        str(HERE),
                        *[f"-I{p}" for p in includes],
                        str(cu),
                        "-o",
                        str(out),
                    ],
                    check=True,
                )
                os.replace(out, path)
    return path


class Library:
    def __init__(self, macros, batch):
        import torch

        keys = list(dict.fromkeys(signature(m) for m in macros))
        src = "\n".join(emit(k, batch, i) for i, k in enumerate(keys))
        kwargs = {}
        if any(k.advance for k in keys):
            src += '\n#include "inst_replay.cuh"\n'
            kwargs["extra"] = (HERE / "inst_replay.cuh").read_bytes()
        if any(k.pair_body == "aten" for k in keys):
            include = Path(torch.__file__).resolve().parent / "include"
            header = include / "ATen/native/SharedReduceOps.h"
            src = '#include "inst_aten.cuh"\n' + src
            kwargs = dict(
                includes=[include],
                extra=kwargs.get("extra", b"") + header.read_bytes()
                + (HERE / "inst_aten.cuh").read_bytes()
                + torch.__version__.encode(),
            )
        self.path = build(src, **kwargs)
        self.lib = ctypes.CDLL(str(self.path))
        self.functions = {}
        self.scratch = {}
        for i, key in enumerate(keys):
            fn = getattr(self.lib, f"macro_{i}")
            state_args = (4 if key.advance else 0) + (2 if key.gather_width else 0)
            fn.argtypes = [ctypes.c_void_p] * (7 + state_args)
            self.functions[key] = fn
        for m in macros:
            if m["kind"] == "argmax":
                a = m["attrs"]
                self.scratch[m["id"]] = (
                    torch.empty(
                        batch * math.ceil(a["width"] / a["chunk"]), device="cuda", dtype=torch.int64
                    ),
                    torch.zeros(batch, device="cuda", dtype=torch.int32),
                    torch.empty(1, device="cuda", dtype=torch.int32),
                )

    def run(self, m, buffers, stream):
        ptrs = [buffers[n].data_ptr() for n in m["inputs"] + m["outputs"]]
        ptrs += [0] * (3 - len(ptrs))
        aux = [t.data_ptr() for t in self.scratch.get(m["id"], ())]
        for load in m.get("early_loads", []):
            packets = buffers["weight_packets", load["consumer"]]
            if packets.nbytes < load["bytes"]:
                raise ValueError("Prefetch exceeds the packed weight buffer")
            if m["kind"] == "argmax":
                aux[2] = packets.data_ptr()
            else:
                aux.append(packets.data_ptr())
        step = []
        if m["attrs"].get("advance_decode"):
            names = ("decode.position", "decode.history", "decode.rotary_table", "decode.rotary_row")
            step = [buffers[n].data_ptr() for n in names]
            if m["attrs"].get("gather_width"):
                step += [buffers[m["state_inputs"][-1]].data_ptr(), buffers[m["state_outputs"][-1]].data_ptr()]
        rc = self.functions[signature(m)](*ptrs, *aux, *([0] * (3 - len(aux))), *step, stream)
        if rc:
            raise RuntimeError(f"CUDA error {rc} launching {m['kind']}")


def compile_many(macros, model, batch, context):
    return Library([m for m in macros if m["kind"] in KINDS], batch)
