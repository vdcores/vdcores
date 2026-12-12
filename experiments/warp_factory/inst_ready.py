"""Persistent worker grids connecting compiled macro stages through sharded global ready FIFOs."""

import ctypes
from pathlib import Path

import torch

from inst_donors import lower
from inst_misc import build


ROOT = Path(__file__).resolve().parent


def attention_code(m, model, batch, context):
    a = m["attrs"]
    stages = m["stages"]
    kinds = [s["kind"] for s in stages]
    if kinds not in (["attn_chunk", "attn_merge"], ["attn_scores", "attn_values", "attn_merge"]):
        raise ValueError("Unknown attention queue stage sequence")
    if not a["fused_rope"] or any(not s["insts"] for s in stages):
        raise ValueError("Queued attention requires a full rotary/attention chain")
    for stage in stages:
        lower.emit(stage, model, batch, context)
    banks, workers = a["banks"], a["workers"]
    if banks not in (1, 2, 4, 8) or workers < 1:
        raise ValueError("Invalid queue count or worker grid")
    x, y, z, t = [a[k] for k in ("x", "y", "z", "t")]
    h, k, d = [model[n] for n in ("heads", "kv_heads", "head_dim")]
    live = "generation_chunks" in a
    c = a.get("generation_chunks", (context + z*t - 1) // (z*t))
    if live and (batch != 1 or len(stages) != 2 or c < y or not 1 <= a["merge_warps"] <= y*z):
        raise ValueError("Live attention needs a legal split and stripe mapping")
    tasks = batch * (h // y) * c
    three = len(stages) == 3
    flags = [
        three,
        a["out_layout"] == "mma-B",
        a.get("padding_initialized", False),
        a.get("trace", False),
        a.get("home_bank") == "sm",
    ]
    params = (
        ",".join(map(str, [batch, h, k, d, context, x, y, z, t, banks]))
        + ","
        + ",".join(str(f).lower() for f in flags)
        + f",{a.get('producer_sm_residues', 0)}"
    )
    if live:
        stages = a["kv_regions"][0].get("stages", 1) if a.get("kv_regions") else 1
        if stages * max(4*z*t*d, 4*z*y*(d+2)) + 8 > 48*1024:
            raise ValueError("KV staging and queue state exceed the CTA shared memory budget")
        params += f",{c},{a['merge_warps']},{stages}"
    nargs = 14 if live else 13
    source = f"""
using Impl=wf_ready::QueuedAttention<{params}>;
extern "C" size_t workspace() {{ return sizeof(Impl::State); }}
__global__ void execute(BF* joined,BF* cosine,BF* sine,BF* keys,BF* vals,BF* nk,BF* nv,BF* output,
    float* partial,float* md,float* prob,Impl::State* state,unsigned long long* trace{",const int* cursor" if live else ""}) {{
    {"cudaTriggerProgrammaticLaunchCompletion();" if a.get("trigger") else ""}
    Impl::run(joined,cosine,sine,keys,vals,nk,nv,output,partial,md,prob,state,trace{",cursor" if live else ""});
}}
extern "C" int launch(void** ptr,cudaStream_t stream) {{
    void* args[{nargs}]; for(int i=0;i<{nargs};++i) args[i]=ptr+i;
    return cudaLaunchKernel((const void*)execute,dim3({min(tasks, workers)}),dim3({x},{y},{z}),args,0,stream);
}}"""
    n = batch * h * c
    return (
        source,
        [n * d * (z if three else 1), n * 2 * (z if three else 1), n * z * t if three else 1],
        tasks * (3 if three else 2),
    )


class Library:
    def __init__(self, macros, model, batch, context):
        folder = lower.ROOT / "build/warp_factory/donors"
        upstream = lower.acquire_sources(folder)
        cccl = upstream / f"cccl-{lower.CCCL_REV}"
        self.paths = {}
        self.bindings = {}
        self.traces = {}
        for m in macros:
            lane = m["stages"][0]["kind"] == "pointwise"
            if lane:
                from inst_ready_lane import emit

                src, sizes, jobs = emit(m, batch)
                header = (
                    '#include "norm.cuh"\n#include "pointwise.cuh"\n#include "inst_ready.cuh"\n'
                )
            else:
                src, sizes, jobs = attention_code(m, model, batch, context)
                header = '#include "inst_ready_attention.cuh"\n'

            if src not in self.paths:
                binary = build(
                    header + src,
                    includes=[
                        ROOT,
                        ROOT / "inst_donors",
                        upstream / "include",
                        cccl / "libcudacxx/include",
                        cccl / "cub",
                        cccl / "thrust",
                    ],
                    extra=b"".join(
                        (ROOT / f).read_bytes()
                        for f in (
                            "inst_ready.cuh",
                            "inst_ready_attention.cuh",
                            "inst_donors/attention.cuh",
                            "inst_donors/norm.cuh",
                            "inst_donors/pointwise.cuh",
                        )
                    )
                    + (lower.HEADERS_SHA256 + lower.CCCL_SHA256).encode(),
                    prefix=False,
                )
                self.paths[src] = binary
            self.path = self.paths[src]
            lib = ctypes.CDLL(str(self.path))
            lib.workspace.restype = ctypes.c_size_t
            fn = lib.launch
            fn.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
            fn.restype = ctypes.c_int
            scratch = [
                torch.empty(n, device="cuda", dtype=torch.bfloat16 if lane else torch.float)
                for n in sizes
            ]
            scratch.append(torch.zeros(lib.workspace(), device="cuda", dtype=torch.uint8))
            trace = torch.empty(
                (jobs, 3) if m["attrs"].get("trace") else (1,), device="cuda", dtype=torch.int64
            )
            scratch.append(trace)
            self.traces[m["id"]] = trace
            self.bindings[m["id"]] = (fn, scratch, m["inputs"] + m["outputs"])

    def run(self, m, buffers, stream):
        fn, scratch, names = self.bindings[m["id"]]
        tensors = [buffers[n] for n in names]
        if m["stages"][0]["kind"] != "pointwise" and (
            tensors[3].data_ptr() != tensors[5].data_ptr()
            or tensors[4].data_ptr() != tensors[6].data_ptr()
        ):
            raise ValueError("Queued cache writes must alias their input caches")
        ptrs = [t.data_ptr() for t in tensors + scratch]
        if "generation_chunks" in m["attrs"]:
            ptrs.append(buffers["decode.position"].data_ptr())
        code = fn((ctypes.c_void_p * len(ptrs))(*ptrs), stream)
        if code:
            raise RuntimeError(f"CUDA error {code} launching queued macro stages")
