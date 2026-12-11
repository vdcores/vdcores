"""Measure CTA-local warp admission order, including credit reuse, on a GPU."""

import ctypes
import subprocess
import tempfile
from pathlib import Path

import torch

from inst_warp_order import WarpOrder, wrap


def check():
    warps, blocks, tiles = 16, 8, 11
    specs = [WarpOrder("witness", g, first=g-1, window=w)
             for g in (2, 4, 8) for w in (0, 1, 2, 4) if g * max(1, w) <= 14]
    kernels = ["#include <cuda_runtime.h>"]
    for idx, order in enumerate(specs):
        desc = order.describe(warps, 1)
        code = wrap({"order_wait": desc, "order_arrive": desc}, """
        if (threadIdx.x % 32 == 0) {
            volatile unsigned long long *out = ticks + ((blockIdx.x * tiles + t) * warps + threadIdx.x / 32) * 2;
            unsigned long long begin, end;
            asm volatile("{.reg .pred p; setp.ne.u32 p,%1,0; mov.u64 %0,0; @p mov.u64 %0, %%clock64;}"
                         : "=&l"(begin) : "r"(token) : "memory");
            out[0] = begin;
            asm volatile("mov.u64 %0, %%clock64;" : "=l"(end) :: "memory");
            out[1] = end;
        }""", "threadIdx.x", "t", "tiles", input_reg="token")
        kernels.append(f"""
        __global__ void k{idx}(unsigned long long *ticks) {{
            constexpr int tiles={tiles}, warps={warps};
            __shared__ volatile unsigned order_scratch[32*warps];
            for(int t=0;t<tiles;++t) {{ unsigned token=t+1; {code} }}
        }}
        extern "C" int run{idx}(unsigned long long *ticks, cudaStream_t s) {{
            k{idx}<<<{blocks},{32*warps},0,s>>>(ticks); return cudaGetLastError();
        }}""")
    with tempfile.TemporaryDirectory() as tmp:
        src, so = Path(tmp)/"order.cu", Path(tmp)/"order.so"
        src.write_text("\n".join(kernels))
        subprocess.run(["nvcc", "-O3", "-arch=sm_90a", "-shared", "-Xcompiler=-fPIC",
                        str(src), "-o", str(so)], check=True)
        lib = ctypes.CDLL(str(so))
        for idx, order in enumerate(specs):
            ticks = torch.zeros((blocks, tiles, warps, 2), dtype=torch.int64, device="cuda")
            fn = getattr(lib, f"run{idx}")
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            assert fn(ticks.data_ptr(), torch.cuda.current_stream().cuda_stream) == 0
            records = ticks.cpu().numpy().reshape(blocks, tiles, order.groups, -1, 2)
            assert (records[...,0] > 0).all() and (records[...,1] >= records[...,0]).all()
            # Every comparison is within a CTA on one SM's clock domain.
            for t in range(tiles if order.window else 1):
                for rank in range(order.groups):
                    physical = (rank + order.first) % order.groups
                    if rank:
                        before = records[:,t,(physical-1)%order.groups,:,1]
                    elif order.window and t >= order.window:
                        before = records[:,t-order.window,(physical-1)%order.groups,:,1]
                    else:
                        continue
                    after = records[:,t,physical,:,0]
                    assert (before.max(axis=1) <= after.min(axis=1)).all(), (order, t, rank)
            print(f"{order.groups} cohorts, window {order.window}, all handoffs ordered", flush=True)


if __name__ == "__main__":
    check()
