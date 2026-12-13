"""Reuse WarpFactory's exact 12-bit packets with a row-major warp dot."""

import ctypes as C
from functools import lru_cache
from pathlib import Path

import torch
from llama.packed import load_library


@lru_cache(None)
def library():
    p, i = C.c_void_p, C.c_int
    fn = load_library("packed_packet").wf_packet_lane_pack
    fn.argtypes = [p, p, p, p, i, i, i, p]
    fn.restype = i
    return fn


def encode(weight):
    rows, k = weight.shape
    if (
        rows % 16
        or k % 2048
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or not weight.is_cuda
    ):
        raise ValueError("Unsupported packet layout")
    counts = torch.zeros(32, dtype=torch.int, device=weight.device)

    def run(packets=None, repairs=None):
        rc = library()(
            weight.data_ptr(),
            packets.data_ptr() if packets is not None else None,
            repairs.data_ptr() if repairs is not None else None,
            counts.data_ptr(),
            rows,
            k,
            2,
            torch.cuda.current_stream().cuda_stream,
        )
        if rc:
            raise RuntimeError(rc)

    run()
    repairs = torch.empty(max(1, int(counts.max())), 32, 4, dtype=torch.int, device=weight.device)
    packets = torch.empty((weight.numel() // 32, 12), dtype=torch.int, device=weight.device)
    counts.zero_()
    run(packets, repairs)
    return packets, repairs


def source():
    root = Path(__file__).resolve().parent.parent / "llama"
    src = (
        (root / "packed_packet.cuh")
        .read_text()
        .replace('#include "packed.cuh"', (root / "packed.cuh").read_text())
    )
    return src.replace("#pragma once", "")
