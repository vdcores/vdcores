"""Reuse WarpFactory's exact 12-bit packets with a row-major warp dot."""

import ctypes as C
from functools import lru_cache
from pathlib import Path

import torch
from llama.packed import load_library

from .cuda import compile_cuda, substitute


def constant(band):
    """The high bytes store sign and three bits relative to this exponent."""
    if type(band) is not int or band % 2 or not 0 <= band <= 240:
        raise ValueError("Expected a 16-exponent band aligned to a high byte")
    return (band // 2) * 0x01010101


@lru_cache(None)
def library(band):
    p, i = C.c_void_p, C.c_int
    if band == 108:
        module = load_library("packed_packet")
    else:
        original = Path(__file__).resolve().parent.parent / "llama/packed_packet.cu"
        header = substitute(source(), "0x36363636u", f"{constant(band)}u")
        code = substitute(original.read_text(), '#include "packed_packet.cuh"', header)
        module = C.CDLL(str(compile_cuda(code)))
    fn = module.wf_packet_lane_pack
    fn.argtypes = [p, p, p, p, i, i, i, p]
    fn.restype = i
    return fn


def encode(weight, band=108):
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
        rc = library(band)(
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


def choose_band(weights):
    """Estimate escape traffic from immutable 8-BF16 lane records.

    Sample every operand in a shape group. Stride through rows to avoid
    measuring only a single head. The actual packer handles every escape.
    """
    samples = []
    for t in weights:
        rows = t.view(torch.int16).view(-1, 8)
        samples.append(rows[:: max(1, rows.shape[0] // 2048 + 1)])
    data = torch.cat(samples).cpu().int()
    exp = (data >> 7) & 255
    low, high = exp.amin(1), exp.amax(1)
    counts = {k: int(((low < k) | (high >= k + 16)).sum()) for k in range(0, 242, 2)}
    best = min(counts, key=lambda k: (counts[k], abs(k - 108)))
    return dict(band=best, words=len(data), escaped=counts[best], default=counts[108])
