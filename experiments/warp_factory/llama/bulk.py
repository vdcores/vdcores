"""Hopper asynchronous bulk delivery of planar encoded weight fragments."""
import ctypes

import torch

import packed


def build_library():
    lib = packed.load_library("bulk")
    p, i = ctypes.c_void_p, ctypes.c_int
    lib.wf_bulk.argtypes = [packed.View, p, p, p, p, i, i, i, i, i, i, i, p]
    lib.wf_bulk.restype = i
    return lib


def project(lib, weight, x, out, partial, residual, rows, cols, batch, warps, splits, steps, early=False, loader=False):
    if weight.mode or weight.stripe:
        raise ValueError("Bulk copies require the two contiguous planar streams")
    err = lib.wf_bulk(weight.view(), x.data_ptr(), out.data_ptr(), partial.data_ptr(),
                      residual.data_ptr() if residual is not None else None, rows, cols, batch,
                      warps, splits, steps, int(early) | (int(loader)<<1), torch.cuda.current_stream(x.device).cuda_stream)
    if err:
        raise RuntimeError(f"Bulk weight delivery launch failed with CUDA error {err}")
