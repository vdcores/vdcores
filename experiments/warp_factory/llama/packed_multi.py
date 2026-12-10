"""Share an activation fragment between M output tiles in one warp."""

import ctypes

import packed
import torch


def build_library():
    lib = packed.load_library("packed_multi")
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    lib.wf_packed_multi.argtypes = [packed.View, ptr, ptr, ptr, ptr, *([integer] * 9), ptr]
    lib.wf_packed_multi.restype = integer
    lib.wf_pack_b.argtypes = [ptr, ptr, integer, integer, ptr]
    lib.wf_pack_b.restype = integer
    return lib


def prepare(codec_lib, lane_weight, m, stripe):
    rows, cols = lane_weight.shape
    groups = rows // (16 * m)
    k_tiles = cols // 16
    weight = lane_weight.view(groups, m, k_tiles // stripe, stripe, 256)
    # The K stripe, consecutive output tiles, and four BF162 A-registers per lane.
    physical = weight.permute(0, 2, 1, 3, 4).contiguous().view(rows, cols)
    return packed.prepare(codec_lib, physical, mode=1)


def pack_activation(lib, x, out=None):
    batch, cols = x.shape
    if out is None:
        out = torch.empty(
            (cols // 16, 4 if batch == 1 else 32, 2), device=x.device, dtype=torch.int32
        )
    packed._call(lib.wf_pack_b, x.device, x, out, cols, batch)
    return out


def project(
    lib,
    weight,
    x,
    out,
    partial,
    residual,
    rows,
    cols,
    batch,
    m,
    kw,
    splits,
    preload,
    stripe,
    packed_b=False,
):
    packed._call(
        lib.wf_packed_multi,
        x.device,
        weight.view(),
        x,
        out,
        partial,
        residual,
        rows,
        cols,
        batch,
        m,
        kw,
        splits,
        preload,
        stripe,
        int(packed_b),
    )
