"""Statically partition each output tile's K fragments into compact and raw spans."""

import ctypes
from dataclasses import dataclass

import torch


class View(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_void_p)
        for name in ("low", "codes", "dense", "compact_k", "dense_k", "spans")
    ]


@dataclass
class Weight:
    low: torch.Tensor
    codes: torch.Tensor
    dense: torch.Tensor
    compact_k: torch.Tensor
    dense_k: torch.Tensor
    spans: torch.Tensor

    @property
    def nbytes(self):
        return sum(t.nbytes for t in vars(self).values())

    def view(self):
        return View(*(t.data_ptr() for t in vars(self).values()))


def prepare(packed, cols, splits):
    if packed.mode or packed.stripe:
        raise ValueError("Input must be planar, tile-major")
    per_tile = cols // 16
    if per_tile % splits or per_tile >= 65536:
        raise ValueError("K partition must consist of whole MMA fragments")
    flags = packed.exceptions >= 0
    n = flags.numel()
    ordinal = torch.arange(n, device=flags.device, dtype=torch.int32)
    k = (ordinal % per_tile).to(torch.int16)
    step = per_tile // splits
    exception_count = flags.view(-1, step).sum(1, dtype=torch.int32)
    raw_end = exception_count.cumsum(0, dtype=torch.int32)
    dense_start = raw_end - exception_count
    compact_start = ordinal[: n // step] * step - dense_start
    spans = torch.stack(
        (compact_start, dense_start, step - exception_count, exception_count), dim=1
    )
    return Weight(
        packed.low.view(n, 32, 2)[~flags],
        packed.codes.view(n, 32)[~flags],
        packed.fallback,
        k[~flags],
        k[flags],
        spans.contiguous(),
    )


def bind(lib):
    p, i = ctypes.c_void_p, ctypes.c_int
    lib.wf_partitioned.argtypes = [p, p, p, p, p, i, i, i, i, i, i, i, p, p]
    lib.wf_partitioned.restype = i
