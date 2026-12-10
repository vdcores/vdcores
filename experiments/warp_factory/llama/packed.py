"""Lossless BF16 12-bit MMA delivery with verbatim exception fragments."""

import ctypes
import hashlib
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch


class View(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in ("low", "codes", "exceptions", "fallback")]


def load_library(name):
    folder = Path(__file__).resolve().parent
    source = folder / (name + ".cu")
    compiler = subprocess.check_output(["nvcc", "--version"])
    header = folder / (name + ".cuh")
    extra = header.read_bytes() if name != "packed" and header.exists() else b""
    key = hashlib.sha256(
        source.read_bytes() + (folder / "packed.cuh").read_bytes() + extra + compiler
    )
    root = folder.parents[2] / "build" / "warp_factory"
    root.mkdir(parents=True, exist_ok=True)
    so = root / f"{name}-{key.hexdigest()[:24]}.so"
    if not so.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            dest = Path(tmp) / so.name
            subprocess.run(
                [
                    "nvcc",
                    "-O3",
                    "-std=c++17",
                    "-arch=sm_90a",
                    "-shared",
                    "-Xcompiler=-fPIC",
                    str(source),
                    "-o",
                    str(dest),
                ],
                check=True,
            )
            os.replace(dest, so)
    return ctypes.CDLL(str(so))


def build_library():
    lib = load_library("packed")
    p, i = ctypes.c_void_p, ctypes.c_int
    for name, signature in {
        "encode": [p, p, p, p, i, i, p],
        "store": [p, p, p, p, p, i, i, p],
        "decode": [View, p, i, i, p],
        "project": [p, View, p, p, p, p, *([i] * 11), p],
    }.items():
        method = getattr(lib, "wf_packed_" + name)
        method.argtypes = signature
        method.restype = i
    return lib


@dataclass
class Weight:
    low: torch.Tensor
    codes: torch.Tensor
    exceptions: torch.Tensor
    fallback: torch.Tensor
    mode: int
    stripe: int

    def view(self):
        codes = self.low.data_ptr() + 256 if self.mode == 2 else self.codes.data_ptr()
        return View(
            self.low.data_ptr(), codes, self.exceptions.data_ptr(), self.fallback.data_ptr()
        )

    @property
    def nbytes(self):
        return sum(t.nbytes for t in (self.low, self.codes, self.exceptions, self.fallback))


def _call(method, device, *args):
    err = method(
        *(v.data_ptr() if torch.is_tensor(v) else v for v in args),
        torch.cuda.current_stream(device).cuda_stream,
    )
    if err:
        raise RuntimeError(f"{method.__name__} failed with CUDA error {err}")


def prepare(lib, lane_weight, mode=0, stripe=0):
    """Encode contiguous m16n8k16 A-fragments produced by wf_pack outside graph capture."""
    if (
        lane_weight.dtype != torch.bfloat16
        or not lane_weight.is_cuda
        or not lane_weight.is_contiguous()
        or lane_weight.numel() % 256
    ):
        raise ValueError("Expected a CUDA BF16 matrix of contiguous 256-word MMA fragments")
    n = lane_weight.numel() // 8
    groups = n // 32
    device = lane_weight.device

    def empty(shape):
        return torch.empty(shape, device=device, dtype=torch.int32)

    if mode not in (0, 1, 2, 3) or stripe not in (0, 8):
        raise ValueError("Expected delivery mode 0/1/2/3 and physical pack stripe 0/8")
    low, codes, flags = (
        (empty((groups, 96)), empty(0), empty(groups))
        if mode == 2
        else (empty((n, 2)), empty(n), empty(groups))
    )
    codes_ptr = low.data_ptr() + 256 if mode == 2 else codes.data_ptr()
    _call(lib.wf_packed_encode, device, lane_weight, low, codes_ptr, flags, n, int(mode == 2))
    ends = flags.cumsum(dim=0, dtype=torch.int32)
    count = int(ends[-1])
    exceptions = torch.where(flags.bool(), ends - 1, -1)
    fallback = empty((count, 32, 4))
    if count:
        _call(
            lib.wf_packed_store,
            device,
            lane_weight,
            exceptions,
            fallback,
            low,
            codes_ptr,
            n,
            int(mode == 2),
        )
    if mode == 3:
        vectors = empty((groups, 24, 4))
        bytes_low = low.view(groups, 32, 2)
        nibbles = codes.view(groups, 32)
        vectors[:, :, :2] = bytes_low[:, :24]
        vectors[:, :, 2] = nibbles[:, :24]
        vectors[:, :8, 3] = bytes_low[:, 24:, 0]
        vectors[:, 8:16, 3] = bytes_low[:, 24:, 1]
        vectors[:, 16:24, 3] = nibbles[:, 24:]
        low, codes = vectors, empty(0)
    return Weight(low, codes, exceptions, fallback, mode, stripe)


def decode(lib, weight, out):
    _call(lib.wf_packed_decode, out.device, weight.view(), out, out.numel() // 8, weight.mode)


def project(
    lib,
    weight,
    x,
    output,
    partial,
    residual,
    rows,
    cols,
    batch,
    warps,
    splits,
    stages=4,
    stripe=0,
    cluster=False,
    defer_collect=False,
    b_layout=False,
):
    """Use either compressed Weight or the matching dense BF16 MMA fragment tensor."""
    dense = weight if torch.is_tensor(weight) else None
    view = View() if dense is not None else weight.view()
    _call(
        lib.wf_packed_project,
        x.device,
        dense,
        view,
        x,
        output,
        partial,
        residual,
        rows,
        cols,
        batch,
        warps,
        splits,
        stages,
        0 if dense is not None else weight.mode,
        stripe if dense is not None else weight.stripe,
        int(cluster),
        int(defer_collect),
        int(b_layout),
    )
