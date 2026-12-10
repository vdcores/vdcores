"""Compose FlashInfer 0.7.6.post1 decode actions into Hopper kernels.

The build reads the original Apache-2.0 FlashInfer headers at FI_REV and the
upstream-pinned CCCL submodule. All downloaded source stays in the build
directory. The CUDA translation unit supplies the tile assignment, shared
storage and kernel boundaries. QK, PV, online-state merge and normalization
are called directly from the upstream headers.
"""
from concurrent.futures import ThreadPoolExecutor
import ctypes
import fcntl
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen

FI_REV = "f0f9df2bc4f0f8115cc128a6ea15891b2cd152bd"
CCCL_REV = "16bd510c9b712e82b0ab6cbb630d8e29ba1f7116"
HEADERS_SHA256 = "15d244f2cf9fc4f30efe2534a7344be50afe9eed0af1a6b4f57ef71014c9ea39"
CCCL_SHA256 = "8c4a1bebc5dfefaebbd40f21460951c62403f9c1f7c52b151b99cae82a02c844"
HEADERS = (
    "attention/cascade.cuh", "attention/decode.cuh", "attention/state.cuh",
    "attention/variant_helper.cuh", "attention/variants.cuh", "cp_async.cuh",
    "exception.h", "fastdiv.cuh", "layout.cuh", "math.cuh", "page.cuh",
    "pos_enc.cuh", "utils.cuh", "vec_dtypes.cuh",
)
MODES = ("separate", "chunk", "row")
ROOT = Path(__file__).resolve().parents[3]
SOURCE = Path(__file__).with_name("flashinfer_attention.cu")


def fetch(url, dest):
    with urlopen(url, timeout=60) as resp:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(resp.read())


def acquire_sources(directory):
    target = directory / f"source-{FI_REV}-{CCCL_REV}"
    if target.is_dir():
        return target
    with TemporaryDirectory(dir=directory) as tmp:
        root = Path(tmp) / "source"
        def fetch_header(name):
            path = f"include/flashinfer/{name}"
            fetch(f"https://raw.githubusercontent.com/flashinfer-ai/flashinfer/{FI_REV}/{path}",
                  root / path)

        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(fetch_header, HEADERS))
        digest = hashlib.sha256()
        for name in HEADERS:
            path = f"include/flashinfer/{name}"
            digest.update(path.encode() + b"\0" + (root / path).read_bytes())
        if digest.hexdigest() != HEADERS_SHA256:
            raise RuntimeError("FlashInfer header checksum mismatch")
        archive = Path(tmp) / "cccl.tar.gz"
        fetch(f"https://codeload.github.com/NVIDIA/cccl/tar.gz/{CCCL_REV}", archive)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != CCCL_SHA256:
            raise RuntimeError("CCCL archive checksum mismatch")
        with tarfile.open(archive) as src:
            prefixes = tuple(f"cccl-{CCCL_REV}/{p}/" for p in ("libcudacxx/include", "cub/cub", "thrust/thrust"))
            src.extractall(root, members=(m for m in src if m.name.startswith(prefixes)), filter="data")
        root.rename(target)
    return target


@lru_cache(maxsize=None)
def build_library(arch="sm_90a"):
    """Build with nvcc without opening a GPU device."""
    directory = ROOT / "build" / "warp_factory" / "donors"
    directory.mkdir(parents=True, exist_ok=True)
    flags = ("-O3", "-std=c++17", f"-arch={arch}", "-shared", "-Xcompiler=-fPIC")
    version = subprocess.check_output(["nvcc", "--version"])
    key = hashlib.sha256(SOURCE.read_bytes() + HEADERS_SHA256.encode() + CCCL_SHA256.encode()
                         + " ".join(flags).encode() + version).hexdigest()[:24]
    so = directory / f"flashinfer-decode-{key}.so"
    with (directory / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not so.exists():
            upstream = acquire_sources(directory)
            cccl = upstream / f"cccl-{CCCL_REV}"
            with TemporaryDirectory(dir=directory) as tmp:
                dest = Path(tmp) / so.name
                subprocess.run(["nvcc", *flags, f"-I{upstream / 'include'}",
                                f"-I{cccl / 'libcudacxx/include'}", f"-I{cccl / 'cub'}",
                                f"-I{cccl / 'thrust'}", str(SOURCE), "-o", str(dest)], check=True)
                os.replace(dest, so)
    lib = ctypes.CDLL(str(so))
    p, i = ctypes.c_void_p, ctypes.c_int
    lib.wf_fi_attention.argtypes = [p, p, p, p, p, i, i, i, p]
    lib.wf_fi_attention.restype = i
    return lib


class FlashInferDecode:
    """Single-stream BF16 Llama GQA executor with fixed, reusable scratch.

    Q and output are contiguous [B,32,128] or [B,4096]. K and V are
    contiguous [B,8,S,128]. S includes the current token's cache entry.
    """

    def __init__(self, batch, seq, mode="chunk", device="cuda"):
        import torch
        if not 1 <= batch <= 8 or not 1 <= seq <= 65535 * 16:
            raise ValueError("Expected B=1..8 and a positive KV length within the grid limit")
        self.batch, self.seq, self.mode = batch, seq, MODES.index(mode)
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("Expected a CUDA device")
        self.device = device if device.index is not None else torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.get_device_capability(self.device) != (9, 0):
            raise ValueError("This experiment is built for Hopper (sm_90a)")
        self.lib = build_library()
        self.chunks = (seq + 15) // 16
        floats_per_chunk = (146, 130, 0)[self.mode]
        self.work = torch.empty(batch * 32 * self.chunks * floats_per_chunk,
                                dtype=torch.float32, device=self.device)

    def run(self, q, k, v, out):
        import torch
        q_shapes = ((self.batch, 32, 128), (self.batch, 4096))
        kv_shape = (self.batch, 8, self.seq, 128)
        if q.shape not in q_shapes or out.shape not in q_shapes or k.shape != kv_shape or v.shape != kv_shape:
            raise ValueError("FlashInferDecode tensor shape mismatch")
        for t in (q, k, v, out):
            if t.device != self.device or t.dtype != torch.bfloat16 or not t.is_contiguous() or t.data_ptr() % 16:
                raise ValueError("Expected 16-byte-aligned contiguous BF16 tensors on the plan device")
        with torch.cuda.device(self.device):
            err = self.lib.wf_fi_attention(q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(),
                                           self.work.data_ptr(), self.batch, self.seq, self.mode,
                                           torch.cuda.current_stream(self.device).cuda_stream)
        if err:
            raise RuntimeError(f"FlashInfer donor launch failed with CUDA error {err}")
        return out


if __name__ == "__main__":
    print(build_library()._name)
