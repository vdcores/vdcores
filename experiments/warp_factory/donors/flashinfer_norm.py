"""Build the unmodified FlashInfer RMSNormKernel from its pinned production header."""
import ctypes
import fcntl
import hashlib
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0,str(Path(__file__).resolve().parent))
from flashinfer_decode import CCCL_REV, CCCL_SHA256, FI_REV, HEADERS_SHA256, ROOT, acquire_sources, fetch

NORM_SHA256 = "23937a80630acf2b4f66999dd90685e250c45583023f7539be017cfcc9d4949b"
SOURCE = Path(__file__).with_name("flashinfer_norm.cu")


@lru_cache(maxsize=1)
def build_library():
    directory = ROOT / "build" / "warp_factory" / "donors"
    directory.mkdir(parents=True, exist_ok=True)
    flags = ("-O3","-std=c++17","-arch=sm_90a","-shared","-Xcompiler=-fPIC")
    compiler = subprocess.check_output(["nvcc","--version"])
    key = hashlib.sha256(SOURCE.read_bytes()+Path(__file__).read_bytes()+compiler+
                         (NORM_SHA256+HEADERS_SHA256+CCCL_SHA256+" ".join(flags)).encode()).hexdigest()[:24]
    so = directory / f"flashinfer-norm-{key}.so"
    with (directory / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not so.exists():
            upstream = acquire_sources(directory)
            cccl = upstream / f"cccl-{CCCL_REV}"
            with TemporaryDirectory(dir=directory) as tmp:
                header = upstream / "include/flashinfer/norm.cuh"
                if not header.exists():
                    staging = Path(tmp) / "norm.cuh"
                    fetch(f"https://raw.githubusercontent.com/flashinfer-ai/flashinfer/{FI_REV}/include/flashinfer/norm.cuh",staging)
                    if hashlib.sha256(staging.read_bytes()).hexdigest() != NORM_SHA256:
                        raise RuntimeError("Upstream RMSNorm header checksum mismatch")
                    os.replace(staging,header)
                raw = header.read_bytes()
                if hashlib.sha256(raw).hexdigest() != NORM_SHA256:
                    raise RuntimeError("Cached RMSNorm header checksum mismatch")
                first = raw.index(b"template <uint32_t VEC_SIZE, typename T>\n__global__ void RMSNormKernel(")
                last = raw.index(b"template <typename T>\ncudaError_t RMSNorm(",first)
                license_end = raw.index(b"*/")+2
                (Path(tmp)/"rms_norm_upstream.inc").write_bytes(raw[:license_end]+b"\n"+raw[first:last])
                dest = Path(tmp)/so.name
                subprocess.run(["nvcc",*flags,f"-I{tmp}",f"-I{upstream/'include'}",
                                f"-I{cccl/'libcudacxx/include'}",f"-I{cccl/'cub'}",
                                f"-I{cccl/'thrust'}",str(SOURCE),"-o",str(dest)],check=True)
                os.replace(dest,so)
    lib = ctypes.CDLL(str(so))
    p, i = ctypes.c_void_p, ctypes.c_int
    lib.wf_fi_norm.argtypes = [p,p,p,i,ctypes.c_float,i,p]
    lib.wf_fi_norm.restype = i
    return lib


class FlashInferNorm:
    def __init__(self, threads, device="cuda"):
        import torch
        self.device = torch.device(device)
        if self.device.type != "cuda" or threads not in (256,512):
            raise ValueError("Expected a CUDA device and 256 or 512 threads")
        if self.device.index is None:
            self.device = torch.device("cuda",torch.cuda.current_device())
        if torch.cuda.get_device_capability(self.device) != (9,0):
            raise ValueError("This experimental library targets SM90a")
        self.threads = threads
        self.lib = build_library()

    def run(self, x, w, out, eps, *, trigger=False):
        import torch
        if (x.ndim!=2 or not 1<=x.shape[0]<=8 or x.shape[1]!=4096
                or w.shape!=(4096,) or out.shape!=x.shape):
            raise ValueError("Expected [B,4096] input/output and a [4096] weight")
        for t in (x,w,out):
            if t.dtype!=torch.bfloat16 or t.device!=self.device or not t.is_contiguous() or t.data_ptr()%16:
                raise ValueError("Expected aligned contiguous BF16 tensors on the plan device")
        # The native SM90 body always waits for its predecessor and triggers
        # dependent work after output stores. The consumer controls the PDL edge.
        with torch.cuda.device(self.device):
            rc = self.lib.wf_fi_norm(x.data_ptr(),w.data_ptr(),out.data_ptr(),x.shape[0],eps,self.threads,
                                     torch.cuda.current_stream(self.device).cuda_stream)
        if rc:
            raise RuntimeError(f"FlashInfer RMSNorm returned CUDA error {rc}")
        return out


if __name__ == "__main__":
    print(build_library()._name)
