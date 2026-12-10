"""Compile the byte-exact upstream RMSNorm kernel AND original host dispatch."""
from functools import lru_cache
import ctypes
import fcntl
import hashlib
import os
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path
if __package__:
    from .lower import ROOT,acquire_sources,CCCL_REV
else:
    from lower import ROOT,acquire_sources,CCCL_REV
from flashinfer_norm import NORM_SHA256
from flashinfer_decode import FI_REV,fetch

@lru_cache(maxsize=1)
def production_norm():
    dep=ROOT/"build/warp_factory/donors"
    dep.mkdir(parents=True,exist_ok=True)
    with (dep/"build.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        src=acquire_sources(dep)
        h=src/"include/flashinfer/norm.cuh"
        if not h.exists():
            with TemporaryDirectory(dir=dep) as tmp:
                tmpfile=Path(tmp)/"norm.cuh"
                fetch(f"https://raw.githubusercontent.com/flashinfer-ai/flashinfer/{FI_REV}/include/flashinfer/norm.cuh",tmpfile)
                if hashlib.sha256(tmpfile.read_bytes()).hexdigest()!=NORM_SHA256:
                    raise RuntimeError("FlashInfer RMSNorm download digest mismatch")
                os.replace(tmpfile,h)
        raw=h.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=NORM_SHA256:
            raise RuntimeError("FlashInfer RMSNorm source digest mismatch")
    first=raw.index(b"template <uint32_t VEC_SIZE, typename T>\n__global__ void RMSNormKernel(")
    stop=raw.index(b"template <uint32_t VEC_SIZE, typename T, typename O>",first)
    cu=(raw[:raw.index(b"*/")+2]+b'\n#include <algorithm>\n#include <numeric>\n#include <flashinfer/utils.cuh>\n'
        b'#include <flashinfer/math.cuh>\n#include <flashinfer/vec_dtypes.cuh>\nnamespace flashinfer::norm {\n'+raw[first:stop]+
        b'\n}\nextern "C" int original(__nv_bfloat16* x,__nv_bfloat16* w,__nv_bfloat16* y,int b,int h,float eps,cudaStream_t stream) {'
        b'return flashinfer::norm::RMSNorm(x,w,y,b,h,h,h,eps,false,stream);}\n')
    key=hashlib.sha256(cu+subprocess.check_output(["nvcc","--version"])).hexdigest()[:24]
    root=ROOT/"build/warp_factory/inst-donors"
    root.mkdir(parents=True,exist_ok=True)
    so=root/f"original-{key}.so"
    with so.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not so.exists():
            c=so.with_suffix(".cu")
            c.write_bytes(cu)
            includes=[src/"include",*(src/f"cccl-{CCCL_REV}"/p for p in ("libcudacxx/include","cub","thrust"))]
            with TemporaryDirectory(dir=root) as tmp:
                dest=Path(tmp)/so.name
                subprocess.run(["nvcc","-std=c++17","-O3","-arch=sm_90a","-shared","-Xcompiler=-fPIC",
                                *[f"-I{p}" for p in includes],str(c),"-o",str(dest)],check=True)
                os.replace(dest,so)
    lib=ctypes.CDLL(str(so))
    lib.original.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*2+[ctypes.c_float,ctypes.c_void_p]
    lib.original.restype=ctypes.c_int
    return lib
