"""Compile a library of H100 instruction bodies and bind graph-stable operands."""

import ctypes as C
import hashlib
import os
import re
import subprocess
import tempfile
from pathlib import Path

from inst_sm import prefetch

HERE = Path(__file__).resolve().parent


class Args(C.Structure):
    _fields_ = [("p", C.c_void_p * 12), ("n", C.c_int), ("k", C.c_int), ("s", C.c_int), ("flags", C.c_int)]


def build():
    src = (HERE / "decoder.cu").read_text()
    for route in ("cta", "sm"):
        src = src.replace(
            "/* next_" + route + " */",
            prefetch("a.get(3)", 260 * 8192 * 2, 16384, 132, route=route, late=True),
        )
    names = re.findall(r"^KERNEL\((\w+)\)", src, re.M)
    src += (
        """
extern "C" int launch(int id,int grid,int threads,Args* args,cudaStream_t stream,int* res){
    const void* fn=nullptr;
    switch(id){
    """
        + "\n".join(f"case {i}:fn=(const void*){name};break;" for i, name in enumerate(names))
        + """
    default:return 1;}
    if(res){
        cudaFuncAttributes info{};
        auto rc=cudaFuncGetAttributes(&info,fn);
        if(rc!=cudaSuccess)return rc;
        res[0]=info.numRegs;res[1]=info.sharedSizeBytes;res[2]=info.localSizeBytes;
        return cudaOccupancyMaxActiveBlocksPerMultiprocessor(res+3,fn,threads,0);
    }
    void* params[]={args};
    cudaLaunchConfig_t cfg{};
    cfg.gridDim=dim3(grid);cfg.blockDim=dim3(threads);cfg.stream=stream;
    cudaLaunchAttribute attr{};
    if(args->flags&1){
        attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed=1;
        cfg.attrs=&attr;cfg.numAttrs=1;
    }
    return cudaLaunchKernelExC(&cfg,fn,params);
}
"""
    )
    flags = [
        "nvcc",
        "-O3",
        "-std=c++17",
        "-arch=sm_90a",
        "-shared",
        "-Xcompiler",
        "-fPIC",
        "-lineinfo",
        "--threads",
        "4",
    ]
    key = hashlib.sha256(
        src.encode() + repr(flags).encode() + subprocess.check_output(["nvcc", "--version"])
    ).hexdigest()
    path = HERE.parents[2] / "build/warp_factory/qwen4" / (key + ".so")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=path.parent) as d:
            code = Path(d) / "decoder.cu"
            code.write_text(src)
            subprocess.run([*flags, str(code), "-o", d + "/actions.so"], check=True)
            os.replace(d + "/actions.so", path)
    return path, names


class InfeasiblePlacement(ValueError):
    """The driver reports that no CTA can be resident on this device."""


class Library:
    def __init__(self):
        path, self.names = build()
        self.version = path.stem
        self.fn = C.CDLL(str(path)).launch
        self.fn.argtypes = [C.c_int, C.c_int, C.c_int, C.POINTER(Args), C.c_void_p, C.POINTER(C.c_int)]
        self.resources = {}

    def bind(self, name, grid, threads, *tensors, n=0, k=0, s=0, flags=0):
        assert grid > 0 and 0 < threads <= 1024 and all(t.is_cuda and t.is_contiguous() for t in tensors)
        args = Args((C.c_void_p * 12)(*(t.data_ptr() for t in tensors)), n, k, s, flags)
        entry = (self.names.index(name), grid, threads, C.byref(args))
        key = f"{name}/{threads}"
        if key not in self.resources:
            values = (C.c_int * 4)()
            rc = self.fn(*entry, None, values)
            if rc:
                raise RuntimeError(f"invalid launch {key}: {rc}")
            self.resources[key] = dict(zip(("registers", "shared", "local", "active"), values, strict=True))
        if not self.resources[key]["active"]:
            raise InfeasiblePlacement(f"{key} exceeds residency limits {self.resources[key]}")

        def invoke(stream):
            rc = self.fn(*entry, stream, None)
            if rc:
                raise RuntimeError(f"CUDA {rc} in {key}")

        return invoke


if __name__ == "__main__":
    print(build())
