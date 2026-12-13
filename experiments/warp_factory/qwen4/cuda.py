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
    _fields_ = [
        ("p", C.c_void_p * 12),
        ("n", C.c_int),
        ("k", C.c_int),
        ("s", C.c_int),
        ("flags", C.c_int),
    ]


def actions():
    src = (HERE / "decoder.cu").read_text()
    for route in ("cta", "sm"):
        src = src.replace(
            "/* next_" + route + " */",
            prefetch("a.get(3)", 260 * 8192 * 2, 16384, 132, route=route, late=True),
        )
    return src


def substitute(src, match, replacement):
    if src.count(match) != 1:
        raise ValueError(f"Expected one device source fragment {match}")
    return src.replace(match, replacement)


def virtual_actions():
    src = substitute(actions(), "#define cta int(blockIdx.x)", "#define cta a.k")
    return substitute(
        src,
        "#define KERNEL(name) __global__ void name(Args a)",
        "#define KERNEL(name) D void run_##name(Args a)",
    )


def index_entries():
    """Materialize legal combinations of lane, row, scratch and read placements."""
    from itertools import product

    from .traffic import INDEX

    for lanes, rows, private, mode in product((4, 8, 16, 32), (1, 2, 4), (0, 1), range(len(INDEX))):
        name = f"index{lanes}" + (f"x{rows}" if rows > 1 else "")
        name += ("local" if private else "") + (INDEX[mode] if mode else "")
        args = f"{rows},{private},{mode}"
        action = f"issue_scores<{lanes},true,{args}>(a);"
        if rows == 1:
            action = f"if(a.n) {action} else issue_scores<{lanes},false,{args}>(a);"
        yield f"KERNEL({name}){{{action}}}"


def index_actions():
    """Keep standalone and cross-position lowering on the same set of entries."""
    return (HERE / "index.cuh").read_text() + "\n" + "\n".join(index_entries()) + "\n"


def build(index=False):
    src = actions()
    if index:
        src = substitute(
            src,
            "#define KERNEL(name) __global__ void name(Args a)",
            "#define KERNEL(name) __device__ void name(Args a)",
        )
        src = "#include <cuda/atomic>\n" + src.replace("KERNEL(", "NATIVE(")
        src += "\n#define KERNEL(name) __global__ void name(Args a)\n" + index_actions()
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
    return compile_cuda(src), names


def compile_cuda(src):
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
    return path


class InfeasiblePlacement(ValueError):
    """The driver reports that no CTA can be resident on this device."""


class Library:
    def __init__(self, index=False):
        path, self.names = build(index)
        self.version = path.stem
        self.fn = C.CDLL(str(path)).launch
        self.fn.argtypes = [
            C.c_int,
            C.c_int,
            C.c_int,
            C.POINTER(Args),
            C.c_void_p,
            C.POINTER(C.c_int),
        ]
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


def flow_version():
    """Fingerprint the extra code paths that are outside the native library."""
    parent = HERE.parent
    files = [
        HERE / name
        for name in (
            "decoder.cu",
            "flow.py",
            "flow.cuh",
            "tiles.py",
            "ready.py",
            "runtime.py",
            "cuda.py",
            "packets.py",
            "window.py",
            "window.cuh",
            "launch.cuh",
            "index.cuh",
            "carry.cuh",
            "span.py",
            "span.cuh",
            "replica.py",
            "replica.cuh",
            "axes.cuh",
            "axes.py",
            "tiling.py",
            "movement.py",
            "registers.py",
            "traffic.py",
            "stripe.py",
            "teams.py",
            "stripe.cuh",
            "program.py",
        )
    ]
    files.extend(
        [
            parent / "inst_sm.py",
            parent / "llama/packed.cuh",
            parent / "llama/packed_packet.cuh",
        ]
    )
    files.append(parent / "llama/packed_packet.cu")
    return hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest()
