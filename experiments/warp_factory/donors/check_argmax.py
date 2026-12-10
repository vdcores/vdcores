"""Verify VDCores BF16 argmax ties, NaNs and scratch lifetime for all 8 rows.

python experiments/warp_factory/donors/check_argmax.py --build-only
na run python experiments/warp_factory/donors/check_argmax.py
"""
import argparse
import ctypes
import hashlib
from pathlib import Path
import subprocess

import torch

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = Path(__file__).with_suffix(".cu")
HEADER = ROOT / "include/task/argmax.cuh"


def libraries():
    source = HEADER.read_text()
    reader = "  if (threadIdx.x == 0) {\n    T block_max_val"
    assert source.count(reader) == 1
    skewed = source.replace(reader, reader.replace("    T ", "    __nanosleep(2000);\n    T "))
    barrier = "  __sync_compute_group(nThreads);\n}"
    assert skewed.count(barrier) == 1
    controls = {"native": source, "skew": skewed, "unsafe_skew": skewed.replace(barrier, "}")}
    for mode, header in controls.items():
        digest = hashlib.sha256(header.encode() + FIXTURE.read_bytes()).hexdigest()[:20]
        dest = ROOT / "build/warp_factory/donors" / f"argmax-{digest}"
        so = dest / "check.so"
        if not so.exists():
            (dest / "task").mkdir(parents=True, exist_ok=True)
            (dest / "task/argmax.cuh").write_text(header)
            subprocess.run(["nvcc", "-std=c++20", "-O3", "-use_fast_math", "-arch=sm_90a",
                            "-shared", "-Xcompiler=-fPIC", f"-I{dest}", "-Iinclude",
                            "-Iinclude/dae", "-Ibuild/generated", str(FIXTURE), "-o", str(so)],
                           cwd=ROOT, check=True)
        yield mode, so


def run(lib, stress, repeats=64):
    rows, chunks, tile = 8, 128, 1024
    # Ties in the same lane, among lanes (non-monotone shuffle order), across
    # warps and across chunks. Include real near-tie token indices 322/334/567.
    x = torch.full((rows, chunks * tile), -32.0, dtype=torch.bfloat16)
    if stress:
        for row in range(rows):
            x[row, 1022::tile] = 100 + 10 * row
    else:
        for r, ids in enumerate(([2, 256], [3, 33], [7, 65], [322, 334, 567],
                                 [4 * tile, 6 * tile], [tile + 7, 64 * tile + 1])):
            x[r, list(ids)] = 8
        x[6] = float("-inf")
        x[7, [17, 34, tile + 1]] = float("nan")
    val, idx = x.view(rows, chunks, tile).max(-1)
    expected_tokens = x.argmax(-1)
    logits = x.reshape(rows, 2, -1).transpose(0, 1).contiguous().cuda()
    pv = torch.empty((repeats, rows, chunks), dtype=torch.bfloat16, device="cuda")
    pi = torch.empty_like(pv, dtype=torch.int64)
    out = torch.empty((repeats, rows), device="cuda", dtype=torch.int64)
    f = ctypes.CDLL(str(lib)).check
    f.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    f.restype = ctypes.c_int
    err = f(logits.data_ptr(), pv.data_ptr(), pi.data_ptr(), out.data_ptr(), rows, repeats,
            torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"Argmax launch failed with CUDA error {err}")
    pv, pi, out = pv.cpu(), pi.cpu(), out.cpu()
    bad_val = (pv != val) & ~(pv.isnan() & val.isnan())
    return (int((bad_val | (pi != idx)).sum()), int((out != expected_tokens).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    compiled = list(libraries())
    if args.build_only:
        return
    torch.set_num_threads(2)
    for mode, lib in compiled:
        for stress in (False, True):
            partial_errors, token_errors = run(lib, stress)
            print(f"{mode} {'skew-rows' if stress else 'ties'} "
                  f"partial_errors={partial_errors} token_errors={token_errors}", flush=True)
            if mode == "unsafe_skew" and stress:
                assert partial_errors, "Missing-barrier control did not exercise scratch overlap"
            elif mode != "unsafe_skew":
                assert partial_errors == token_errors == 0


if __name__ == "__main__":
    main()
