"""Compare exact 11-bit sparse high-byte repairs to an exact 12-bit lane packet."""

import argparse
import ctypes
import hashlib
import json
import random
import statistics
from pathlib import Path

import packed
import packed_packet
import torch
from executor import DecodeProgram, build_library
from packed_tune import ROLES
from safetensors import safe_open


def library():
    lib = packed.load_library("packed_sparse")
    p, i = ctypes.c_void_p, ctypes.c_int
    for name, signature in {
        "encode": [p] * 5 + [i] * 3 + [p],
        "dot": [p] * 6 + [i] * 5 + [p],
        "check": [p] * 6 + [i] * 3 + [p],
    }.items():
        entry = getattr(lib, "wf_sparse_" + name)
        entry.argtypes = signature
        entry.restype = i
    return lib


def prepare(lib, dense, base):
    rows, cols = dense.shape
    dev = dense.device
    meta = torch.empty((dense.numel() // 256, 4), dtype=torch.int32, device=dev)
    packed._call(
        lib.wf_sparse_encode, dev, dense, None, meta, None, None, rows, cols, base
    )
    counts = meta[:, 2:4].contiguous()
    ends = counts.cumsum(0, dtype=torch.int32)
    nums = ends[-1].tolist()
    meta[:, 2:4] = ends - counts
    fixes = torch.empty(nums[0], dtype=torch.int16, device=dev)
    large = torch.empty((nums[1], 2), dtype=torch.int32, device=dev)
    data = torch.empty((dense.numel() // 1024, 352), dtype=torch.int32, device=dev)
    packed._call(
        lib.wf_sparse_encode, dev, dense, data, meta, fixes, large, rows, cols, base
    )
    bad = torch.zeros(1, device=dev, dtype=torch.int32)
    packed._call(
        lib.wf_sparse_check, dev, dense, data, meta, fixes, large, bad, rows, cols, base
    )
    if int(bad.item()):
        raise ValueError("Exact 11-bit reconstruction differs from original MMA words")
    return data, meta, fixes, large


def measure_batch(
    args, rng, result, role, dense, clipped, packet, exact, base, b, plib, lib
):
    rows, cols = dense.shape
    device = dense.device
    x = torch.randn((b, cols), device=device, dtype=torch.bfloat16)
    y = torch.empty((b, rows), device=device, dtype=torch.bfloat16)
    empty = torch.empty(0, device=device)

    def launch(mode):
        if mode in ("raw", "remapped_raw"):
            raw = dense if mode == "raw" else clipped
            packed_packet.project(
                plib,
                0,
                raw,
                packet,
                x,
                y,
                empty,
                None,
                rows,
                cols,
                b,
                8,
                1,
                2,
                False,
            )
        elif mode == "lane12":
            packed_packet.run(plib, packet, x, y, empty, None, rows, cols, b, 1)
        else:
            packed._call(
                lib.wf_sparse_dot,
                device,
                *exact,
                x,
                y,
                rows,
                cols,
                b,
                base,
                int(mode == "sparse11"),
            )

    graphs = {}
    launch("raw")
    expected = y.clone()
    launch("remapped_raw")
    remapped = y.clone()
    for mode in ("raw", "lane12", "sparse11", "common11_only"):
        launch(mode)
        if not torch.equal(
            y.view(torch.int16),
            (remapped if mode == "common11_only" else expected).view(torch.int16),
        ):
            raise ValueError(f"Projection mismatch {role=} {b=} {mode=}")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch(mode)
        for _ in range(3):
            graph.replay()
        graphs[mode] = graph
    samples = {m: [] for m in graphs}
    for _ in range(args.rounds):
        order = list(graphs)
        rng.shuffle(order)
        for m in order:
            a, z = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(args.replays):
                graphs[m].replay()
            z.record()
            z.synchronize()
            samples[m].append(a.elapsed_time(z) * 1000 / args.replays)
    print(
        role,
        b,
        {m: round(statistics.median(v), 2) for m, v in samples.items()},
        flush=True,
    )
    result["records"].append(
        {
            "role": role,
            "batch": b,
            "base": base,
            "dense_bytes": dense.nbytes,
            "sparse11_bytes": sum(t.nbytes for t in exact),
            "lane12_bytes": packet.nbytes,
            "dirty_lanes": exact[2].numel(),
            "overflow_lanes": exact[3].shape[0],
            "round_us": samples,
        }
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--roles", nargs="+", default=["gateup", "down", "head"])
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--replays", type=int, default=8)
    args = parser.parse_args()
    lib, plib, clib = library(), packed_packet.build_library(), packed.build_library()
    shell = DecodeProgram.__new__(DecodeProgram)
    shell.lib, shell.device = build_library(), torch.device("cuda")
    device = shell.device
    rng = random.Random(593)
    torch.manual_seed(593)
    index = json.loads((args.model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    allbits = (
        torch.arange(65536, dtype=torch.int32, device=device)
        .short()
        .view(torch.bfloat16)
    )
    prepare(lib, allbits.view(64, 1024), 57)
    result = {
        "model": args.model.name,
        "gpu": torch.cuda.get_device_name(),
        "l2_bytes": torch.cuda.get_device_properties(0).L2_cache_size,
        "timing": "CUDA graph over each independently HBM-sized actual matrix. Three graph warmups, shuffled mode order within each round, CUDA events divided by repetitions. All exact modes compare words and outputs with matched dense; common-only uses remapped real weights and compares with their own dense control.",
        "rounds": args.rounds,
        "replays": args.replays,
        "all_65536_patterns": True,
        "source_sha256": {
            p: hashlib.sha256(Path(__file__).with_name(p).read_bytes()).hexdigest()
            for p in [
                "packed_sparse.cu",
                "packed_sparse_bench.py",
                "packed_packet.cu",
                "packed_packet.cuh",
                "packed.cuh",
            ]
        },
        "records": [],
    }
    bases = {"gateup": 57, "down": 57, "head": 58}
    for role in args.roles:
        weights = []
        for part in ROLES[role]:
            name = (
                part + ".weight" if role == "head" else f"model.layers.0.{part}.weight"
            )
            with safe_open(args.model / index[name], framework="pt", device="cpu") as f:
                weights.append(f.get_tensor(name).cuda())
        w = torch.cat(weights) if len(weights) > 1 else weights[0]
        rows, cols = w.shape
        dense = torch.empty_like(w)
        shell.call("pack", w, dense, rows, cols, 0)
        base = bases[role]
        exact = prepare(lib, dense, base)
        packet = packed_packet.prepare_from_dense(clib, dense, 8, lane_repair=True)
        # The unchecked delivery is a speed upper bound on repair-free weights;
        # verify it against its own dense source with identical low byte and sign.
        clipped = torch.empty_like(dense)
        for start in range(0, rows, 256):
            u = dense[start : start + 256].view(torch.int16).int()
            clipped[start : start + 256].view(torch.int16).copy_(
                (u & 0x80FF) | ((base + (((u >> 8) - base) & 3)) << 8)
            )
        for b in (1, 8):
            measure_batch(
                args,
                rng,
                result,
                role,
                dense,
                clipped,
                packet,
                exact,
                base,
                b,
                plib,
                lib,
            )
        del dense, clipped, weights, packet, exact
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
