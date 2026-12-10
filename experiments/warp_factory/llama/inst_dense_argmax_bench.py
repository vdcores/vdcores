"""Measure immediate argmax pair publication from the retiring vocabulary projection."""

import argparse
import gzip
import hashlib
import json
import statistics
import sys
from dataclasses import asdict, replace
from pathlib import Path

import inst_dense
import packed
import packed_packet
import torch
from executor import DecodeProgram, build_library
from inst_dense_bench import get_matrix, timing
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import inst_misc


def macro(kind, width, chunk, a, b):
    ops = {"argmax_tiles": inst_misc.TILES, "argmax_merge": ("argmax.merge",)}[kind]
    return {
        "kind": kind,
        "insts": [{"op": op} for op in ops],
        "inputs": [a],
        "outputs": [b],
        "attrs": {"width": width, "chunk": chunk},
        "id": kind + str(chunk),
    }


def pairs_python(logits, width):
    # First-index/NaN ties and signed-zero normalization from logical BF16 bits.
    code = logits.view(torch.int16).to(torch.int32) & 65535
    code = torch.where((code & 32767) == 0, 0, code)
    order = torch.where(
        (code & 32767) > 32640, 65535, code ^ torch.where(code >= 32768, 65535, 32768)
    )
    ids = torch.arange(logits.shape[1], device=logits.device, dtype=torch.int64)
    rank = (order.long() << 32) | (0xFFFFFFFF - ids)
    rank[:, width:] = 0
    return rank.view(len(logits), -1, 16).amax(-1)


def check_case(shell, codec, src, x, logical_width, specs, lib, actual):
    rows, cols = src.shape
    b = x.shape[0]
    dev = x.device
    lane = torch.empty_like(src)
    shell.call("pack", src, lane, rows, cols, 0)
    weights = {}
    for s in specs:
        w = s.warps
        if w not in weights:
            base = packed_packet.prepare_from_dense(
                codec, lane, min(w, 8), lane_repair=True
            )
            weights[w] = inst_dense.prepare_weight(base, s)
    tiles = macro("argmax_tiles", logical_width, 1024, "logits", "chunks")
    merge = macro("argmax_merge", logical_width, 1024, "chunks", "ids")
    # Dense tiles can include the padded tail; the merge reads its physical pair count.
    merged = macro("argmax_merge", rows, 16, "pairs", "ids")
    misc = inst_misc.Library([tiles, merge, merged], b)
    buffers = {
        "logits": torch.empty((b, rows), device=dev, dtype=torch.bfloat16),
        "chunks": torch.empty(
            (b, (logical_width + 1023) // 1024), device=dev, dtype=torch.int64
        ),
        "pairs": torch.empty((b, rows // 16), device=dev, dtype=torch.int64),
        "ids": torch.empty(b, device=dev, dtype=torch.int64),
    }
    graphs = {}
    results = []
    for s in specs:
        w = weights[s.warps]
        lib.project(
            s,
            w,
            x,
            buffers["logits"],
            pairs=buffers["pairs"] if s.argmax_pairs else None,
        )
        if not s.argmax_pairs:
            control = buffers["logits"].clone()
            ids = control[:, :logical_width].argmax(-1)
        else:
            if not torch.equal(
                control.view(torch.int16), buffers["logits"].view(torch.int16)
            ):
                raise ValueError("Fused head changed logits")
            if not torch.equal(buffers["pairs"], pairs_python(control, logical_width)):
                raise ValueError("Wrong order/index pair per 16-row tile")
        for kind in (
            ["dense+argmax", "dense"]
            if not s.argmax_pairs
            else ["paired+merge", "paired"]
        ):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                stream = torch.cuda.current_stream(dev).cuda_stream
                lib.project(
                    s,
                    w,
                    x,
                    buffers["logits"],
                    pairs=buffers["pairs"] if s.argmax_pairs else None,
                )
                if kind == "dense+argmax":
                    # Non-padded production geometry. For the explicit tail case
                    # the per-tile pair and merged token are checked independently.
                    if logical_width == rows:
                        misc.run(tiles, buffers, stream)
                        misc.run(merge, buffers, stream)
                elif kind == "paired+merge":
                    misc.run(merged, buffers, stream)
            buffers["ids"].fill_(-1)
            for _ in range(3):
                graph.replay()
            if (
                kind == "paired+merge"
                or kind == "dense+argmax"
                and logical_width == rows
            ) and not torch.equal(buffers["ids"], ids):
                raise ValueError("Greedy token mismatch")
            graphs[kind] = graph
    if actual:
        samples = timing(graphs, 1, 7, 8, 2039)
        results = {
            "batch": b,
            "rows": rows,
            "cols": cols,
            "spec": asdict(specs[0]),
            "round_us": samples,
            "median_us": {k: statistics.median(v) for k, v in samples.items()},
            "exact": True,
        }
    return results


@torch.inference_mode()
def run(args):
    torch.manual_seed(381)
    codec = packed.build_library()
    shell = DecodeProgram.__new__(DecodeProgram)
    shell.lib = build_library()
    shell.device = torch.device("cuda")
    tests = [inst_dense.DenseSpec(144, 512, 3, role="projection", warps=4, depth=4)]
    config = json.loads((args.model / "config.json").read_text())
    cols = config["hidden_size"]
    rows = config["vocab_size"]
    for b in (1, 8):
        tests.append(
            inst_dense.DenseSpec(
                rows,
                cols,
                b,
                role="head",
                warps=16 if b == 1 else 8,
                depth=4,
                weight_layout="k-major",
            )
        )
    variants = [
        [s, replace(s, argmax_pairs=True, argmax_width=137 if k == 0 else 0)]
        for k, s in enumerate(tests)
    ]
    lib = inst_dense.compile_many([s for v in variants for s in v])
    if args.compile_only:
        return
    z = torch.zeros((144, 512), device="cuda", dtype=torch.bfloat16)
    x = torch.zeros((3, 512), device="cuda", dtype=torch.bfloat16)
    x[:, 0] = 1
    for scenario in ("ties", "nan", "signed_zero", "infinity"):
        if scenario == "ties":
            z[:, 0] = -2
            z[15, 0] = z[120, 0] = 5
            z[143, 0] = 32
        elif scenario == "nan":
            z[7, 0] = z[33, 0] = float("nan")
        elif scenario == "signed_zero":
            z.zero_()
            z[1, 0] = -0.0
            z[143, 0] = 99
        else:
            z.zero_()
            z[:, 0] = -float("inf")
        check_case(shell, codec, z, x, 137, variants[0], lib, False)
    index_file = args.model / "model.safetensors.index.json"
    if index_file.exists():
        index = json.loads(index_file.read_text())["weight_map"]
    else:
        with safe_open(
            args.model / "model.safetensors", framework="pt", device="cpu"
        ) as f:
            index = dict.fromkeys(f.keys(), "model.safetensors")
    head = get_matrix(args.model, index, "head", 0)
    records = []
    for ss in variants[1:]:
        b = ss[0].batch
        x = torch.randn((b, cols), dtype=torch.bfloat16, device="cuda")
        records.append(check_case(shell, codec, head, x, rows, ss, lib, True))
        print(b, records[-1]["median_us"], flush=True)
    data = {
        "revision": args.model.name,
        "device": torch.cuda.get_device_name(),
        "records": records,
        "library": lib.manifest,
        "bench_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "special_cases": [
            "ties across tiles",
            "NaN first index",
            "signed zeros",
            "negative infinity",
            "137 valid of 144 physical rows",
        ],
        "timing": "Same real full vocabulary weight and exact BF16 logits. CUDA graphs, three warmups, seven shuffled mode rounds of eight replays; 16-row pairs checked independently against BF16 ordering in every shard.",
    }
    with gzip.open(args.out, "wt") as f:
        json.dump(data, f, separators=(",", ":"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--compile-only", action="store_true")
    run(parser.parse_args())
