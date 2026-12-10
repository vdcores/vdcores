"""Match compressed multi-tile MMA against a single-tile numerical reference."""

import argparse
import hashlib
import itertools
import json
import statistics
from pathlib import Path

import packed
import packed_multi
import torch
from executor import DecodeProgram
from executor import build_library as actions
from packed_tune import ROLES
from safetensors import safe_open


def graph_samples(graph, args, copies):
    for _ in range(3):
        graph.replay()
    samples = []
    for _ in range(args.rounds):
        begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        begin.record()
        for _ in range(args.replays):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end) / (args.replays * copies))
    return samples


@torch.inference_mode()
def run(args):
    torch.manual_seed(932)
    multi, codec = packed_multi.build_library(), packed.build_library()
    shell = DecodeProgram.__new__(DecodeProgram)
    shell.lib = actions()
    shell.device = torch.device("cuda")
    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())["weight_map"]

    def read(name):
        with safe_open(args.checkpoint / index[name], framework="pt", device="cpu") as f:
            return f.get_tensor(name).cuda()

    device = torch.cuda.get_device_properties(0)
    records = []
    data = {
        "model": args.checkpoint.name,
        "gpu": device.name,
        "l2_bytes": device.L2_cache_size,
        "replays": args.replays,
        "rounds": args.rounds,
        "sources": {
            f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
            for f in (
                "packed_multi.cu",
                "packed_multi.py",
                "packed_multi_bench.py",
                "packed.cu",
                "packed.cuh",
                "actions.cu",
            )
        },
        "records": records,
    }
    for role in args.roles:
        weights = []
        while not weights or 0.75 * len(weights) * weights[0].nbytes < 2 * device.L2_cache_size:
            layer = len(weights)
            mats = [
                read(n + ".weight" if role == "head" else f"model.layers.{layer}.{n}.weight")
                for n in ROLES[role]
            ]
            raw = torch.cat(mats) if len(mats) > 1 else mats[0]
            rows, cols = raw.shape
            w = torch.empty_like(raw)
            shell.call("pack", raw, w, rows, cols, 0)
            weights.append(w)
        for m, stripe in itertools.product(args.m, args.stripe):
            if m == 1 and stripe != 1:
                continue
            stored = [packed_multi.prepare(codec, w, m, stripe) for w in weights]
            for batch in args.batches:
                x = torch.randn(batch, cols, device="cuda", dtype=torch.bfloat16)
                out = torch.empty(batch, rows, device="cuda", dtype=torch.bfloat16)
                part = torch.empty(
                    max(args.splits) * rows * batch, device="cuda", dtype=torch.float32
                )
                residual = torch.randn_like(out) if role in ("out", "down") else None
                packed_x = packed_multi.pack_activation(multi, x)
                for kw, splits, preload, b_layout in itertools.product(
                    args.kw, args.splits, args.preload, args.activation
                ):
                    args_ = (
                        x if b_layout == "row" else packed_x,
                        out,
                        part,
                        residual,
                        rows,
                        cols,
                        batch,
                        m,
                        kw,
                        splits,
                        preload,
                        stripe,
                        b_layout != "row",
                    )
                    # The dense, single-M control has the identical per-warp K sequence, MMA,
                    # warp-reduction order and BF16 epilogue, including KW=1 and KW=2.
                    packed.project(
                        codec, weights[0], x, out, part, residual, rows, cols, batch, kw, splits, 1
                    )
                    expected = out.clone()
                    packed_multi.project(multi, stored[0], *args_)
                    if not torch.equal(expected.view(torch.short), out.view(torch.short)):
                        raise RuntimeError(
                            f"fragment mismatch {role=} {m=} {kw=} {splits=} {preload=}"
                        )
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        for w in stored:
                            if b_layout == "stage":
                                packed_multi.pack_activation(multi, x, packed_x)
                            packed_multi.project(multi, w, *args_)
                    samples = graph_samples(g, args, len(stored))
                    dense_samples = []
                    if m == 1 and stripe == 1 and preload == 1 and b_layout == "row":
                        dense_graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(dense_graph):
                            for w in weights:
                                packed.project(
                                    codec,
                                    w,
                                    x,
                                    out,
                                    part,
                                    residual,
                                    rows,
                                    cols,
                                    batch,
                                    kw,
                                    splits,
                                    1,
                                )
                        dense_samples = graph_samples(dense_graph, args, len(weights))
                    records.append(
                        {
                            "role": role,
                            "batch": batch,
                            "m": m,
                            "kw": kw,
                            "splits": splits,
                            "preload": preload,
                            "stripe": stripe,
                            "activation": b_layout,
                            "copies": len(stored),
                            "encoded_bytes": stored[0].nbytes,
                            "sample_ms": samples,
                            "dense_control_ms": dense_samples,
                            "median_ms": statistics.median(samples),
                        }
                    )
                best = min(
                    (r for r in records if r["role"] == role and r["batch"] == batch),
                    key=lambda r: r["median_ms"],
                )
                print(
                    "best",
                    role,
                    batch,
                    {k: best[k] for k in ["m", "kw", "splits", "preload", "stripe", "median_ms"]},
                    flush=True,
                )
                args.output.write_text(json.dumps(data, indent=2) + "\n")
            del stored
        del weights
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--activation", choices=["row", "mma", "stage"], nargs="+", default=["row"])
    p.add_argument("--roles", choices=ROLES, nargs="+", default=["gateup", "down"])
    for name, default in (
        ("m", [1, 2, 4]),
        ("kw", [1, 2, 4, 8]),
        ("batches", [1, 8]),
        ("preload", [1, 2]),
        ("stripe", [1, 8]),
        ("splits", [1, 2, 4, 8, 16]),
    ):
        p.add_argument("--" + name, type=int, nargs="+", default=default)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--replays", type=int, default=5)
    run(p.parse_args())
