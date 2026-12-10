"""Compare raw, two-plane and K-packet deliveries with identical split boundaries."""

import argparse
import hashlib
import itertools
import json
import random
import statistics
from pathlib import Path

import packed
import packed_multi
import packed_packet
import torch
from executor import DecodeProgram
from executor import build_library as actions
from packed_tune import ROLES
from safetensors import safe_open


@torch.inference_mode()
def run(args):
    torch.manual_seed(2718)
    rng = random.Random(2718)
    codec = packed.build_library()
    packet = packed_packet.build_library()
    blib = packed_multi.build_library()
    shell = DecodeProgram.__new__(DecodeProgram)
    shell.lib = actions()
    shell.device = torch.device("cuda")
    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    l2 = torch.cuda.get_device_properties(0).L2_cache_size

    def get(name):
        with safe_open(args.checkpoint / index[name], framework="pt", device="cpu") as f:
            return f.get_tensor(name).cuda()

    rows_all = []
    data = {
        "model": args.checkpoint.name,
        "gpu": torch.cuda.get_device_name(),
        "l2_bytes": l2,
        "rounds": args.rounds,
        "replays": args.replays,
        "sources": {
            f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
            for f in (
                "packed_packet.py",
                "packed_packet.cu",
                "packed_packet.cuh",
                "packed_packet_bench.py",
                "packed.cuh",
                "packed.py",
                "packed.cu",
            )
        },
        "records": rows_all,
    }
    for role in args.roles:
        dense = []
        while not dense or 0.75 * len(dense) * dense[0].nbytes < 2 * l2:
            layer = len(dense)
            mats = [
                get(n + ".weight" if role == "head" else f"model.layers.{layer}.{n}.weight")
                for n in ROLES[role]
            ]
            wt = torch.cat(mats) if len(mats) > 1 else mats[0]
            rows, cols = wt.shape
            d = torch.empty_like(wt)
            shell.call("pack", wt, d, rows, cols, 0)
            dense.append(d)
        compressed = [packed.prepare(codec, d, mode=1) for d in dense]
        for kw in args.kw:
            streams = [packed_packet.prepare(w, rows, cols, kw) for w in compressed]
            for batch in args.batches:
                x = torch.randn(batch, cols, device="cuda", dtype=torch.bfloat16)
                xb = packed_multi.pack_activation(blib, x)
                out = torch.empty(batch, rows, device="cuda", dtype=torch.bfloat16)
                residual = torch.randn_like(out) if role in ("out", "down") else None
                partial = torch.empty(
                    max(args.splits) * rows * batch, dtype=torch.float32, device="cuda"
                )
                for splits, prefetch, b_layout in itertools.product(
                    args.splits, args.prefetch, args.b_layout
                ):
                    if cols // (64 * kw) < splits:
                        continue
                    settings = (
                        out,
                        partial,
                        residual,
                        rows,
                        cols,
                        batch,
                        kw,
                        splits,
                        prefetch,
                        b_layout,
                    )
                    operand = xb if b_layout else x
                    graphs = {}
                    for mode in (0, 1, 2):
                        inputs = dense if mode == 0 else streams
                        packed_packet.project(
                            packet, mode, inputs[0], compressed[0], operand, *settings
                        )
                        if mode == 0:
                            expected = out.clone()
                        elif not torch.equal(out.view(torch.int16), expected.view(torch.int16)):
                            raise AssertionError(
                                f"weight/activation mismatch {role=} {kw=} {batch=} {splits=} {mode=}"
                            )
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            for stream, weight in zip(inputs, compressed, strict=True):
                                packed_packet.project(
                                    packet, mode, stream, weight, operand, *settings
                                )
                        for _ in range(3):
                            graph.replay()
                        graphs[mode] = graph
                    samples = {m: [] for m in graphs}
                    for _ in range(args.rounds):
                        order = list(graphs)
                        rng.shuffle(order)
                        for mode in order:
                            start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                            start.record()
                            for _ in range(args.replays):
                                graphs[mode].replay()
                            stop.record()
                            stop.synchronize()
                            samples[mode].append(
                                start.elapsed_time(stop) / (args.replays * len(dense))
                            )
                    rows_all.append(
                        {
                            "role": role,
                            "batch": batch,
                            "kw": kw,
                            "splits": splits,
                            "prefetch": prefetch,
                            "b_layout": b_layout,
                            "copies": len(dense),
                            "round_ms": samples,
                        }
                    )
                matches = [row for row in rows_all if row["role"] == role and row["batch"] == batch]
                print(
                    role,
                    batch,
                    kw,
                    [
                        round(1000 * min(statistics.median(r["round_ms"][m]) for r in matches), 2)
                        for m in (0, 1, 2)
                    ],
                    flush=True,
                )
                args.out.write_text(json.dumps(data, indent=2) + "\n")
            del streams
        del dense, compressed
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--roles", nargs="+", choices=ROLES, default=list(ROLES))
    for name, default in (
        ("kw", [2, 4, 8]),
        ("splits", [1, 2, 4, 8]),
        ("batches", [1, 8]),
        ("prefetch", [1, 2]),
        ("b-layout", [0, 1]),
    ):
        p.add_argument("--" + name, type=int, nargs="+", default=default)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--replays", type=int, default=5)
    run(p.parse_args())
