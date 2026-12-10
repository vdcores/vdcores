"""Time paired compressed and raw BF16 MMA delivery on actual checkpoint matrices."""

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

import torch
from executor import build_library as action_library
from packed import build_library, decode, prepare, project
from safetensors import safe_open


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--replays", type=int, default=8)
    parser.add_argument("--matrices", nargs="+", default=["gate", "down", "head"])
    args = parser.parse_args()
    if args.rounds < 1 or args.replays < 1:
        parser.error("rounds and replays must be positive")
    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    names = {
        "gate": "model.layers.0.mlp.gate_proj.weight",
        "down": "model.layers.0.mlp.down_proj.weight",
        "head": "lm_head.weight",
    }
    torch.manual_seed(833)
    lib, act = build_library(), action_library()
    # Check the codec on all bit patterns plus a fully compact and partly exceptional group.
    all_bits = torch.arange(65536, dtype=torch.int32, device="cuda").short().view(torch.bfloat16)
    positive = torch.arange(0x3600, 0x3E00, dtype=torch.int16, device="cuda")
    compact = torch.cat((positive, positive.bitwise_or(-0x8000))).view(torch.bfloat16)
    words = torch.cat((compact, compact, all_bits)).contiguous()
    words[:1] = -float("inf")
    special = prepare(lib, words)
    decoded = torch.empty_like(words)
    decode(lib, special, decoded)
    torch.testing.assert_close(words.view(torch.int16), decoded.view(torch.int16), rtol=0, atol=0)
    rng = random.Random(1932)
    records = []
    outputs = {
        "device": torch.cuda.get_device_name(),
        "codec_special_values": "65536 BF16 patterns plus compact and mixed exceptions passed",
        "records": records,
    }
    for kind in args.matrices:
        name = names[kind]
        with safe_open(args.checkpoint / index[name], framework="pt", device="cpu") as file:
            matrix = file.get_tensor(name).cuda()
        rows, cols = matrix.shape
        # These matrices exceed L2 even in the 12-bit format. Replay one graph per backend.
        dense = torch.empty_like(matrix)
        err = act.wf_pack(
            matrix.data_ptr(),
            dense.data_ptr(),
            rows,
            cols,
            0,
            torch.cuda.current_stream().cuda_stream,
        )
        if err:
            raise RuntimeError(f"wf_pack failed with CUDA error {err}")
        del matrix
        codec = prepare(lib, dense)
        decoded = torch.empty_like(dense)
        decode(lib, codec, decoded)
        if not torch.equal(dense.view(torch.int16), decoded.view(torch.int16)):
            raise RuntimeError(f"BF16 word mismatch: {name}")
        del decoded
        print(
            kind,
            "compressed/dense",
            codec.nbytes / dense.nbytes,
            "fallback",
            codec.fallback.shape[0] / codec.exceptions.numel(),
            flush=True,
        )
        for b in (1, 8):
            x = torch.randn((b, cols), device="cuda", dtype=torch.bfloat16)
            residual = torch.randn((b, rows), device="cuda", dtype=torch.bfloat16)
            out = torch.empty_like(residual)
            partial = torch.empty((8, b, rows), device="cuda", dtype=torch.float32)
            for warps in (4, 8):
                for splits in (1, 2, 4, 8):
                    for stages in (1, 4):
                        plans = [(dense, "dense"), (codec, "packed")]
                        graphs = {}
                        for w, tag in plans:
                            graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph):
                                project(
                                    lib,
                                    w,
                                    x,
                                    out,
                                    partial,
                                    residual,
                                    rows,
                                    cols,
                                    b,
                                    warps,
                                    splits,
                                    stages,
                                )
                            graph.replay()
                            if tag == "dense":
                                baseline = out.clone()
                            elif not torch.equal(out.view(torch.int16), baseline.view(torch.int16)):
                                raise RuntimeError(
                                    f"BF16 output mismatch: {name}, {b}, {warps}, {splits}, {stages}"
                                )
                            for _ in range(3):
                                graph.replay()
                            graphs[tag] = graph
                        samples = defaultdict(list)
                        for _ in range(args.rounds):
                            rng.shuffle(plans)
                            for _, tag in plans:
                                start = torch.cuda.Event(enable_timing=True)
                                stop = torch.cuda.Event(enable_timing=True)
                                start.record()
                                for _ in range(args.replays):
                                    graphs[tag].replay()
                                stop.record()
                                stop.synchronize()
                                samples[tag].append(start.elapsed_time(stop) / args.replays)
                        records.append(
                            {
                                "matrix": name,
                                "batch": b,
                                "rows": rows,
                                "cols": cols,
                                "warps": warps,
                                "splits": splits,
                                "stages": stages,
                                "original_bytes": dense.nbytes,
                                "encoded_bytes": codec.nbytes,
                                "fallback_groups": codec.fallback.shape[0],
                                "fragment_count": codec.exceptions.numel(),
                                "raw_round_ms": samples,
                            }
                        )
            subset = records[-16:]
            print(
                "best ms",
                kind,
                b,
                {
                    tag: min(statistics.median(r["raw_round_ms"][tag]) for r in subset)
                    for tag in ("dense", "packed")
                },
                flush=True,
            )
            args.output.write_text(json.dumps(outputs, indent=2) + "\n")
        del codec, dense, x, partial, out, residual, baseline, graphs


if __name__ == "__main__":
    main()
