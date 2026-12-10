"""Compare register-instruction placement on real cold checkpoint projections."""

import argparse
import hashlib
import json
import random
import statistics
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import inst_dense
import packed
import packed_multi
import packed_packet
import torch
from executor import DecodeProgram, build_library
from safetensors import safe_open

ROLES = {
    "qkv": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "out": ("self_attn.o_proj",),
    "gateup": ("mlp.gate_proj", "mlp.up_proj"),
    "down": ("mlp.down_proj",),
    "head": ("lm_head",),
}


def shapes(config):
    h, f, v = config["hidden_size"], config["intermediate_size"], config["vocab_size"]
    d = config.get("head_dim", h // config["num_attention_heads"])
    return {
        "qkv": (h + 2 * d * config["num_key_value_heads"], h),
        "out": (h, h),
        "gateup": (2 * f, h),
        "down": (h, f),
        "head": (v, h),
    }


def specs(role, shape, batches, quick):
    rows, cols = shape
    for b in batches:
        for w in (4, 8):
            split_choices = (1, 2, 4) if role in ("qkv", "out", "down") else (1,)
            for n in split_choices:
                for depth, order in (
                    (4, "preload"),
                    (8, "preload"),
                    (8, "packet_first"),
                    (8, "stream"),
                    (16, "preload"),
                ):
                    if quick and (n > 2 or order == "stream" or depth == 16):
                        continue
                    if n > cols // (64 * w):
                        continue
                    yield inst_dense.DenseSpec(
                        rows,
                        cols,
                        b,
                        role,
                        w,
                        depth,
                        n,
                        input_fragments=role in ("down", "qkv") and b > 1,
                        output_fragments=role == "gateup" and b > 1,
                        residual=role in ("out", "down"),
                        order=order,
                    )


def get_matrix(root, index, role, layer):
    matrices = []
    for name in ROLES[role]:
        name = (
            name + ".weight"
            if role == "head"
            else f"model.layers.{layer}.{name}.weight"
        )
        if name == "lm_head.weight" and name not in index:
            name = "model.embed_tokens.weight"
        with safe_open(root / index[name], framework="pt", device="cpu") as f:
            matrices.append(f.get_tensor(name).cuda())
    if role == "gateup":
        g, u = matrices
        cols = g.shape[1]
        return torch.stack((g.view(-1, 8, cols), u.view(-1, 8, cols)), 1).reshape(
            -1, cols
        )
    return torch.cat(matrices) if len(matrices) > 1 else matrices[0]


def timing(graphs, copies, rounds, replays, seed):
    rng = random.Random(seed)
    samples = {s: [] for s in graphs}
    for _ in range(rounds):
        order = list(graphs)
        rng.shuffle(order)
        for s in order:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(replays):
                graphs[s].replay()
            end.record()
            end.synchronize()
            samples[s].append(start.elapsed_time(end) * 1000 / (replays * copies))
    return samples


def benchmark_role(args, config, index, role, variants, lib, shell, codec, blib, plib):
    rows, cols = variants[0].rows, variants[0].cols
    device = shell.device
    l2 = torch.cuda.get_device_properties(0).L2_cache_size
    copies = max(1, (2 * l2 + rows * cols * 3 // 2 - 1) // (rows * cols * 3 // 2))
    raw = []
    for j in range(copies):
        matrix = get_matrix(args.model, index, role, j % config["num_hidden_layers"])
        target = torch.empty_like(matrix)
        shell.call("pack", matrix, target, rows, cols, 0)
        raw.append(target)
    records = []
    for w in sorted({s.warps for s in variants}):
        weights = [
            packed_packet.prepare_from_dense(codec, a, w, lane_repair=True) for a in raw
        ]
        for b in args.batches:
            x = torch.randn((b, cols), device=device, dtype=torch.bfloat16)
            xb = packed_multi.pack_activation(blib, x).view(torch.bfloat16)
            residual = (
                torch.randn((b, rows), device=device, dtype=torch.bfloat16)
                if role in ("out", "down")
                else None
            )
            partial = torch.zeros(
                (max(s.splits for s in variants), b, rows),
                device=device,
                dtype=torch.float32,
            )
            rawout = torch.empty((b, rows), device=device, dtype=torch.bfloat16)
            expected = {}
            graphs = {}
            outputs = {}
            for s in (s for s in variants if s.warps == w and s.batch == b):
                if s.splits not in expected:
                    # Direct raw MMA at the identical K partition boundaries. The
                    # independent gate adapter joins the already BF16-rounded halves.
                    packed_packet.project(
                        plib,
                        0,
                        raw[0],
                        weights[0],
                        x,
                        rawout,
                        partial,
                        residual,
                        rows,
                        cols,
                        b,
                        w,
                        s.splits,
                        1,
                        False,
                    )
                    if role == "gateup":
                        half = rows // 2
                        gate = torch.empty(
                            (b, half), device=device, dtype=torch.bfloat16
                        )
                        normal = (
                            rawout.reshape(b, -1, 2, 8)
                            .transpose(1, 2)
                            .contiguous()
                            .view(b, rows)
                        )
                        shell.call("gate", normal, gate, b, half)
                        result = (
                            packed_multi.pack_activation(blib, gate).view(
                                torch.bfloat16
                            )
                            if s.output_fragments
                            else gate
                        )
                    else:
                        result = rawout
                    if s.output_fragments and 1 < b < 8:
                        result.view(-1, 32, 4)[:, 4 * b :, :].zero_()
                    expected[s.splits] = result.clone()
                y = torch.empty_like(expected[s.splits])
                # Poison all outputs so missing writes cannot match an old replay.
                y.view(torch.int16).fill_(0x7FFF)
                inp = xb if s.input_fragments else x
                lib.run(s, weights[0], inp, y, partial, residual)
                if not torch.equal(
                    y.view(torch.int16).flatten(),
                    expected[s.splits].view(torch.int16).flatten(),
                ):
                    raise ValueError(
                        f"Register instruction output differs from dense golden: {s}"
                    )
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for weight in weights:
                        lib.run(s, weight, inp, y, partial, residual)
                for _ in range(3):
                    graph.replay()
                graphs[s] = graph
                outputs[s] = y
            samples = timing(graphs, copies, args.rounds, args.replays, 4099)
            for s, v in samples.items():
                records.append(
                    {
                        "spec": asdict(s),
                        "round_us": v,
                        "copies": copies,
                        "bytes": sum(e.nbytes for e in weights),
                        "bitwise": True,
                    }
                )
            best = min(samples, key=lambda s: statistics.median(samples[s]))
            print(
                role,
                b,
                w,
                best.depth,
                best.order,
                best.splits,
                round(statistics.median(samples[best]), 3),
                flush=True,
            )
        del weights
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--roles", nargs="+", default=list(ROLES))
    p.add_argument("--batches", nargs="+", type=int, default=[1, 8])
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--replays", type=int, default=5)
    p.add_argument("--compile-only", action="store_true")
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    config = json.loads((args.model / "config.json").read_text())
    dims = shapes(config)
    selections = {
        r: list(specs(r, dims[r], args.batches, args.quick)) for r in args.roles
    }
    with ThreadPoolExecutor(5) as workers:
        libs = dict(
            zip(
                args.roles,
                workers.map(inst_dense.compile_many, selections.values()),
                strict=True,
            )
        )
    if args.compile_only:
        print("Compiled", sum(len(s) for s in selections.values()), "specs", flush=True)
        return
    torch.manual_seed(517)
    shell = DecodeProgram.__new__(DecodeProgram)
    shell.device = torch.device("cuda")
    shell.lib = build_library()
    codec, blib, plib = (
        packed.build_library(),
        packed_multi.build_library(),
        packed_packet.build_library(),
    )
    index_file = args.model / "model.safetensors.index.json"
    if index_file.exists():
        index = json.loads(index_file.read_text())["weight_map"]
    else:
        with safe_open(
            args.model / "model.safetensors", framework="pt", device="cpu"
        ) as f:
            index = dict.fromkeys(f.keys(), "model.safetensors")
    data = {
        "model_revision": args.model.name,
        "device": torch.cuda.get_device_name(),
        "geometry": dims,
        "rounds": args.rounds,
        "replays": args.replays,
        "records": [],
        "timing": "CUDA graph with physically distinct real weights spanning at least two L2 capacities. Three warmups, shuffled candidate order per round, event divided by replay and copy count. BF16 output compared with raw MMA and independent gate adapter.",
        "libraries": {r: lib.manifest for r, lib in libs.items()},
        "bench_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    with torch.inference_mode():
        for role in args.roles:
            data["records"] += benchmark_role(
                args,
                config,
                index,
                role,
                selections[role],
                libs[role],
                shell,
                codec,
                blib,
                plib,
            )
            args.output.write_text(json.dumps(data, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
