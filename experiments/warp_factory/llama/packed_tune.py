"""Tune lossless projection placement on real fused matrices, cycling weights beyond L2."""

import argparse
import hashlib
import itertools
import json
import statistics
from pathlib import Path

import packed
import torch
from executor import DecodeProgram
from executor import build_library as actions
from safetensors import safe_open

ROLES = {
    "qkv": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "out": ("self_attn.o_proj",),
    "gateup": ("mlp.gate_proj", "mlp.up_proj"),
    "down": ("mlp.down_proj",),
    "head": ("lm_head",),
}


@torch.inference_mode()
def run(args):
    torch.manual_seed(951)
    lib = packed.build_library()
    all_bits = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16)
    positive = torch.arange(0x3600, 0x3E00, device="cuda", dtype=torch.int16)
    collision = torch.full((256,), -0x4300, device="cuda", dtype=torch.int16)
    source = torch.cat((positive, positive.bitwise_or(-0x8000), collision, all_bits)).view(
        torch.bfloat16
    )
    for mode in args.modes:
        witness = packed.prepare(lib, source, mode)
        recovered = torch.empty_like(source)
        packed.decode(lib, witness, recovered)
        torch.testing.assert_close(
            source.view(torch.int16), recovered.view(torch.int16), rtol=0, atol=0
        )
    prep = DecodeProgram.__new__(DecodeProgram)
    prep.lib = actions()
    prep.device = torch.device("cuda")
    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())["weight_map"]

    def get(name):
        with safe_open(args.checkpoint / index[name], framework="pt", device="cpu") as f:
            return f.get_tensor(name).cuda()

    records = []
    device = torch.cuda.get_device_properties(0)
    l2 = device.L2_cache_size
    outputs = {
        "device": device.name,
        "model": args.checkpoint.name,
        "l2_bytes": l2,
        "source_sha256": {
            p: hashlib.sha256(Path(__file__).with_name(p).read_bytes()).hexdigest()
            for p in ("packed.cu", "packed.cuh", "packed.py", "packed_tune.py", "actions.cu")
        },
        "rounds": args.rounds,
        "replays": args.replays,
        "records": records,
    }
    for role in args.roles:
        raw = []
        while not raw or len(raw) * raw[0].nbytes * 0.75 < 2 * l2:
            layer = len(raw)
            parts = [
                get(n + ".weight" if role == "head" else f"model.layers.{layer}.{n}.weight")
                for n in ROLES[role]
            ]
            raw.append(torch.cat(parts) if len(parts) > 1 else parts[0])
        rows, cols = raw[0].shape
        for stripe in args.stripes:
            dense = []
            for matrix in raw:
                target = torch.empty_like(matrix)
                prep.call("pack", matrix, target, rows, cols, stripe)
                dense.append(target)
            for mode in args.modes:
                codec = [packed.prepare(lib, m, mode=mode, stripe=stripe) for m in dense]
                for wi, wi_dense in zip(codec, dense):
                    decoded = torch.empty_like(wi_dense)
                    packed.decode(lib, wi, decoded)
                    if not torch.equal(wi_dense.view(torch.int16), decoded.view(torch.int16)):
                        raise ValueError(f"codec roundtrip at {role=} {stripe=} {mode=}")
                del decoded
                print(
                    role,
                    stripe,
                    mode,
                    "copies",
                    len(raw),
                    "storage",
                    round(codec[0].nbytes / raw[0].nbytes, 4),
                    flush=True,
                )
                for batch in args.batches:
                    x = torch.randn(batch, cols, device="cuda", dtype=torch.bfloat16)
                    out = torch.empty(batch, rows, device="cuda", dtype=torch.bfloat16)
                    partial = torch.empty(
                        max(args.splits) * rows * batch, device="cuda", dtype=torch.float32
                    )
                    # Test both residual-using and plain composed actions.
                    residual = torch.randn_like(out) if role in ("out", "down") else None
                    for warps in args.warps:
                        for splits in args.splits:
                            for stages, cluster in itertools.product(args.stages, args.cluster):
                                if cluster and splits == 1:
                                    continue
                                launch_args = (
                                    x,
                                    out,
                                    partial,
                                    residual,
                                    rows,
                                    cols,
                                    batch,
                                    warps,
                                    splits,
                                    stages,
                                    stripe,
                                )
                                packed.project(lib, dense[0], *launch_args)
                                expected = out.clone()
                                packed.project(lib, codec[0], *launch_args, cluster=cluster)
                                if not torch.equal(
                                    expected.view(torch.int16), out.view(torch.int16)
                                ):
                                    raise ValueError(
                                        f"dense mismatch {role=} {stripe=} {mode=} {batch=} {warps=} {splits=} {stages=}"
                                    )
                                graph = torch.cuda.CUDAGraph()
                                with torch.cuda.graph(graph):
                                    for w in codec:
                                        packed.project(lib, w, *launch_args, cluster=cluster)
                                for _ in range(3):
                                    graph.replay()
                                samples = []
                                for _ in range(args.rounds):
                                    s, e = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                                    s.record()
                                    for _ in range(args.replays):
                                        graph.replay()
                                    e.record()
                                    e.synchronize()
                                    samples.append(s.elapsed_time(e) / (len(raw) * args.replays))
                                records.append(
                                    {
                                        "role": role,
                                        "rows": rows,
                                        "cols": cols,
                                        "copies": len(raw),
                                        "batch": batch,
                                        "mode": mode,
                                        "stripe": stripe,
                                        "warps": warps,
                                        "splits": splits,
                                        "stages": stages,
                                        "cluster": cluster,
                                        "ms": statistics.median(samples),
                                        "round_ms": samples,
                                    }
                                )
                    cur = [r for r in records if r["role"] == role and r["batch"] == batch]
                    w = min(cur, key=lambda x: x["ms"])
                    print(
                        "best",
                        role,
                        batch,
                        {
                            k: w[k]
                            for k in (
                                "mode",
                                "stripe",
                                "warps",
                                "splits",
                                "stages",
                                "cluster",
                                "ms",
                            )
                        },
                        flush=True,
                    )
                    args.output.write_text(json.dumps(outputs, indent=2) + "\n")
                del codec
            del dense
        del raw
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--roles", choices=ROLES, nargs="+", default=list(ROLES))
    for name, default in (
        ("batches", [1, 8]),
        ("warps", [4, 8]),
        ("modes", [0, 1, 2]),
        ("stripes", [0, 8]),
        ("splits", [1, 2, 4, 8]),
        ("stages", [1, 4]),
        ("cluster", [0, 1]),
    ):
        p.add_argument("--" + name, type=int, nargs="+", default=default)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--replays", type=int, default=5)
    run(p.parse_args())
