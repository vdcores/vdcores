"""Qualify fixed-shape fused Gate/Up against the generic paired CUTLASS warp action."""

import argparse
import ctypes
import hashlib
import json
import statistics
from pathlib import Path

import packed
import packed_packet
import packed_multi
import torch
from transformers import AutoModelForCausalLM

from executor import DecodeProgram, H, FF, build_library
from select_plan import measure


@torch.inference_mode()
def run(args):
    torch.manual_seed(191)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": "cuda"}, local_files_only=True
    ).eval()
    probe = DecodeProgram.__new__(DecodeProgram)
    probe.lib = build_library()
    probe.device = torch.device("cuda")
    probe.packed = packed
    probe.packed_lib = packed.build_library()
    probe.packet = packed_packet
    probe.lane_repair = args.lane_repair
    p, i = ctypes.c_void_p, ctypes.c_int
    probe.lib.wf_gate_project.argtypes = [p, packed.View, p, p, p, i, i, i, i, i, i, p]
    probe.lib.wf_fixed_gate.argtypes = [p, packed.View, p, p, i, i, i, i, i, p]
    layers = []
    count = 32 if args.per_layer else 2
    for layer in model.model.layers[:count]:
        matrices = [w.weight.view(-1, 8, H) for w in (layer.mlp.gate_proj, layer.mlp.up_proj)]
        layers.append(torch.stack(matrices, dim=1).view(2 * FF, H))
    controls = [probe.prepare_weight([w], "packed") for w in layers]
    probe.planar_lane_repair = args.planar_lane_repair
    test_planes = (
        [probe.prepare_weight([w], "packed") for w in layers]
        if args.planar_lane_repair
        else controls
    )
    partial = torch.empty(0, device=probe.device)
    results = []
    for warps in (4, 8):
        packets = [probe.prepare_weight([w], "packet", warps=warps) for w in layers]
        for batch in args.batches:
            x = torch.randn((batch, H), device=probe.device, dtype=torch.bfloat16)
            stored = 8 if args.output_fragments and batch > 1 else batch
            y = torch.empty((stored, FF), device=probe.device, dtype=torch.bfloat16)
            bx = (
                packed_multi.pack_activation(packed_multi.build_library(), x)
                if args.input_fragments
                else x
            )
            refs = []

            def invoke(layer, backend, depth):
                if depth == 0:
                    probe.call(
                        "gate_project",
                        None,
                        controls[layer].view(),
                        x,
                        y,
                        partial,
                        batch,
                        warps,
                        1,
                        0,
                        0,
                        int(args.output_fragments),
                    )
                else:
                    packet = packets[layer] if backend == "packet" else None
                    probe.call(
                        "fixed_gate",
                        packet.packets if packet else None,
                        (packet or test_planes[layer]).view(),
                        bx,
                        y,
                        batch,
                        warps,
                        depth,
                        0,
                        int(args.output_fragments) | int(args.input_fragments) << 1,
                    )

            for l in range(count):
                invoke(l, "packed", 0)
                refs.append(y.clone())
            cases = [("packed", d) for d in (0, 1, 2, 4, 8)] + [("packet", 4), ("packet", 8)]
            for backend, depth in cases:
                for l in range(count):
                    invoke(l, backend, depth)
                    if not torch.equal(y, refs[l]):
                        raise ValueError(f"BF16 mismatch {batch, warps, depth, backend}")
                groups = [[l] for l in range(count)] if args.per_layer else [list(range(count))]
                for group in groups:
                    samples = measure(
                        lambda i: invoke(group[i], backend, depth), len(group), args.rounds
                    )
                    results.append(
                        dict(
                            batch=batch,
                            warps=warps,
                            backend=backend,
                            depth=depth,
                            layers=group,
                            bitwise=True,
                            median_us=statistics.median(samples) * 1000,
                            samples_us=[t * 1000 for t in samples],
                        )
                    )
        del packets
    for b in args.batches:
        if args.per_layer:
            total = sum(r["batch"] == b for r in results)
            print(
                f"B={b} completed {total} bitwise-checked placements over {count} layer matrices",
                flush=True,
            )
            continue
        r = min((r for r in results if r["batch"] == b), key=lambda r: r["median_us"])
        print(
            f"B={b} fused Gate/Up {r['backend']}, {r['warps']} warps/{r['depth']} lookahead, {r['median_us']:.3f} us",
            flush=True,
        )
    args.output.write_text(
        json.dumps(
            dict(
                checkpoint=args.model.name,
                gpu=torch.cuda.get_device_name(),
                library_sha256=hashlib.sha256(Path(probe.lib._name).read_bytes()).hexdigest(),
                runs=results,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument(
        "--per-layer",
        action="store_true",
        help="Measure the 32 distinct >L2 Gate/Up matrices independently",
    )
    ap.add_argument("--planar-lane-repair", action="store_true")
    ap.add_argument("--lane-repair", action="store_true")
    ap.add_argument("--input-fragments", action="store_true")
    ap.add_argument("--output-fragments", action="store_true")
    ap.add_argument("--rounds", type=int, default=7)
    run(ap.parse_args())
