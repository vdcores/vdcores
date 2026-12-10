"""Check every encoded BF16 register word in the physical grouped decoder."""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from executor import H, FF, build_library
from select_plan import matrix, phase_actions
import packed
import packed_packet


@torch.inference_mode()
def verify(args):
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, device_map={"": "cuda"}
    ).eval()
    dense, codec, packet = (
        build_library(),
        packed.build_library(),
        packed_packet.build_library(),
    )
    p, i = ctypes.c_void_p, ctypes.c_int
    packet.wf_packet_verify.argtypes = [p, p, p, i, i, i, p, p]
    checks = []
    for phase in ("qkv", "out", "gateup", "down", "head"):
        (action,) = phase_actions(phase, True)
        for layer in range(1 if phase == "head" else 32):
            weights = [matrix(model, layer, m) for m in action.members]
            if phase == "gateup":
                joined = torch.stack([w.view(-1, 8, H) for w in weights], dim=1).view(
                    2 * FF, H
                )
            else:
                joined = torch.cat(weights) if len(weights) > 1 else weights[0]
            rows, cols = joined.shape
            lanes = torch.empty_like(joined)
            packed._call(dense.wf_pack, lanes.device, joined, lanes, rows, cols, 0)
            for kw in (4, 8) if phase == "gateup" else (8,):
                w = packed_packet.prepare_from_dense(codec, lanes, kw, lane_repair=True)
                flags = torch.zeros(1, device="cuda", dtype=torch.int32)
                packed._call(
                    packet.wf_packet_verify,
                    lanes.device,
                    w.packets,
                    w.fallback,
                    joined,
                    rows,
                    cols,
                    kw,
                    flags,
                )
                n = flags.item()
                checks.append(
                    dict(
                        phase=phase,
                        layer=layer,
                        kw=kw,
                        words=joined.numel(),
                        bytes=w.nbytes,
                        mismatched_lane_fragments=n,
                    )
                )
                if n:
                    raise RuntimeError(
                        f"{n} incorrect lane fragments at {phase}, layer {layer}"
                    )
        print(phase, len(checks), "checks passed", flush=True)
    args.output.write_text(
        json.dumps(
            dict(
                checkpoint=args.model.name,
                records=checks,
                library_sha256=hashlib.sha256(
                    Path(packet._name).read_bytes()
                ).hexdigest(),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    verify(parser.parse_args())
