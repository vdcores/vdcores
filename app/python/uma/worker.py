"""Launch the UMA instruction image once, in the VDCores owner process."""

import argparse

import torch
from dae import runtime
from dae.resident import endpoint_path, serve
from uma.policy.masked_policy import UMADecoder

from .flow import lower_flow
from .masks import MASK_OPS
from .observation import RAW_IMAGE
from .output import OUTPUT_OP
from .text import TEXT_IMAGE
from .vision import perception_image


def instruction_image(layers):
    # The row opcode sequence depends only on the number of decoder pairs.
    # Trace a tiny CPU decoder through the same lowering used by the client.
    decoder = UMADecoder(
        1, 1, [], 64, layers, is_flow_matching=True, isolate_context=True
    ).eval()

    def bank(shape):
        return {
            "token_data": torch.zeros(shape),
            "valid_mask": torch.ones(shape[:-1], dtype=torch.bool),
            "pred_mask": torch.ones(shape[:-1], dtype=torch.bool),
        }

    obs = {
        "flow": bank((1, 2, 1, 4)),
        "action": bank((1, 2, 10)),
        "flow_mean": torch.zeros(1, 1, 3),
        "action_mean": torch.zeros(1, 9),
    }
    ctx = (
        torch.zeros(1, 1, 64),
        torch.full((1, 1), -1000),
        torch.ones((1, 1), dtype=torch.bool),
    )
    _, tasks, prefix, _ = lower_flow(decoder, ctx, obs, 0.001, 1)
    return [t.op for t in tasks[:prefix]], [t.op for t in tasks[prefix:]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", "--socket", default=endpoint_path())
    parser.add_argument("--arena-mib", type=int, default=1536)
    parser.add_argument("--frame-mib", type=int, default=16)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument(
        "--sms",
        type=int,
        default=0,
        help="SMs to use, one resident block each (default: all)",
    )
    parser.add_argument(
        "--compute-warpgroups",
        type=int,
        choices=(1, 2),
        default=1 if getattr(runtime.config, "row_sm120", False) else 2,
        help="compute warpgroups per block, sharing the memory instruction stream",
    )
    parser.add_argument(
        "--memory-warps", type=int, choices=(1, 4), default=4,
        help="four VM memory warps or one descriptor-load warp with two compute warpgroups",
    )
    args = parser.parse_args()
    prefix, body = instruction_image(args.layers)
    serve(
        args.endpoint,
        prefix,
        body,
        args.arena_mib << 20,
        args.sms,
        frame_bytes=args.frame_mib << 20,
        compute_groups=args.compute_warpgroups,
        memory_warps=args.memory_warps,
        frontend=TEXT_IMAGE
        + RAW_IMAGE
        + ["OP_FLOW_NOISE", "OP_FLOW_INPUTS"] * 2
        + perception_image()
        + MASK_OPS * 4,
        suffix=[OUTPUT_OP, OUTPUT_OP],
    )


if __name__ == "__main__":
    main()
