"""Launch the UMA instruction image once, in the VDCores owner process."""

import argparse

import torch
from dae.resident import serve, socket_path
from uma.policy.masked_policy import UMADecoder

from .flow import lower_flow


def instruction_image(layers):
    # The row opcode sequence depends only on the number of decoder pairs.
    # Trace a tiny CPU decoder through the same lowering used by the client.
    decoder = UMADecoder(1, 1, [], 64, layers, is_flow_matching=True, isolate_context=True).eval()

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
    ctx = torch.zeros(1, 1, 64), torch.full((1, 1), -1000), torch.ones((1, 1), dtype=torch.bool)
    _, tasks, prefix, _ = lower_flow(decoder, ctx, obs, 0.001, 1)
    return [t.op for t in tasks[:prefix]], [t.op for t in tasks[prefix:]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", default=socket_path())
    parser.add_argument("--arena-mib", type=int, default=512)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--sms", type=int, default=0)
    args = parser.parse_args()
    prefix, body = instruction_image(args.layers)
    serve(args.socket, prefix, body, args.arena_mib << 20, args.sms)


if __name__ == "__main__":
    main()
