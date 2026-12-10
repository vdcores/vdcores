"""Check upstream FlashInfer tile actions and time their compositions on Hopper.

Run with an available GPU allocation, for example
na run python experiments/warp_factory/donors/check_decode.py --rounds 25
"""
import argparse
import json
import math
import statistics

import torch

from flashinfer_decode import CCCL_REV, FI_REV, MODES, FlashInferDecode


def reference(q, k, v):
    b, _, seq, d = k.shape
    q = q.cpu().double().view(b, 8, 4, d)
    k, v = k.cpu().double(), v.cpu().double()
    scores = torch.einsum("bhgd,bhsd->bhgs", q, k) / math.sqrt(d)
    probs = scores.softmax(dim=-1)
    out = torch.einsum("bhgs,bhsd->bhgd", probs, v)
    return out.reshape(b, 32, d), scores.reshape(b, 32, seq), v


def check_partial_actions(plan, scores, v):
    # The independent QK launch saved local m, d and rescaled probabilities.
    # The PV launch used those probabilities and saved the unnormalized output.
    b, _, seq = scores.shape
    n = b * 32 * plan.chunks
    partial, md, probabilities = plan.work.cpu().split((128 * n, 2 * n, 16 * n))
    tile_scores = torch.nn.functional.pad(scores * math.log2(math.e),
                                         (0, 16 * plan.chunks - seq), value=-math.inf)
    tile_scores = tile_scores.reshape(b, 32, plan.chunks, 16)
    maxima = tile_scores.amax(-1)
    local_prob = torch.exp2(tile_scores - maxima[..., None])
    expected_md = torch.stack((maxima, local_prob.sum(-1)), -1)
    torch.testing.assert_close(md.reshape_as(expected_md).double(), expected_md, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(probabilities.reshape_as(local_prob).double(), local_prob,
                               rtol=2e-5, atol=2e-5)
    values = torch.nn.functional.pad(v, (0, 0, 0, 16 * plan.chunks - seq)).view(b, 8, plan.chunks, 16, 128)
    expected_pv = torch.einsum("bhgts,bhtsd->bhgtd", local_prob.view(b, 8, 4, plan.chunks, 16), values)
    torch.testing.assert_close(partial.reshape_as(expected_pv).double(), expected_pv, rtol=3e-5, atol=3e-5)


def measure(graph, rounds):
    samples = []
    for _ in range(5):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(rounds):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / rounds)
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=25)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    torch.manual_seed(42)
    torch.set_num_threads(2)
    print(json.dumps({"device": torch.cuda.get_device_name(), "flashinfer": FI_REV, "cccl": CCCL_REV,
                      "torch": torch.__version__, "cuda": torch.version.cuda, "replays_per_sample": args.rounds}))
    for b, seq in [(1, 1), (3, 17), *((b, 256) for b in range(1, 9)), (2, 257)]:
        q = torch.randn(b, 32, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(b, 8, seq, 128, device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)
        expected, scores, cpu_v = reference(q, k, v)
        for mode in MODES:
            plan = FlashInferDecode(b, seq, mode)
            out = torch.empty_like(q)
            plan.run(q, k, v, out)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                plan.run(q, k, v, out)
            out.fill_(float("nan"))
            graph.replay()
            actual = out.cpu().double()
            torch.testing.assert_close(actual, expected, rtol=0.004, atol=0.00025)
            if mode == "separate":
                check_partial_actions(plan, scores, cpu_v)
            samples = measure(graph, args.rounds)
            print(json.dumps({"batch": b, "kv_tokens_including_query": seq, "mode": mode,
                              "max_abs_error": (actual - expected).abs().max().item(),
                              "median_us": statistics.median(samples), "samples_us": samples}), flush=True)


if __name__ == "__main__":
    main()
