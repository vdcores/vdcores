"""Trace the deployed graph bodies at live decode positions, outside the latency benchmark."""

import argparse
from collections import Counter
import copy
from pathlib import Path
import statistics
import tempfile

import torch
from transformers import AutoModelForCausalLM

from inst_bench import instrument, trace_summaries
from inst_evolve import save
from inst_generation import ATTENTION_LINKS, GenerationSession
from inst_length_tune import rewind
from profile_plan import build_tracer, check


@torch.inference_mode()
def main(args):
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": "cuda"}, attn_implementation="sdpa").eval()
    s = GenerationSession(model, args.capacity, kv_policy=args.kv_policy,
                          attention_link=args.attention_link, replay_block=1)
    if not 1 <= min(args.lengths) <= max(args.lengths) < s.capacity:
        raise ValueError("Reserve at least one position after the longest prefix")
    tracer = build_tracer()
    check(tracer, tracer.attach())
    report = dict(checkpoint=args.model.name, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  generation=s.plan["generation"], seed=args.seed, results={})
    ids = torch.randint(32, 10000, (max(args.lengths)+1,), generator=torch.Generator().manual_seed(args.seed))
    ids[0] = 128000
    s.reset(ids)
    ids = ids.cuda()
    with tempfile.TemporaryDirectory() as tmp:
        for length in sorted(args.lengths, reverse=True):
            rewind(s, length-1, ids[length-1:length])
            first = s.decode(1, copy=True)
            body = next(p for end, p, _ in s._bodies if length < end)
            runner = copy.copy(body)
            runner.graph = None
            runner.calls = list(body.calls)
            instrument(runner, tracer)
            runner.capture(replay=False)
            kinds = {m["id"]: m["kind"] for m in runner.macros}
            samples = []
            for _ in range(args.replays):
                rewind(s, length, first)
                torch.cuda.synchronize()
                roles, trace = trace_summaries(runner, tracer, Path(tmp)/"decode.tsv")
                overlap = Counter()
                for edge in trace["pdl_edges"]:
                    src, dst = kinds[edge["source"]], kinds[edge["target"]]
                    overlap[f"{src}->{dst}"] += edge["overlap_us"]
                samples.append(dict(roles_us=roles, span_us=trace["span_us"], idle_us=trace["idle_us"],
                                    overlap_us=trace["concurrent_kernel_us"], pdl_us=overlap))
            medians = {key: statistics.median(row["roles_us"][key] for row in samples) for key in roles}
            report["results"][length] = dict(median_us=medians, samples=samples)
            print(length, {k: round(v, 2) for k, v in medians.items()}, flush=True)
            save(args.output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kv-policy", default="auto")
    parser.add_argument("--capacity", type=int)
    parser.add_argument("--attention-link", choices=ATTENTION_LINKS, default="auto")
    parser.add_argument("--seed", type=int, default=17041)
    parser.add_argument("--lengths", nargs="+", type=int, default=[8192, 32768, 65536, 130944])
    parser.add_argument("--replays", type=int, default=7)
    args = parser.parse_args()
    if args.replays < 1:
        parser.error("A positive number of replays is required")
    main(args)
