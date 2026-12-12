"""Batch-one post-prefill latency on identical token IDs, one engine per process."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch


def make_prompt(n):
    generator = torch.Generator().manual_seed(17041)
    return [128000, *torch.randint(32, 10000, (n-1,), generator=generator).tolist()]


def vllm_engine(args, report):
    import vllm

    llm = vllm.LLM(model=str(args.model), dtype="bfloat16", max_num_seqs=1,
                   max_model_len=args.capacity, max_num_batched_tokens=8192,
                   enable_prefix_caching=True, disable_log_stats=False)
    config = llm.llm_engine.vllm_config
    report.update(vllm=vllm.__version__, async_scheduling=config.scheduler_config.async_scheduling,
                  graph=str(config.compilation_config.cudagraph_mode),
                  prefix_cache=True, max_num_batched_tokens=8192)
    params = vllm.SamplingParams(temperature=0.0, max_tokens=args.steps+1, ignore_eos=True, detokenize=False)

    def run(ids):
        def step():
            result, = llm.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)
            stats = result.metrics
            assert stats.num_generation_tokens == args.steps+1 and not stats.num_preemptions, stats
            dt = stats.last_token_ts - stats.first_token_ts
            assert 0 < stats.first_token_ts < stats.last_token_ts
            return list(result.outputs[0].token_ids), dict(ms=dt*1000/args.steps)
        return step
    return run


def warp_engine(args, report):
    from transformers import AutoModelForCausalLM
    from warp_generation_check import GenerationSession

    checkpoint = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": "cuda"}, attn_implementation="sdpa").eval()
    s = GenerationSession(checkpoint, args.capacity, kv_policy=args.kv_policy, eos_token_ids=[128002])
    report.update(plan=s.plan["generation"], graph_edges=s.program.captured_edges,
                  bodies=[dict(end=end, launches=len(p.calls), edges=p.captured_edges)
                          for end, p, _ in s._bodies])
    events = tuple(torch.cuda.Event(enable_timing=True) for _ in range(2))

    def run(ids):
        first = s.prefill(ids).clone()
        length = len(ids)

        def step():
            s.cursor.fill_(length)
            s.tokens.copy_(first)
            s.rotary_row.copy_(s.rotary[length])
            s.next_position = length
            s._clear_partials()
            s.program.seed_cycle()
            torch.cuda.synchronize()
            begin = time.perf_counter()
            tokens = s.decode_until_eos(args.steps, timing_events=events).tolist()
            elapsed = time.perf_counter()-begin
            return [first.item(), *tokens], dict(ms=elapsed*1000/args.steps,
                                                 cuda_ms=events[0].elapsed_time(events[1])/args.steps)
        return step
    return run


@torch.inference_mode()
def main(args):
    report = dict(engine=args.engine, checkpoint=args.model.name, capacity=args.capacity,
                  torch=torch.__version__, steps=args.steps, rounds=args.rounds, results=[])
    engine = (vllm_engine if args.engine == "vllm" else warp_engine)(args, report)
    device = torch.cuda.get_device_properties(0)
    report.update(gpu=device.name, uuid=str(device.uuid))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    for n in args.lengths:
        ids = make_prompt(n)
        run = engine(ids)
        warmup, _ = run()
        samples = []
        for _ in range(args.rounds):
            tokens, sample = run()
            assert len(tokens) == args.steps+1
            samples.append(sample)
        median = statistics.median(t["ms"] for t in samples)
        row = dict(prompt=n, prompt_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                   median_ms=median, samples=samples, tokens=tokens, warmup_match=tokens == warmup)
        report["results"].append(row)
        print(args.engine, n, median, tokens[:5], flush=True)
        args.output.write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--engine", required=True, choices=("warp", "vllm"))
    parser.add_argument("--kv-policy", default="auto", help="WarpFactory layout or measured policy file")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lengths", type=int, nargs="+", default=[224, 1024, 4096, 8192, 16384, 32768, 65536, 130944])
    parser.add_argument("--capacity", type=int, default=131072)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=7)
    options = parser.parse_args()
    if min(*options.lengths, options.rounds, options.steps) < 1 or max(options.lengths)+options.steps+1 > options.capacity:
        parser.error("Positive lengths, steps and rounds within the context capacity are required")
    main(options)
