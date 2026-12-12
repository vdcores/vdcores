"""Measure prompt and output length independently on a single captured decoder."""

import argparse
import json
from pathlib import Path
import statistics

import torch
from transformers import AutoModelForCausalLM

from warp_generation_check import GenerationSession, prompt


def graph_handles(session):
    handles = tuple((body.graph.raw_cuda_graph(), body.graph.raw_cuda_graph_exec(), getattr(bundle, "value", bundle))
                    for _, body, bundle in session._bodies)
    return handles, session._loop_exec.value


def measure(session, length, steps, rounds):
    # Seed once per input. Restoring the cursor cannot expose stale KV because
    # attention reads only the prefix and overwrites each new position.
    first = session.prefill(prompt(length)).clone()
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = []
    reference = None
    for iteration in range(rounds + 1):
        session.cursor.fill_(length)
        session.tokens.copy_(first)
        session.rotary_row.copy_(session.rotary[length])
        session.next_position = length
        session._clear_partials()
        session.program.seed_cycle()
        torch.cuda.synchronize()
        # A reserved stop ID keeps the EOS path running to each requested count.
        decoded = session.decode_until_eos(steps, timing_events=(begin, end))
        assert len(decoded) == steps and session.next_position == length + steps
        if iteration:
            samples.append(begin.elapsed_time(end) / steps)
            torch.testing.assert_close(decoded, reference)
        else:
            reference = decoded.clone()
    median = statistics.median(samples)
    print(f"{length:6} prompt tokens, {steps:4} decode steps, {median:.4f} ms/token", flush=True)
    return dict(prompt=length, outputs=steps + 1, decode_steps=steps, median_ms_per_token=median,
                samples_ms_per_token=samples), reference


@torch.inference_mode()
def main(args):
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": "cuda"}, attn_implementation="sdpa"
    ).eval()
    session = GenerationSession(model, args.max_context, eos_token_ids=[128002], token_link=args.token_link,
                                kv_policy=args.kv_policy)
    handles = graph_handles(session)
    attrs = next(m["attrs"] for m in session.plan["macros"] if m["kind"] == "attn_chunk")
    results = dict(checkpoint=args.model.name, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                   max_context=session.max_context, kv_bytes=sum(x.nbytes for x in session.cache.values()),
                   graph_edges=session.program.captured_edges, attention=attrs,
                   kv_regions=session.plan["generation"]["kv_regions"],
                   kv_dispatch=session.plan["generation"]["kv_dispatch"],
                   token_link=session.plan["generation"]["token_link"],
                   output_sweep=[], prompt_sweep=[])
    previous = None
    for outputs in (2, 8, 32, 64, 65, 66, 128, 256, 512, 1024):
        row, tokens = measure(session, 32, outputs - 1, args.rounds)
        if previous is not None:
            torch.testing.assert_close(tokens[:len(previous)], previous)
        previous = tokens
        results["output_sweep"].append(row)
        assert graph_handles(session) == handles
    lengths = [32, 224, 512, 1024, 4096, 8192, 16384, 32768, 65536]
    last = session.max_context - 32
    for length in [n for n in lengths if n < last] + [last]:
        row, _ = measure(session, length, 32, args.rounds)
        results["prompt_sweep"].append(row)
        assert graph_handles(session) == handles
    # Reuse the graph after filling KV all the way to its last position.
    session.prefill(prompt(32))
    replay = torch.cat([session.decode(7), session.decode(58), session.decode(len(previous) - 65)])
    torch.testing.assert_close(replay, previous)
    assert graph_handles(session) == handles
    results["same_graph_handles"] = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--max-context", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--token-link", default="auto")
    parser.add_argument("--kv-policy", default="auto")
    args = parser.parse_args()
    if args.rounds < 1 or (args.max_context is not None and args.max_context < 1055):
        parser.error("The sweep requires a positive round count and at least 1055 KV positions")
    main(args)
