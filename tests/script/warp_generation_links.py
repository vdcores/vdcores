"""Compare inter-token schedules with identical KV bytes, logits and sampled IDs."""

import argparse
import copy
import json
from pathlib import Path
import random
import statistics
import tempfile

import torch
from transformers import AutoModelForCausalLM

from warp_generation_check import GenerationSession, prompt


def profile_links(sessions):
    from inst_bench import instrument, trace_summaries
    from profile_plan import build_tracer, check

    tracer = build_tracer()
    check(tracer, tracer.attach())
    records = {}
    for name, session in sessions.items():
        if not name.startswith("pdl"):
            continue
        cycle = session.plan["generation"]["cycle"]
        runner = copy.copy(session.program)
        runner.calls = list(runner.calls)
        runner.graph = None
        instrument(runner, tracer)
        session.prefill(prompt(224))
        runner.capture(replay=False)
        records[name] = []
        with tempfile.TemporaryDirectory() as directory:
            for _ in range(9):
                _, trace = trace_summaries(runner, tracer, Path(directory) / "step.tsv")
                edge, = [edge for edge in trace["pdl_edges"]
                         if (edge["source"], edge["target"]) == (cycle["source"], cycle["seed"])]
                records[name].append(edge["overlap_us"])
    return records


@torch.inference_mode()
def main(args):
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": "cuda"}, attn_implementation="sdpa"
    ).eval()
    links = ["cuda", "pdl", "pdl_prefetch"]
    control = GenerationSession(model, 4096, eos_token_ids=[128002], token_link="cuda")
    if control.plan["macros"][0]["kind"] == "embed":
        links.append("atomic")
    sessions = {"cuda": control}
    for link in links[1:]:
        sessions[link] = GenerationSession(model, 4096, eos_token_ids=[128002], token_link=link)
    # Use the same prompt bytes, including the last KV slot, on every arm.
    length, count = 224, 32
    ids = prompt(length)
    first = control.prefill(ids).clone()
    for link, session in sessions.items():
        if session is not control:
            session.reset(ids)
            for key, cache in session.cache.items():
                cache[:, :, :length-1].copy_(control.cache[key][:, :, :length-1])
            torch.testing.assert_close(session.decode(1), first)
        print(link, session.program.captured_edges, flush=True)
    reference = control.decode(count, copy=True)
    logits = control.program.outputs["logits"].clone()

    rng = random.Random(451)
    events = tuple(torch.cuda.Event(enable_timing=True) for _ in range(2))
    report = dict(checkpoint=args.model.name, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  prompt=length, steps=count, rounds=args.rounds, capacity=control.max_context,
                  graph_edges={k: v.program.captured_edges for k, v in sessions.items()})
    for mode in ("exact", "until_eos"):
        samples = {k: [] for k in links}
        for iteration in range(args.rounds + 5):
            rng.shuffle(links)
            for link in links:
                session = sessions[link]
                session.cursor.fill_(length)
                session.tokens.copy_(first)
                session.rotary_row.copy_(session.rotary[length])
                session.next_position = length
                session._clear_partials()
                session.program.seed_cycle()
                torch.cuda.synchronize()
                if mode == "until_eos":
                    tokens = session.decode_until_eos(count, timing_events=events)
                else:
                    events[0].record()
                    tokens = session.decode(count)
                    events[1].record()
                events[1].synchronize()
                if iteration >= 5:
                    samples[link].append(events[0].elapsed_time(events[1]) / count)
                torch.testing.assert_close(tokens, reference)
                torch.testing.assert_close(session.program.outputs["logits"], logits, rtol=0, atol=0)
                assert session.cursor.item() == length + count
        medians = {k: statistics.median(v) for k, v in samples.items()}
        delta = {k: statistics.median((t-c)*1000 for t, c in zip(v, samples["cuda"], strict=True))
                 for k, v in samples.items()}
        report[mode] = dict(median_ms_per_token=medians, paired_delta_us_per_token=delta, samples=samples)
        print(mode, medians, delta, flush=True)

    # Cross both unrolled merge thresholds via nonmultiple replay lengths.
    for session in sessions.values():
        session.prefill(prompt(250))
        whole = session.decode(267, copy=True)
        session.prefill(prompt(250))
        split = torch.cat([session.decode(6), session.decode(253), session.decode(8)])
        torch.testing.assert_close(whole, split)
    if args.trace:
        report["sampling_gather_overlap_us"] = profile_links(sessions)
        print(report["sampling_gather_overlap_us"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=31)
    parser.add_argument("--trace", action="store_true", help="Measure boundary overlap with a separate CUPTI run")
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
