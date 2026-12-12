"""Check stateful decode against HF and interleave it with the fixed 256-position graph."""

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/warp_factory"))
from inst_compiler import compile_llama
from inst_fixture import errors
from inst_feedback import select, signature
from inst_ir import llama_program
from inst_generation import GenerationSession
from inst_runtime import CompiledDecode


def prompt(length):
    rng = torch.Generator().manual_seed(17041)
    return torch.cat((torch.tensor([128000]), torch.randint(32, 10000, (length-1,), generator=rng)))


def numerical(session, length, steps):
    ids = prompt(length)
    session.reset(ids)
    cache = None
    if length > 1:
        cache = session.model.model(ids[:-1][None].cuda(), use_cache=True).past_key_values
    current = ids[-1:].cuda()
    mae = [0., 0.]
    matches = []
    expected_ids = []
    for i in range(steps):
        ref = session.model(current.view(1, 1), past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = ref.past_key_values
        current = session.decode(1)
        actual = session.program.outputs["logits"]
        mae[0] = max(mae[0], errors(actual.float(), ref.logits[:, -1].float())[0])
        for layer, saved in enumerate(cache.layers):
            for kind, t in (("k", saved.keys), ("v", saved.values)):
                actual_kv = session.cache[f"{kind}.{layer}"][:, :, length+i-1]
                mae[1] = max(mae[1], errors(actual_kv, t[:, :, -1])[0])
        matches.append(current.item() == ref.logits[0, -1].argmax().item())
        assert current.item() == actual.argmax().item()
        expected_ids.append(current.item())
    assert mae[0] < 0.10 and mae[1] < 0.10 and session.cursor.item() == length+steps-1, (length,mae)
    session.reset(ids)
    saved = session.decode(steps)
    assert saved.tolist() == expected_ids
    assert session.decode(0).numel() == 0
    try:
        session.decode(session.capacity - session.next_position + 1)
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted out-of-capacity continuation")
    print(f"prompt {length}, {steps} steps, HF top1 {sum(matches)}/{steps}, max relative MAE {mae}", flush=True)
    return dict(prompt=length, steps=steps, hf_top1=matches, tokens=expected_ids, max_relative_mae=mae)


def paired(model, rounds):
    # The 32-step continuation spans active contexts 225..256. Include direct
    # one-step measurements at exactly 256 for the identical arithmetic workload.
    # A reserved token keeps the conditional graph on the same measured path.
    s = GenerationSession(model, 256, eos_token_ids=[128002], token_link="cuda")
    ids = prompt(256)
    # Isolate the decoder from variation between independent BF16 prefills.
    # The numerical fixtures above compare prefill and decoding with HF.
    s.reset(ids)
    prefix = [(s.cache[f"k.{i}"][:, :, :-1], s.cache[f"v.{i}"][:, :, :-1])
              for i in range(model.config.num_hidden_layers)]
    fixed = CompiledDecode(compile_llama(model.config.to_dict(), 1, 256, sm=90), model,
                           prefix)
    fixed.capture(ids[-1:].cuda())
    s.decode(1)
    assert fixed.outputs["tokens"].item() == s.tokens.item()
    torch.testing.assert_close(fixed.outputs["logits"], s.program.outputs["logits"], rtol=0, atol=0)
    for k, cache in fixed.physical_cache.items():
        torch.testing.assert_close(cache[:, :, -1], s.cache[k][:, :, -1], rtol=0, atol=0)
    ref_edges = fixed.captured_edges
    assert ref_edges == s.program.captured_edges

    results = {}
    rng = random.Random(131)
    for count in (1,32):
        # Preserve the full HF prefix for the static control and the matching
        # shorter prefix for generation. Reset the cursor before each timed
        # sample; all suffix slots are overwritten by their actual producers.
        active = 257-count
        # The first output comes from the completed prefill. Each timed replay
        # feeds the sampled token back to generate a subsequent output.
        last = s.prefill(ids[:active-1]).clone()
        arms = ["fixed", "generation", "until_eos"]
        gpu = {k: [] for k in arms}
        host = {k: [] for k in arms}
        wall = {k: [] for k in arms}
        for r in range(6+rounds):
            rng.shuffle(arms)
            for arm in arms:
                s.cursor.fill_(active-1)
                s.tokens.copy_(last)
                s.rotary_row.copy_(s.rotary[active-1])
                s.next_position = active-1
                begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                torch.cuda.synchronize()
                tick = time.perf_counter_ns()
                if arm == "until_eos":
                    actual = s.decode_until_eos(count, timing_events=(begin, end))
                    assert actual.numel() == count
                else:
                    begin.record()
                    if arm == "fixed":
                        for _ in range(count):
                            fixed.graph.replay()
                    else:
                        s.decode(count)
                    end.record()
                submitted = time.perf_counter_ns()
                end.synchronize()
                finished = time.perf_counter_ns()
                if r >= 6:
                    gpu[arm].append(begin.elapsed_time(end) / count)
                    host[arm].append((submitted-tick)/1e3/count)
                    wall[arm].append((finished-tick)/1e6/count)
        med = {k: statistics.median(v) for k,v in gpu.items()}
        print(f"{count} steps, event ms/token {med}", flush=True)
        results[count] = dict(event_ms_per_token=gpu, host_call_us_per_token=host, wall_ms_per_token=wall,
                              median_ms_per_token=med)
    return dict(rounds=rounds, batch=1, fixed_context=256, graph_edges=ref_edges, cases=results)


def fixed_continuation(session):
    # Check the first step past the 512-position merge boundary on identical KV.
    ids = prompt(512)
    session.reset(ids)
    current = session.decode(1, copy=True)
    cfg = session.model.config.to_dict()
    ir = llama_program(cfg, 1, 513)
    schedule = select(llama_program(cfg, 1, 256), None, 90)
    profile = {"workloads": [dict(signature=signature(ir), schedule=schedule, sm=90)]}
    plan = compile_llama(cfg, 1, 513, sm=90, schedule_profile=profile)
    prefix = [(session.cache[f"k.{i}"][:, :, :512], session.cache[f"v.{i}"][:, :, :512])
              for i in range(plan["model"]["layers"])]
    fixed = CompiledDecode(plan, session.model, prefix)
    fixed.capture(current)
    token = session.decode(1).item()
    assert token == fixed.outputs["tokens"].item()
    mae = errors(session.program.outputs["logits"], fixed.outputs["logits"])[0]
    assert mae < 0.01
    return dict(context=513, fixed_token=token, logits_relative_mae=mae)


def extended(model):
    cases = []
    for length,count in ((11,1025), (8193,33)):
        session = GenerationSession(model, length+count)
        ids = prompt(length)
        first = session.prefill(ids).clone()
        # Record on the session stream after prefill has finished. Read back
        # only after the end event so reporting excludes the token transfer.
        start,end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        torch.cuda.synchronize()
        start.record()
        tokens = session.decode(count)
        end.record()
        end.synchronize()
        ms = start.elapsed_time(end)
        tokens = tokens.clone()
        assert tokens.numel() == count and session.cursor.item() == length+count
        reference_input = torch.cat((ids.cuda(), first, tokens[:-1]))[None]
        ref = model(reference_input, logits_to_keep=1, use_cache=False)
        error = errors(session.program.outputs["logits"], ref.logits[:, -1])[0]
        assert error < 0.1 and tokens[-1] == session.program.outputs["logits"].argmax()
        torch.testing.assert_close(session.prefill(ids), first)
        split = count//2
        again = torch.cat((session.decode(split), session.decode(count-split)))
        torch.testing.assert_close(again, tokens, atol=0, rtol=0)
        case = dict(prompt=length, tokens=count, decode_ms=ms, decode_ms_per_token=ms/count,
                    final_logits_relative_mae=error, final_hf_top1=bool(tokens[-1]==ref.logits.argmax()))
        print(case, flush=True)
        cases.append(case)
        del session
    return cases


def check_eos(model):
    ids = prompt(1)
    eos = model(ids[None].cuda(), logits_to_keep=1).logits.argmax().item()
    session = GenerationSession(model, 256, replay_block=1, eos_token_ids=[eos, ids[0].item()])
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    session.reset(ids)  # A prompt ending in an EOS ID must still produce a first output.
    assert session.decode_until_eos(timing_events=(begin, end)).tolist() == [eos]
    assert session.next_position == 1 and begin.elapsed_time(end) > 0
    first = session.prefill(ids)
    assert first.item() == eos
    assert session.decode_until_eos(32).numel() == 0 and session.cursor.item() == 1
    ids = prompt(31)
    session.prefill(ids)
    expected = session.decode(7, copy=True)
    session.prefill(ids)
    assert session.decode_until_eos(0).numel() == 0
    actual = session.decode_until_eos(7)
    assert actual.numel() == 7 and session.cursor.item() == 38
    torch.testing.assert_close(actual, expected)
    # An open-ended continuation after a bounded one must replace its limit.
    session.prefill(prompt(248))
    first_part = session.decode_until_eos(3)
    tail = session.decode_until_eos()
    assert len(first_part) == 3 and len(tail) == 5 and session.next_position == 256
    assert session.decode_until_eos().numel() == 0
    print("Conditional graph passed prompt EOS, first-output EOS, zero steps and the length limit", flush=True)
    return dict(stop_ids=[eos, 128000], early_steps=1, after_first_eos=0, limit_steps=actual.numel())


@torch.inference_mode()
def main(args):
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"":"cuda"},
                                                attn_implementation="sdpa").eval()
    session = GenerationSession(model, 4096)
    records = [numerical(session,n,s) for n,s in ((1,4),(31,5),(255,4),(512,3),(2051,4),(3,3))]
    continuation = fixed_continuation(session)
    if sum(r["hf_top1"].count(False) for r in records) > 1:
        raise AssertionError("Multiple greedy choices diverged from the HF reference")
    session.reset(prompt(7))
    with torch.cuda.stream(torch.cuda.Stream()):
        continued = session.decode(3)
    expected = continued.cpu().tolist()
    session.reset(prompt(7))
    assert session.decode(3).tolist() == expected
    del session
    stops = check_eos(model)
    timings = paired(model, args.rounds)
    long = extended(model) if args.extended else []
    if args.verify_lengths:
        session = GenerationSession(model, replay_block=1)
        for n in args.verify_lengths:
            long.append(numerical(session, n, min(4, session.capacity-n+1)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(checkpoint=args.model.name, gpu=torch.cuda.get_device_name(),
                                           torch=torch.__version__, numerical=records, fixed_continuation=continuation,
                                           eos=stops, extended=long, timings=timings),indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extended", action="store_true", help="Check a long prompt and a 1,025-token continuation")
    parser.add_argument("--verify-lengths", nargs="+", type=int,
                        help="Additional HF comparisons on the deployed full-capacity decoder")
    parser.add_argument("--rounds", type=int, default=41)
    main(parser.parse_args())
