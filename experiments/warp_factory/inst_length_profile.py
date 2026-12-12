"""Trace the deployed graph bodies at live decode positions, outside the latency benchmark."""

import argparse
from collections import Counter
import copy
from functools import partial
from pathlib import Path
import statistics
import tempfile

import torch
from transformers import AutoModelForCausalLM

from inst_bench import instrument, trace_summaries
from inst_donors import lower
from inst_evolve import observation, save
from inst_generation import ATTENTION_LINKS, GenerationSession
from inst_ir import model_shape
from inst_length import resolve_policy
from inst_length_tune import rewind
from profile_plan import build_tracer, check


def profile_loops(session, body, length, first, replays):
    """Probe consumer waits in a separate capture. Keep timers out of latency samples."""
    targets = [m for m in body.macros if m.get("tile_loops")]
    if not targets or not body.plan["generation"]["kv_regions"]:
        raise ValueError("Tile probes need a split graph with a live layout and compiler-owned warps")
    probe = copy.copy(body)
    probe.graph = None
    probe.calls = list(body.calls)
    buffers = dict(body.buffers)
    groups = {}
    lib = lower.compile_many([dict(m, profile_tiles=True) for m in targets],
                             body.plan["model"], 1, session.capacity)
    for m in targets:
        regions = m["attrs"]["kv_regions"]
        if len(regions) != 1:
            raise ValueError("Measure each tile layout in its own graph body")
        r = regions[0]
        program, = m["tile_loops"]
        warps = program["loop"]["compute_warps"]
        blocks = body.plan["model"]["heads"]//r["y"] * r["splits"]
        data = buffers["cycles", m["id"]] = torch.zeros((blocks*warps, 2), device="cuda", dtype=torch.int64)
        probe.calls[body.order.index(m["id"])] = partial(lib.run, m, buffers)
        count = length//(r["z"]*r["t"])+1
        device = torch.cuda.get_device_properties(0)
        loop = dict(program["loop"], shared_limit=device.shared_memory_per_block_optin,
                    thread_limit=device.max_threads_per_block)
        site = dict(key=r["name"], role=m["kind"], loop=loop, current=program["plan"]["choice"],
                    tiles_per_cta=count/min(count, r["splits"]), **program["frontiers"])
        groups.setdefault(site["key"], (site, [], []))[1].append(data)
    rewind(session, length, first)
    probe.capture(replay=False)
    for _ in range(replays):
        rewind(session, length, first)
        probe.graph.replay()
        for site, counters, samples in groups.values():
            # Equal weight per active consumer warp. Inactive blocks never record.
            data = torch.cat(counters)
            samples.append(data[data[:, 1] > 0].double().mean(0).tolist())
    measured = []
    for site, _, samples in groups.values():
        wait, total = map(statistics.median, zip(*samples))
        trips = site.pop("tiles_per_cta")
        measured.append(dict(site, profile=dict(tiles_per_cta=trips, wait_cycles=wait,
                                                loop_cycles=total, samples=samples)))
        print(length, site["key"], f"consumer wait {wait/total:.2%}", flush=True)
    return measured


@torch.inference_mode()
def main(args):
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": "cuda"}, attn_implementation="sdpa").eval()
    policy = resolve_policy(model_shape(model.config.to_dict()),
                            args.capacity or model.config.max_position_embeddings, args.kv_policy,
                            worker_owned=args.attention_link == "queue",
                            use_range=args.attention_link == "auto" and not (args.unstaged or args.tile_waits))
    if policy == "auto" and (args.tile_waits or args.unstaged):
        raise ValueError("Select a live layout with --kv-policy to profile tile placement")
    if args.unstaged or args.tile_waits:
        if not isinstance(policy, dict):
            policy = dict(dispatch="graph", regions=[[1, policy]] if isinstance(policy, str) else policy)
        if args.attention_link != "auto":
            policy = dict(policy, attention_link=args.attention_link)
    if args.unstaged:
        # Discard previous movement decisions, retaining only arithmetic
        # geometry and inter-grid connections for a cold placement search.
        reset = {}
        for _, name in policy["regions"]:
            old = policy.get("composition", {}).get(name, {})
            keep = {k: old[k] for k in ("compute_warps", "cut", "issue") if k in old}
            reset[name] = dict(keep, copy="sync", slots=1, producer_warps=0)
        policy = dict(policy, composition=reset)
    s = GenerationSession(model, args.capacity, kv_policy=policy,
                          attention_link=args.attention_link, replay_block=1)
    if not 1 <= min(args.lengths) <= max(args.lengths) < s.capacity:
        raise ValueError("Reserve at least one position after the longest prefix")
    tracer = build_tracer()
    check(tracer, tracer.attach())
    report = dict(checkpoint=args.model.name, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  generation=s.plan["generation"], policy=policy, seed=args.seed, results={})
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
            row = report["results"][length] = dict(median_us=medians, samples=samples)
            if args.tile_waits:
                observed = observation(dict(timeline=trace, macro_count=len(runner.macros),
                                            instruction_count=runner.plan["instruction_count"],
                                            plan_sha256=runner.plan_sha), runner.plan, (Path(tmp)/"decode.tsv").read_text())
                observed["tile_loops"] = profile_loops(s, body, length, first, args.replays)
                row["observation"] = observed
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
    parser.add_argument("--tile-waits", action="store_true", help="Collect input for the warp placement search")
    parser.add_argument("--unstaged", action="store_true", help="Start with synchronous reads and no lookahead")
    args = parser.parse_args()
    if args.replays < 1:
        parser.error("A positive number of replays is required")
    main(args)
