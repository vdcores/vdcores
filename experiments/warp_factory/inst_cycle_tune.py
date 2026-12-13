"""Budgeted search over a complete autoregressive cycle with exact paired replays."""

import argparse
import gc
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import inst_misc
import torch
from inst_cycle import cycle_ir, sites
from inst_cycle_search import ACTIONS, effects, propose, select, trials
from inst_donors import lower
from inst_evolve import digest, save
from inst_generation import compile_generation, macro_provider
from inst_ir import model_shape
from inst_length import CATALOG, load_policy
from inst_length_tune import measure, rewind, variant
from inst_range_tune import RESULTS, Prefix, points, read
from inst_resource_tune import model_sessions
from inst_runtime import inst_dense
from transformers import AutoModelForCausalLM


def archive(report):
    if "selection" in report:
        previous = dict(selection=report.pop("selection"), holdout=report.pop("holdout"))
        if "replay" in report:
            previous["replay"] = report.pop("replay")
        report.setdefault("past", []).append(previous)


def compile_arm(control, policy):
    p = compile_generation(control.model.config.to_dict(), control.capacity, kv_policy=policy)
    lists = {}
    for m in p["macros"]:
        if m["kind"] == "dense":
            spec = inst_dense.DenseSpec.from_attrs(m["attrs"])
            lists[spec] = dict(dense=m["insts"], dense_reduce=[])
    inst_dense.compile_many(lists, instruction_lists=lists)
    for name, source in [("donor", lower), ("misc", inst_misc)]:
        macros = [m for m in p["macros"] if macro_provider(m) == name]
        source.compile_many(macros, p["model"], 1, control.capacity)


def locality(session):
    """Observe producer and next-iteration consumer outside the timer."""
    placements = session.program.dense_lib.placements
    if len(placements) != 2:
        return []
    endpoints = [m for m in session.program.plan["macros"] if m["kind"] == "dense"]
    first_spec = inst_dense.DenseSpec.from_attrs(endpoints[0]["attrs"])
    last_spec = inst_dense.DenseSpec.from_attrs(endpoints[-1]["attrs"])
    if first_spec not in placements or last_spec not in placements:
        return []
    first, last = placements[first_spec], placements[last_spec]
    if first.shape != last.shape:
        return []
    rewind(session, 128, torch.tensor([128], device=session.device))

    def owners(buf):
        sm, order = buf.tolist()
        if sorted(order) != list(range(len(order))):
            raise AssertionError("Lost or duplicated a required tile")
        return [x for _, x in sorted(zip(order, sm, strict=True))]

    pairs = []
    session.decode(1)
    for _ in range(3):
        producer = owners(last)
        session.decode(1)
        consumer = owners(first)
        matches = sum(a == b for a, b in zip(producer, consumer, strict=True))
        pairs.append(dict(producer=producer, consumer=consumer, matches=matches))
    return pairs


def profile(s):
    body = s.program
    stats = {}
    for name, b in sites(body.plan).items():
        if b["kind"] == "dense":
            stats[name] = body.dense_resources[str(b["ids"][-1])]
    owners = []
    for spec, buf in body.dense_lib.placements.items():
        sm, order = buf.tolist()
        assert sorted(order) == list(range(len(order)))
        if spec.residency.startswith("ranked"):
            assert sorted(range(len(order)), key=order.__getitem__) == sorted(
                range(len(sm)), key=sm.__getitem__
            )
        owners.append(
            dict(sm=sm, order=order, unique=len(set(sm)), mode=spec.residency, shape=[spec.rows, spec.cols])
        )
    return dict(
        resources=stats,
        workers=owners,
        locality=locality(s),
        moves=body.plan["generation"].get("packet_moves", []),
        launches=len(body.macros),
        edges=dict(body.captured_edges),
    )


def evaluate(control, base, arms, lengths, steps, repeats, seed, jobs, prefix):
    policies = {name: dict(base, cycle_schedule=opts) for name, opts in arms.items()}
    with ThreadPoolExecutor(jobs) as workers:
        list(workers.map(lambda x: compile_arm(control, x), policies.values()))
    sessions = {"incumbent": control}
    for name, policy in policies.items():
        print("Capture", name, flush=True)
        sessions[name] = variant(control, policy)
    rows = measure(sessions, lengths, steps, repeats, seed, exact=True, check_cache=True, prefix=prefix)
    stats = {k: profile(s) for k, s in sessions.items()}
    return dict(seed=seed, steps=steps, measurements=rows, profiles=stats, exact=True)


@torch.inference_mode()
def run(args):
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": "cuda"}, attn_implementation="sdpa"
    ).eval()
    shape = model_shape(model.config.to_dict())
    size = {64: "1b", 128: "8b"}[shape["head_dim"]]
    base = load_policy(RESULTS / f"inst-joint-{size}-h100.json.gz", shape)
    capacity = 131072
    props = torch.cuda.get_device_properties(0)
    control = model_sessions(model, capacity, base)
    index = sites(control.plan)
    report = dict(
        model=shape,
        capacity=capacity,
        checkpoint=args.model.name,
        control=base,
        sites=index,
        gpu=props.name,
        sms=props.multi_processor_count,
        history=[],
    )
    if args.resume:
        r = read(args.output)
        if any(r[k] != v for k, v in report.items() if k != "history"):
            raise ValueError("Incompatible checkpoint")
        report = r
    report["ir"] = cycle_ir(model.config.to_dict(), control.plan)
    if args.trace:
        trace = read(args.trace)
        if (
            trace["checkpoint"] != report["checkpoint"]
            or trace["gpu"] != report["gpu"]
            or trace["policy"] != base
        ):
            raise ValueError("Incompatible trace")
        report["trace"] = trace["results"]
    report["catalog"] = CATALOG
    report["approaches"] = ACTIONS
    report["critical_us"] = {}
    for k, site in index.items():
        if site["kind"] == "dense":
            label = "dense/" + control.plan["macros"][site["ids"][0]]["attrs"]["role"]
            samples = [r["median_us"][label] for r in report.get("trace", {}).values()]
            report["critical_us"][k] = mean(samples) if samples else site["bytes"] * len(site["ids"]) / 3.35e6
    lengths = [128, 1024, 4096, 16384]
    done = len(report["history"])
    rounds = done + args.extend if args.extend is not None else args.rounds
    report["screen"] = dict(seed=args.seed, steps=4, width=args.width, lengths=lengths, repeats=args.repeats)
    prefix = Prefix(control, lengths, 4, args.seed) if done < rounds else None
    for i in range(done, rounds):
        batch = propose(report, args.width, args.seed + i)
        if not batch:
            break
        print("Epoch", i, batch, flush=True)
        entry = evaluate(control, base, batch, lengths, 4, args.repeats, args.seed + i, args.jobs, prefix)
        archive(report)
        report["history"].append(dict(entry, arms=batch))
        report["effects"] = effects(report)
        save(args.output, report)
        gc.collect()
    if args.search_only:
        return
    del prefix
    seed = args.seed + 10000 + len(report["history"])
    arms = {digest(arm)[:12]: arm for _, arm, _ in trials(report)[: args.finalists]}
    if not arms:
        raise ValueError("No measured candidates")
    steps = args.steps
    # Include spans that switch compiled graph bodies mid-decode.
    cuts = [start - 1 - steps // 2 for start, _ in base["regions"][1:]]
    lengths = sorted(set(points(capacity, steps) + [128] + [n for n in cuts if 1 <= n <= capacity - steps]))
    print("Validate", arms, flush=True)
    holdout = evaluate(control, base, arms, lengths, steps, args.confirm, seed, args.jobs, None)
    archive(report)
    report["holdout"] = dict(holdout, arms=arms)
    report["selection"] = select(report, arms, holdout["measurements"])
    save(args.output, report)
    print(report["selection"]["name"], report["selection"]["scores"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--trace", type=Path)
    p.add_argument("--width", type=int, default=6)
    p.add_argument("--rounds", type=int, default=12, help="Total search epochs, including resumed epochs")
    p.add_argument("--extend", type=int, help="Run this many new epochs on a saved population")
    p.add_argument("--search-only", action="store_true")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--confirm", type=int, default=7)
    p.add_argument("--finalists", type=int, default=3)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=89431)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if (
        min(args.jobs, args.width, args.steps, args.repeats, args.confirm, args.finalists) < 1
        or args.steps > 1024
    ):
        p.error("Use positive budgets and at most 1024 decode steps")
    if args.extend is not None and (not args.resume or args.extend < 0):
        p.error("--extend needs --resume and a nonnegative additional epoch count")
    run(args)
