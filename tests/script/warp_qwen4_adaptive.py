"""Reopen key loading and terminal scoring after pipeline placement, then test text endings."""

import argparse
import json
import random
import sys
from dataclasses import replace
from pathlib import Path

import torch
from tokenizers import Tokenizer
from warp_qwen4_greedy import (
    FACTORY,
    LENGTHS,
    fingerprint,
    measure,
    name,
    prompts,
    reference,
)
from warp_qwen4_pipeline import capture

sys.path.insert(0, str(FACTORY))
from inst_evolve import digest, save
from qwen4 import adaptive, pipeline
from qwen4.converge import confirmed, ratio
from qwen4.prefix import Rewind, shared_prefixes
from qwen4.runtime import MAX_CONTEXT, Decoder
from qwen4.tune import read
from qwen4.weights import load


def probes(p):
    """Joint controls separate the benefit of rolling reads from the alternative scan."""
    row = replace(p, lanes=16)
    yield row
    yield replace(row, overlap=False)
    yield replace(row, expanded=False)
    yield replace(row, interleave=True)
    yield replace(row, grid=264, ceiling=0)
    for limit in (-1, 100, 108, 116, 124, 132):
        for precision in (1, 2):
            yield replace(row, limit=limit, precision=precision, pdl=True)
    yield replace(row, limit=-1)
    yield replace(p, limit=-1, pdl=True)


def proposals(p, seen, rng, width):
    choose = rng.choice
    for _ in range(width * 20):
        arm = p
        for axis in rng.sample(range(6), choose((1, 2, 2, 3))):
            if axis == 0:
                arm = replace(
                    arm,
                    limit=choose((-1, 100, 112, 120, 128, 136, 144)),
                    precision=choose((1, 2)),
                )
            elif axis == 1:
                arm = replace(
                    arm,
                    grid=choose((256, 264, 384, 396, 512, 528)),
                    threads=choose((128, 256)),
                )
            elif axis == 2:
                arm = replace(
                    arm,
                    warps=choose((2, 4, 8, 16)),
                    read=choose((0, 1)),
                    pdl=choose((True, False)),
                )
            elif axis == 3:
                arm = replace(
                    arm,
                    queues=choose((1, 2, 4, 8)),
                    blocks=choose((132, 264, 528)),
                    prefix=choose((0, 1, 2)),
                )
            elif axis == 4:
                arm = replace(
                    arm,
                    interleave=choose((False, True)),
                    expanded=choose((False, True)),
                    ceiling=choose((0, 96, 112, 128, 144, 160)),
                )
            else:
                arm = replace(
                    arm,
                    seeds=choose((64, 128, 256, 384, 512)),
                    seed_warps=choose((2, 4, 8)),
                )
        if name(arm) in seen:
            continue
        seen.add(name(arm))
        yield arm
        width -= 1
        if not width:
            return


def initialize(args):
    torch.set_num_threads(4)
    r = read(args.parent)
    ck = fingerprint(
        json.loads((args.model / "model.safetensors.index.json").read_text())
    )
    if (
        ck != r["checkpoint"]
        or r["config"]["pipeline"] != pipeline.version()
        or r["validation"]["search"]
        != digest({k: v for k, v in r.items() if k not in ("validation", "adaptive")})
        or bool(args.controls) != ("adaptive" in r)
    ):
        raise ValueError("Changed model or pipeline")
    if args.output.resolve() == args.parent.resolve():
        raise ValueError("Store the new search separately")
    model = Decoder(load(args.model), MAX_CONTEXT)
    torch.cuda.empty_cache()
    c = adaptive.Compiler(model)
    initial = adaptive.Placement(**r["validation"]["placements"][-1])
    c.prepare([initial, replace(initial, limit=-1)])
    base = model.install(r["policy"])
    c.view.index_lib = model.index_lib
    c.view.flow_workspace = model.flow_workspace
    points = r["config"]["groups"][-1]
    inputs = {n: x for n, x in prompts(args.model, LENGTHS).items() if n in points}
    snaps = shared_prefixes(model, args.prefix_bank, inputs, ck, 64, offload=True)
    props = torch.cuda.get_device_properties(0)
    cfg = {
        "device": props.name,
        "uuid": str(props.uuid),
        "backend": adaptive.version(),
        "parent": digest(r),
        "seed": args.seed,
        "gain": args.gain,
        "patience": args.patience,
        "width": args.width,
        "confirm": args.confirm,
    }
    return r, c, base, snaps, initial, cfg


def control_plans(report, seed):
    """Price each mechanism after qualification against the actual deployment schedule."""
    from qwen4.selection import pipeline_plans
    from warp_qwen4_pipeline import controls

    _, selection, _ = pipeline_plans(report)
    p = adaptive.Placement(**selection[-1])
    state = report["states"][str(len(selection) - 1)]
    shape = (p.group, p.terms) if p.group else state["shape"]
    if digest(seed) != report["config"]["parent"]:
        raise ValueError("Different starting point")
    plans = controls(p, *shape)
    plans.update(
        parent=adaptive.Placement(**seed["qualification"]["placements"][-1]),
        wide=replace(p, limit=0),
        always=replace(p, limit=-1),
        early=replace(p, overlap=not p.overlap),
        expanded=replace(p, expanded=not p.expanded),
        digits=replace(p, precision=3 - p.precision),
    )
    return plans


def reprice(args):
    r, c, base, snaps, _, cfg = initialize(args)
    plans = control_plans(r, read(args.controls))
    graphs, errors = capture(c, r["policy"][-1][1], plans, False)
    if errors:
        raise ValueError(errors)
    refs = {n: reference(c.model, base, s, 64) for n, s in snaps.items()}
    rows = measure(
        c, graphs, snaps, refs, 64, 9, random.Random(117), verify=True, queue_stats=True
    )
    save(
        args.output,
        {
            "parent": digest(r),
            "uuid": cfg["uuid"],
            "plans": {k: v.record() for k, v in plans.items()},
            "rows": rows,
        },
    )


def search(args):
    r, c, base, snaps, initial, cfg = initialize(args)
    options = r["policy"][-1][1]
    model = c.model
    refs = {n: reference(model, base, s, 64) for n, s in snaps.items()}
    out = {
        "config": cfg,
        "rounds": [],
        "seen": [name(initial)],
        "best": initial.record(),
        "stale": 0,
    }
    if args.resume:
        out = read(args.output)
        if out["config"] != cfg:
            raise ValueError("Changed search configuration")
    while out["stale"] < args.patience and len(out["rounds"]) < args.rounds:
        j = len(out["rounds"])
        p = adaptive.Placement(**out["best"])
        rng = random.Random(args.seed + j)
        batch = (
            proposals(p, set(out["seen"]), rng, args.width) if j else probes(initial)
        )
        candidates = {name(a): a for a in batch}
        graphs, fail = capture(c, options, dict(incumbent=p, **candidates), False)
        print("screen", j, len(graphs) - 1, "rejected", fail, flush=True)
        # Include a complete sequence for the data-dependent queue even at screening.
        ns = list(snaps)
        points = ns if j == 0 else [ns[j % len(ns)]]
        screen = measure(c, graphs, {n: snaps[n] for n in points}, refs, 64, 3, rng)
        ordered = sorted(
            (k for k in graphs if k != "incumbent"), key=lambda k: ratio(screen, k)
        )
        finalists = ordered[:2]
        confirm = measure(
            c,
            {k: graphs[k] for k in ("incumbent", *finalists)},
            snaps,
            refs,
            64,
            args.confirm,
            rng,
            verify=True,
        )
        winner = min(
            (k for k in finalists if confirmed(confirm, k, args.gain)),
            key=lambda k: ratio(confirm, k),
            default=None,
        )
        out["rounds"].append(
            {
                "incumbent": p.record(),
                "plans": {k: v.record() for k, v in candidates.items()},
                "rejected": fail,
                "screen": screen,
                "confirmation": confirm,
                "promotion": winner,
            }
        )
        out["seen"].extend(candidates)
        if winner:
            out.update(best=candidates[winner].record(), stale=0)
        else:
            out["stale"] += 1
        print(
            "decision",
            j,
            winner,
            out["stale"],
            confirm[str(max(snaps))]["median_ms"],
            flush=True,
        )
        save(args.output, out)
        del graphs
    if out["stale"] >= args.patience:
        out["stop"] = "plateau"
        save(args.output, out)


def variants(parent, winner):
    trials = {"incumbent": parent, "winner": winner}
    choices = [
        replace(winner, limit=0),
        replace(winner, lanes=0),
        replace(winner, overlap=False),
        replace(winner, pdl=not winner.pdl),
    ]
    for limit in (96, 108, 116, 124, 132):
        choices.append(replace(winner, limit=limit))
    for arm in choices:
        if arm not in trials.values():
            trials[name(arm)] = arm
    return trials


def decide(cases, gain):
    # Require paired gains on the original sweep and on all cases together.
    # confirmed() also checks the per-input regression limit.
    rows = {i: case["row"] for i, case in enumerate(cases)}
    plain = {i: v for i, v in rows.items() if not cases[i]["ending"]}
    viable = [
        k
        for k in rows[0]["samples"]
        if k != "incumbent" and confirmed(rows, k, gain) and confirmed(plain, k, gain)
    ]
    return min(viable, key=lambda k: ratio(plain, k), default="incumbent")


def qualify(args):
    r, c, base, snaps, parent, cfg = initialize(args)
    result = read(args.qualify)
    if (
        result["config"]["parent"] != digest(r)
        or result["config"]["backend"] != adaptive.version()
        or result["stop"] != "plateau"
    ):
        raise ValueError("Incomplete search or mismatched archive")
    model = c.model
    tok = Tokenizer.from_file(str(args.model / "tokenizer-compat/tokenizer.json"))
    endings = [
        tok.encode(t, add_special_tokens=False).ids
        for t in json.loads(args.suffixes.read_text())
    ]
    if not endings or any(not 0 < len(ids) <= 32 for ids in endings):
        raise ValueError("Expected 1–32 token endings")
    plans = variants(parent, adaptive.Placement(**result["best"]))
    graphs, fail = capture(c, r["policy"][-1][1], plans, False)
    if fail:
        raise ValueError(fail)
    rng = random.Random(args.seed + 529)
    cases = []
    for n, snap in snaps.items():
        for ids in [[]] + endings if n in (min(snaps), max(snaps)) else [[]]:
            length = n + len(ids)
            steps = 32 if ids else 64
            snap.rewind(model)
            model.schedule = base
            if ids:
                model.state["history"][n + 2 : length + 2].copy_(
                    torch.tensor(ids, dtype=torch.int, device="cuda")
                )
                model.state["position"][1] = length
                model.run(len(ids))
            first = int(model.state["history"][length + 2])
            s = Rewind(model, offload=True)
            refs = reference(model, base, s, steps)
            row = measure(
                c,
                graphs,
                {length: s},
                {length: refs},
                steps,
                args.confirm,
                rng,
                verify=True,
                queue_stats=True,
            )[str(length)]
            cases.append(
                {
                    "prefix": n,
                    "ending": ids,
                    "steps": steps,
                    "tokens": [first] + refs[1].float().argmax(1).tolist(),
                    "norm": refs[0].float().norm(dim=1).tolist(),
                    "row": row,
                }
            )
            print(
                "transfer",
                n,
                len(ids),
                {k: round(v, 5) for k, v in row["median_ms"].items()},
                flush=True,
            )
    choice = decide(cases, args.gain)
    review = {
        "config": cfg,
        "search": result,
        "plans": {k: p.record() for k, p in plans.items()},
        "samples": cases,
        "endings": endings,
        "selected": choice,
    }
    r["adaptive"] = review
    review["checksum"] = digest(review)
    save(args.output, r)
    print("selected", choice, plans[choice])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prefix-bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--qualify", type=Path)
    mode.add_argument(
        "--controls",
        type=Path,
        help="Use the qualified policy as --parent and the initial repair archive here",
    )
    parser.add_argument("--suffixes", type=Path, default=FACTORY / "qwen4/holdout.json")
    parser.add_argument("--seed", type=int, default=68321)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--width", type=int, default=9)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--gain", type=float, default=0.0005)
    parser.add_argument("--confirm", type=int, default=7)
    args = parser.parse_args()
    if min(args.rounds, args.width, args.patience, args.confirm) < 1:
        parser.error("Invalid budget")
    if args.controls:
        reprice(args)
    elif args.qualify:
        qualify(args)
    else:
        search(args)
