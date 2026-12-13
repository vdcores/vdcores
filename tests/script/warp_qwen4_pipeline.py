"""Measure joint warp placements with a frozen numerical contract and causal prefixes."""

import argparse
import json
import random
import sys
from dataclasses import replace
from pathlib import Path

import torch
from warp_qwen4_greedy import (
    FACTORY,
    LENGTHS,
    fingerprint,
    measure,
    name,
    prompts,
    reference,
)

sys.path.insert(0, str(FACTORY))
from inst_evolve import digest, save
from qwen4 import greedy, pipeline, repair
from qwen4.converge import confirmed, ratio
from qwen4.cuda import InfeasiblePlacement, flow_version
from qwen4.pipeline import Move, Placement
from qwen4.prefix import shared_prefixes
from qwen4.runtime import MAX_CONTEXT, Decoder
from qwen4.selection import resolve
from qwen4.tune import read
from qwen4.weights import load


def edit(p, *moves, drop=(), **kw):
    by_site = {m.site: m for m in p.moves if m.site not in drop}
    by_site.update((m.site, m) for m in moves)
    return replace(p, moves=tuple(by_site.values()), **kw)


def anchors(p):
    """Cover the two extremes and the interior of each stream's issue interval."""
    final = Move("cyclic", 3, 12, count=4)
    a = Move("warp32", 1, 4, "odd", reverse=True)
    b = Move("warp16", 1, 4, "even", reverse=True)
    w = {"writer": 15, "slot": 3, "send": 3, "forward": 1}
    for at in range(4):
        yield edit(p, replace(final, at=at))
    yield edit(p, a)
    yield edit(p, b)
    yield edit(p, a, b)
    yield edit(p, final, a, b)
    yield edit(p, final, a)
    yield edit(p, send=3, forward=1)
    yield edit(p, writer=15, slot=3)
    yield edit(p, **w)
    yield edit(p, final, a, **w)
    yield edit(p, final, a, b, **w)
    yield edit(p, final, a, b, Move("local", 2, 2, "odd", count=2), **w)


def controls(p, group, terms):
    """Reprice competition between barriers, queue policies and independent transfers."""
    jobs = {
        "incumbent": p,
        "atomic": replace(p, group=group, terms=terms, atomic=not p.atomic),
        "local": replace(p, tail="local"),
        "warp": replace(p, tail="warp", span=32),
        "pdl": replace(p, pdl=not p.pdl),
        "static": replace(p, moves=(), writer=-1, send=-1, forward=-1),
    }
    for prefix in (0, 1):
        for queues in (1, 8):
            jobs[f"queue{queues}_prefix{prefix}"] = replace(
                p, tail="queue", queues=queues, blocks=528, prefix=prefix
            )
    for m in p.moves:
        jobs["remove_" + m.site] = edit(p, drop=(m.site,))
    return jobs


def best_control(rows, plans, gain):
    """A faster measured alternative invalidates a provisional plateau."""
    eligible = [
        k
        for k, p in plans.items()
        if name(p) != name(plans["incumbent"]) and confirmed(rows, k, gain)
    ]
    return min(eligible, key=lambda k: ratio(rows, k), default=None)


def mutate(p, rng, shape):
    """Propose independent or coupled changes without depending on layer numbers."""
    pick = rng.choice
    axis = rng.randrange(8)
    if axis == 0:
        return replace(p, writer=pick(range(-1, 32)), slot=pick(range(4)))
    if axis == 1:
        return replace(p, send=pick((-1, 0, 1, 2, 3)), forward=pick((-1, 0, 1)))
    if axis == 2:
        return replace(
            p,
            pdl=pick((False, True)),
            prefix=pick((0, 1, 2)),
            queues=pick((1, 2, 4, 8)),
        )
    if axis == 3:
        return replace(
            p,
            two=pick(("", "local/linear/64", "global/linear/64", "local/paired/64")),
            one=pick(("local/paired/72", "local/paired/80", "global/linear/64")),
        )
    site = pick(("cyclic", "warp16", "warp32", "local"))
    if rng.randrange(8) == 0:
        return edit(p, drop=(site,))
    if site == "cyclic":
        group, terms = (p.group, p.terms) if p.group else shape
        if rng.randrange(3) == 0:
            group, terms = pick(
                ((2, 128), (4, 128), (4, 64), (8, 64), (8, 128), (16, 32))
            )
            p = replace(p, group=group, terms=terms, broadcast=pick((True, False)))
        n = 2048 // (group * terms)
        dist = pick((1, 1, 1, 2, 3, 4))
        return edit(
            p,
            Move(
                site,
                pick((n - 1, rng.randrange(n))),
                pick((4, 8, 12)) if dist == 1 else 4,
                count=pick((group, group, 1, 2)),
                kib=pick((8, 16, 32)),
                distance=dist,
            ),
        )
    width = 32 if site == "warp32" else 16
    count = pick((1, 2, 4)) if site == "local" else pick((1, 1, 1, 2))
    return edit(
        p,
        Move(
            site,
            pick((1, 1, 2) if site != "local" else range(4)),
            pick((1, 2, 4, 4)),
            pick(("even", "odd", "all")),
            pick((0, width - count, rng.randrange(width - count + 1))),
            count,
            pick((4, 8, 16, 32)),
            pick((False, True)),
        ),
    )


def propose(state, rng, width):
    current = Placement(**state["best"])
    if not state["rounds"]:
        return list(anchors(current))
    seen = set(state["seen"])
    plans = []

    def add(p):
        if name(p) not in seen:
            plans.append(p)
            seen.add(name(p))

    recent = next(r for r in reversed(state["rounds"]) if not r.get("control"))
    elite = sorted(recent["plans"], key=lambda k: ratio(recent["screen"], k))[:3]
    parents = [current] + [Placement(**recent["plans"][k]) for k in elite]
    for i in range(width * 10):
        p = current
        if i % 4 == 0:
            donor = rng.choice(parents[1:])
            p = edit(p, *donor.moves, writer=donor.writer, slot=donor.slot)
            add(p)
        elif i % 4 == 1 and current.moves:
            add(edit(p, drop=(rng.choice(current.moves).site,)))
        else:
            p = mutate(rng.choice(parents) if i % 3 else current, rng, state["shape"])
            if i % 2 or state["stale"]:
                p = mutate(p, rng, state["shape"])
            add(p)
        if len(plans) >= width:
            break
    return plans


def capture(compiler, options, plans, dense):
    values = list(plans.values())
    compiler.prepare(values)
    compiler.prepare_tiles(options, values)
    ready, errors = {}, {}
    for k, p in plans.items():
        try:
            ready[k] = compiler.programs(options, p)
        except InfeasiblePlacement as e:
            errors[k] = str(e)
    pipeline.flow.build({t[1] for s in ready.values() for t in s.values()})
    graphs = {}
    for k in ready:
        try:
            graphs[k] = ((0, compiler.capture(options, plans[k], dense)),)
        except InfeasiblePlacement as e:
            errors[k] = str(e)
    if "incumbent" not in graphs:
        raise RuntimeError(errors)
    return graphs, errors


def run(args):
    torch.set_num_threads(4)
    parent = read(args.parent)
    base = parent["qualification"]["placements"]
    check = fingerprint(
        json.loads((args.model / "model.safetensors.index.json").read_text())
    )
    if (
        parent["config"]["repair"] != repair.version()
        or parent["checkpoint"] != check
        or parent["config"]["selector"] != greedy.version()
        or parent["config"]["backend"] != flow_version()
    ):
        raise ValueError("Unmatched qualified seed")
    groups = parent["config"]["groups"]
    if [n for ns in groups for n in ns] != LENGTHS:
        raise ValueError("Changed length matrix")
    cfg = dict(
        backend=flow_version(),
        selector=greedy.version(),
        repair=repair.version(),
        pipeline=pipeline.version(),
        parent=digest(parent),
        groups=groups,
        promote_controls=True,
        **{
            k: getattr(args, k)
            for k in (
                "steps",
                "seed",
                "width",
                "repeats",
                "confirm",
                "gain",
                "patience",
            )
        },
    )
    policy = parent["validation"]["policy"]
    if args.resume:
        out = read(args.output)
        if out["checkpoint"] != check or out["policy"] != policy:
            raise ValueError("Changed search parent")
        if "validation" in out:
            resolve(out)
            if out["config"]["parent"] != cfg["parent"]:
                raise ValueError("Changed search parent")
            return
        if out["config"] != cfg:
            raise ValueError("Changed search configuration")
    else:
        out = {"checkpoint": check, "config": cfg, "policy": policy, "states": {}}
    prop = torch.cuda.get_device_properties(0)
    model = Decoder(load(args.model), MAX_CONTEXT)
    torch.cuda.empty_cache()
    c = pipeline.Compiler(model)
    plans = [Placement(**p) for p in base]
    c.precompile(policy, plans)
    original = model.install(policy)
    c.view.index_lib = model.index_lib
    c.view.flow_workspace = model.flow_workspace
    prompts_all = prompts(args.model, LENGTHS)
    for i in args.regions:
        points = groups[i]
        option = policy[i][1]
        raw = next(v for v in option["flow"].values() if v.get("link") == "carry")
        state = out["states"].setdefault(
            str(i),
            {
                "uuid": str(prop.uuid),
                "device": prop.name,
                "rounds": [],
                "seen": [name(plans[i])],
                "best": plans[i].record(),
                "shape": [raw["warps"], raw["terms"]],
                "stale": 0,
            },
        )
        if state["uuid"] != str(prop.uuid):
            raise ValueError("Cannot combine different devices within a search region")
        if state.get("controls"):
            continue
        snaps = shared_prefixes(
            model,
            args.prefix_bank,
            {n: prompts_all[n] for n in points},
            check,
            64,
            offload=True,
        )
        refs = {n: reference(model, original, snap, 64) for n, snap in snaps.items()}
        print("loaded region", i, points, flush=True)
        while True:
            while state["stale"] < args.patience and len(state["rounds"]) < args.rounds:
                j = len(state["rounds"])
                rng = random.Random(args.seed + i * 1009 + j)
                variants = {name(p): p for p in propose(state, rng, args.width)}
                if not variants:
                    raise RuntimeError("No distinct placements")
                trials = dict(incumbent=Placement(**state["best"]), **variants)
                graphs, rejected = capture(c, option, trials, i == 0)
                print(
                    "testing",
                    i,
                    j,
                    len(graphs) - 1,
                    "rejected",
                    len(rejected),
                    flush=True,
                )
                screen = measure(
                    c,
                    graphs,
                    {points[-1]: snaps[points[-1]]},
                    refs,
                    args.steps,
                    args.repeats,
                    rng,
                )
                candidates = sorted(
                    (k for k in graphs if k != "incumbent"),
                    key=lambda k: ratio(screen, k),
                )
                if not candidates:
                    raise RuntimeError(rejected)
                finalists = candidates[:2]
                confirmation = measure(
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
                    (k for k in finalists if confirmed(confirmation, k, args.gain)),
                    key=lambda k: ratio(confirmation, k),
                    default=None,
                )
                state["rounds"].append(
                    {
                        "incumbent": state["best"],
                        "plans": {k: variants[k].record() for k in candidates},
                        "rejected": rejected,
                        "screen": screen,
                        "confirmation": confirmation,
                        "promotion": winner,
                    }
                )
                state["seen"].extend(variants)
                if winner:
                    state.update(best=variants[winner].record(), stale=0)
                else:
                    state["stale"] += 1
                print(
                    "decision",
                    i,
                    j,
                    winner,
                    state["stale"],
                    confirmation[str(points[-1])]["median_ms"],
                    flush=True,
                )
                save(args.output, out)
                del graphs
            if state["stale"] < args.patience:
                break
            p = Placement(**state["best"])
            shapes = (p.group, p.terms) if p.group else state["shape"]
            ablations = controls(p, *shapes)
            ablations["parent"] = plans[i]
            graphs, fail = capture(c, option, ablations, i == 0)
            if fail:
                raise RuntimeError(fail)
            rows = measure(
                c,
                graphs,
                snaps,
                refs,
                64,
                args.confirm,
                random.Random(args.seed + 20319 + i + len(state["rounds"])),
                verify=True,
                queue_stats=True,
            )
            winner = best_control(rows, ablations, args.gain)
            if winner:
                state["rounds"].append(
                    dict(
                        control=True,
                        incumbent=state["best"],
                        plans={k: v.record() for k, v in ablations.items()},
                        confirmation=rows,
                        promotion=winner,
                    )
                )
                state.update(best=ablations[winner].record(), stale=0)
                state["seen"].extend(name(v) for v in ablations.values())
                save(args.output, out)
                print("reopening", i, winner, flush=True)
                del graphs
                continue
            state.update(
                stop="plateau",
                controls={
                    "plans": {k: v.record() for k, v in ablations.items()},
                    "rows": rows,
                },
            )
            print("controls", i, rows[str(points[-1])]["median_ms"], flush=True)
            save(args.output, out)
            del graphs
            break
        del refs, snaps
    finish(out, args.output)


def finish(out, path):
    # A qualified child signs its exact parent. Validate instead of rehashing
    # the parent with its own child in the digest.
    if "validation" in out or "adaptive" in out:
        resolve(out)
        save(path, out)
        return
    states = out["states"]
    if len(states) == len(out["policy"]) and all(
        s.get("stop") == "plateau" for s in states.values()
    ):
        plans = [states[str(i)]["best"] for i in range(len(states))]
        out["validation"] = {
            "placements": plans,
            "policy": out["policy"],
            "search": digest({k: v for k, v in out.items() if k != "validation"}),
        }
    save(path, out)


def merge(files, path):
    out = read(files[0])
    for f in files[1:]:
        other = read(f)
        if (
            any(out[k] != other[k] for k in ("config", "policy", "checkpoint"))
            or out["states"].keys() & other["states"].keys()
        ):
            raise ValueError("Incompatible or overlapping regions")
        out["states"].update(other["states"])
    finish(out, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--prefix-bank", type=Path)
    parser.add_argument(
        "--parent",
        type=Path,
        default=FACTORY / "results/inst-qwen4-repair-h100.json.gz",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--merge", type=Path, nargs="+")
    parser.add_argument(
        "--regions", type=int, nargs="+", choices=range(4), default=[3, 2, 1, 0]
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--seed", type=int, default=31821)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--width", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--confirm", type=int, default=7)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--gain", type=float, default=0.0006)
    args = parser.parse_args()
    if args.merge:
        merge(args.merge, args.output)
    else:
        if (
            not args.model
            or not args.prefix_bank
            or args.parent.resolve() == args.output.resolve()
        ):
            parser.error("Use a model, a prefix bank and a separate output")
        if (
            not 1 <= args.steps <= 64
            or min(args.rounds, args.width, args.confirm, args.repeats, args.patience)
            < 1
        ):
            parser.error("Invalid budget")
        run(args)
