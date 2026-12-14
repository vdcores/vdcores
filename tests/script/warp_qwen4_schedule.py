"""Profile, recompose and qualify anonymous warp instructions across full Qwen4 steps."""

import argparse
import json
import random
import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "experiments/warp_factory")
)
from inst_evolve import digest, save
from inst_frontier import assess, finalists
from inst_telemetry import calibrate, machine, profile
from qwen4 import flow, iteration, joint, repair, schedule
from qwen4.converge import ratio
from qwen4.cuda import InfeasiblePlacement
from qwen4.frontier import (
    expressions,
    feedback,
    feedback_off,
    key,
    overlay,
    physical_key,
    record,
    recover,
    registry,
)
from qwen4.iteration import Decoder
from qwen4.prefix import shared_prefixes, slices
from qwen4.runtime import MAX_CONTEXT, index_stage
from qwen4.schedule import Placement
from qwen4.selection import resolve
from qwen4.tune import read
from qwen4.weights import load
from tokenizers import Tokenizer
from warp_qwen4_greedy import FACTORY, LENGTHS, fingerprint, measure, prompts, reference
from warp_qwen4_joint import (
    checks,
    decision,
    expanded_inputs,
    finish,
    merge,
    shape,
    viable,
)
from warp_qwen4_pipeline import mutate


def candidates(c, state, cfg, seed, initial, obs, rng, audit):
    opt, p = state["options"], Placement(**state["best"])
    result = {}
    seen = set() if audit else set(state["seen"])
    seen.add(key(opt, p))
    number = len(state["rounds"])

    def add(family, kind, o, b, evidence=None):
        k = key(o, b)
        if k not in seen:
            result[k] = record(seed, o, b, family, kind, evidence)
            seen.add(k)

    if audit:
        # Isolate the unfused commit when checking the retirement control.
        q = feedback_off(p) if p.join == "fold" else p
        for kind, o, b in checks(
            opt, q, seed, initial, state["region"] == len(cfg["groups"]) - 1
        ):
            if p.join == "fold" and kind not in ("origin", "publish"):
                b = replace(
                    b,
                    repeat=p.repeat,
                    join=p.join,
                    entry_warps=p.entry_warps,
                    disjoint=p.disjoint,
                    broadcast_rows=p.broadcast_rows,
                    route=p.route,
                    ahead_pc=p.ahead_pc,
                    ahead=p.ahead,
                )
            add("control", kind, o, b)
        add("control", "serial", opt, feedback_off(p))
        for i in range(len(p.maps)):
            add(
                "control",
                f"remove{i}",
                opt,
                replace(p, maps=p.maps[:i] + p.maps[i + 1 :]),
            )
        return result
    propose = getattr(c, "expressions", expressions)
    for kind, b, info in propose(c, p, obs, state, rng):
        add(
            "lanes"
            if kind in ("parallel", "local", "staged")
            else "mapping"
            if kind in ("physical", "dynamic", "remote")
            else "cuts",
            kind,
            opt,
            b,
            info,
        )
    for kind, q in feedback(c.model, p, rng, number):
        add("iteration", kind, opt, q)
    for kind, v, info in registry(c, opt, obs, state, rng, cfg["width"]):
        add("registry", kind, v, p, info)
    # Mutate an independently retained parent from each measured structural
    # family, even when that parent failed to defeat the incumbent.
    for family, old in state["archive"].items():
        v, b = recover(seed, old["trial"])
        if family == "iteration":
            b = replace(
                b,
                broadcast_rows=rng.choice((1, 2, 4)),
                entry_warps=rng.randint(1, 16),
                repeat=rng.choice((2, 3, 4, 8)),
            )
        elif b.maps and family in ("lanes", "mapping", "cuts"):
            item = b.maps[-1]
            pl = dict(
                item["plan"],
                barrier=rng.choice(("named", "block")),
                copies=rng.choice((1, 2, 4, 8)),
            )
            b = overlay(p, dict(item, plan=pl))
        else:
            b = mutate(b, rng, shape(v, b))
        add(family, "revisit", v, b)
    for _ in range(5):
        q = mutate(p, rng, shape(opt, p))
        if state["stale"]:
            q = mutate(q, rng, shape(opt, q))
        add("transfer", "movement", opt, q)
    return result


def capture(c, trials, dense):
    c.prepare([p for opt, p in trials.values()])
    errors = {}
    sources = set()
    for k, (opt, p) in trials.items():
        try:
            opts, layout = c.layout(opt, p)
            # Preallocate only packet representations present in the immutable
            # parent. New copies of a whole expert set cannot fit the full cache.
            for pc, conf in layout.items():
                if conf.get("packet"):
                    w = c.model.actions["instructions"][int(pc)]["inputs"][0]
                    if (
                        w in c.model.weights
                        and (c.model.weights[w].data_ptr(), conf.get("band", 108))
                        not in c.model.packets
                    ):
                        raise InfeasiblePlacement("Unallocated immutable packet")
            flow.compose(c.view, opts, layout, sources)
            for raw, cfg in c.tiles(opt, p).values():
                code = repair.emit(c.view, raw, cfg, p)
                if code:
                    sources.add(code)
            sources.update(t[1] for t in c.programs(opt, p).values())
        except ValueError as exc:
            errors[k] = str(exc)
    flow.build(sources)
    sources.clear()
    for k, (opt, p) in trials.items():
        if k in errors or not p.maps:
            continue
        try:
            c.overlay(c.base(opt, p), p, sources)
        except ValueError as exc:
            errors[k] = str(exc)
    flow.build(sources)
    emitted = {}
    graphs = {}
    costs = {}
    for k, (opt, p) in trials.items():
        if k in errors:
            continue
        try:
            calls = c.calls(opt, p)
            live = [x for x in calls if not dense or not index_stage(x)]
            identity = physical_key(live)
            if p.repeat > 1:
                identity = digest([identity, physical_key(iteration.chain(c, live, p))])
            if identity in emitted:
                errors[k] = "Duplicate executable of " + emitted[identity]
                continue
            stats = []
            for item in p.maps:
                b = c.available[tuple(item["pcs"][0])]
                tile = b.tile(c.model, c.hw, item["params"])
                placed = [
                    c.model.lib.resources[f"{x.name}/{x.threads}"]
                    for x in calls
                    if x.first == b.pc and x.name.startswith("place_")
                ]
                if len(placed) != len(item["plan"]["groups"]):
                    raise ValueError("Incomplete physical resource record")
                model_cost = getattr(c, "assess", assess)
                stats.append(model_cost(tile, item["plan"], c.hw, placed))
            costs[k] = dict(owners=len(calls), compiled=stats)
            graphs[k] = ((0, c.capture(opt, p, dense)),)
            emitted[identity] = k
        except (ValueError, InfeasiblePlacement) as exc:
            errors[k] = str(exc)
    if "incumbent" not in graphs or len(graphs) < 2:
        raise RuntimeError(errors)
    return graphs, errors, costs


def qualified_state(c, graphs, n, snap, base, steps):
    """Check the executable grouped path including writes hidden by a matching ID."""
    m = c.model

    def run(schedule):
        snap.rewind(m)
        m.schedule = schedule
        m.run(steps)
        state = {k: v.cpu() for k, v in slices(m.state, n, n + steps)}
        state.update({k: m.buf[k].cpu() for k in ("position", "token", "x", "history")})
        return state

    expected = run(base)
    for k, g in graphs.items():
        if k == "incumbent":
            continue
        actual = run(g)
        for name, v in expected.items():
            if not torch.equal(v, actual[name]):
                raise AssertionError((n, k, name))
    snap.rewind(m)
    return len(expected)


def evaluate(c, state, seed, initial, cfg, snaps, refs, extra, base):
    i = len(state["rounds"])
    audit = state["stale"] >= cfg["patience"]
    rng = random.Random(cfg["seed"] + 1009 * state["region"] + i)
    opt, p = state["options"], Placement(**state["best"])
    dense = state["region"] == 0
    n = list(snaps)[i % len(snaps)]
    c.prepare([p])
    c.capture(opt, p, dense)
    calls = [a for a in c.calls(opt, p) if not dense or not index_stage(a)]
    if p.repeat > 1:
        calls = iteration.chain(c, calls, p)
    trace = profile(c.model, calls, snaps[n])
    print(
        "profile",
        i,
        n,
        trace["durations"],
        "controls" if audit else "search",
        flush=True,
    )
    plans = candidates(c, state, cfg, seed, initial, trace, rng, audit)
    trials = {"incumbent": (opt, p), **{k: recover(seed, r) for k, r in plans.items()}}
    print("capture", i, [v["kind"] for v in plans.values()], flush=True)
    graphs, rejected, costs = capture(c, trials, dense)
    if rejected:
        print("infeasible", rejected, flush=True)
    if audit and any(
        not reason.startswith("Duplicate executable of ")
        for reason in rejected.values()
    ):
        raise RuntimeError("Unmeasured controls", rejected)
    screen = {}
    if audit:
        selected = [k for k in graphs if k != "incumbent"]
    else:
        # Rotate two lengths. The other lengths still participate in confirmation.
        ns = list(snaps)
        subset = {k: snaps[k] for k in (n, ns[(i + len(ns) // 2) % len(ns)])}
        screen = measure(c, graphs, subset, refs, 16 if not extra else 32, 3, rng)
        selected = finalists(screen, plans, cfg["finalists"], state["rounds"])
        for k, r in plans.items():
            if k not in graphs:
                continue
            score = ratio(screen, k)
            archive = state["archive"]
            family = r["family"]
            if (
                family not in archive
                or archive[family]["ratio"] > score
                or i - archive[family]["round"] > 2
            ):
                archive[family] = dict(trial=r, ratio=score, round=i)
    print("confirm", i, [plans[k]["kind"] for k in selected], flush=True)

    def group(keys):
        return {k: graphs[k] for k in ["incumbent", *keys]}

    rows = measure(
        c,
        group(selected),
        snaps,
        refs,
        64,
        cfg["confirm"],
        rng,
        verify=True,
        queue_stats=True,
    )
    eligible = viable(rows, cfg["gain"])
    transfer = {}
    if extra and eligible:
        transfer = measure(
            c,
            group(eligible),
            extra,
            refs,
            32,
            cfg["confirm"],
            rng,
            verify=True,
            queue_stats=True,
        )
    winner = decision(rows, transfer, cfg["gain"])
    checked = qualified_state(c, group(selected), n, snaps[n], base, 64)
    state["rounds"].append(
        dict(
            phase="controls" if audit else "search",
            plans=plans,
            profile=trace,
            rejected=rejected,
            resources=costs,
            screen=screen,
            finalists=selected,
            confirmation=rows,
            endings=transfer,
            promotion=winner,
            matched_tensors=checked,
        )
    )
    state["seen"].extend(plans)
    if winner:
        v, b = trials[winner]
        state.update(options=v, best=b.record(), stale=0)
    elif audit:
        state["stop"] = "plateau"
    else:
        state["stale"] += 1
    print(
        "decision",
        i,
        winner,
        plans[winner]["kind"] if winner else "-",
        state["stale"],
        [(plans[k]["kind"], round(ratio(rows, k), 6)) for k in selected],
        flush=True,
    )


@torch.no_grad()
def run(args):
    torch.set_num_threads(4)
    parent = read(args.parent)
    _, _, metadata = resolve(parent)
    ck = fingerprint(
        json.loads((args.model / "model.safetensors.index.json").read_text())
    )
    if ck != parent["checkpoint"] or args.output.resolve() == args.parent.resolve():
        raise ValueError("Use matching weights and a separate output")
    initial = [Placement(**p) for p in metadata["selection"]]
    tok = Tokenizer.from_file(str(args.model / "tokenizer-compat/tokenizer.json"))
    endings = [
        tok.encode(s, add_special_tokens=False).ids
        for s in json.loads(args.suffixes.read_text())
    ]
    if (
        not endings
        or len(set(map(len, endings))) != len(endings)
        or any(not 0 < len(e) <= 32 for e in endings)
    ):
        raise ValueError("Use distinct ending lengths from 1 to 32")
    cfg = {
        k: parent["config"][k]
        for k in ("backend", "selector", "repair", "pipeline", "groups")
    }
    cfg.update(
        parent=digest(parent),
        joint=joint.version(),
        strategy=digest(
            [
                Path(__file__).read_text(),
                (FACTORY / "inst_frontier.py").read_text(),
                (FACTORY / "qwen4/frontier.py").read_text(),
            ]
        ),
        schedule=schedule.version(),
        endings=endings,
        **{
            k: getattr(args, k)
            for k in ("seed", "gain", "width", "patience", "confirm", "finalists")
        },
    )
    if [n for ns in cfg["groups"] for n in ns] != LENGTHS:
        raise ValueError("Changed lengths")
    backend = schedule
    if args.network:
        from qwen4 import search_graph

        backend = search_graph
        cfg["network"] = search_graph.version()
        if any(p.maps for p in initial) and not parent["config"].get("network"):
            raise ValueError("Inherited maps use a different instruction numbering")
    policy = parent["policy"]
    if args.resume:
        out = read(args.output)
        if out["config"] != cfg or out["checkpoint"] != ck:
            raise ValueError("Changed search")
        if "validation" in out:
            resolve(out)
            return
        if out["policy"] != policy:
            raise ValueError("Parent policy mismatch")
    else:
        out = dict(config=cfg, policy=policy, checkpoint=ck, states={})
    props = torch.cuda.get_device_properties(0)
    torch.manual_seed(args.seed)
    hardware = calibrate()
    torch.cuda.empty_cache()
    model = Decoder(load(args.model), MAX_CONTEXT)
    torch.cuda.empty_cache()
    base = model.install(policy)
    c = backend.Compiler(model)
    prompts_all = prompts(args.model, LENGTHS)
    for i in args.regions:
        seed = policy[i][1]
        points = cfg["groups"][i]
        s = out["states"].setdefault(
            str(i),
            dict(
                uuid=str(props.uuid),
                sms=props.multi_processor_count,
                region=i,
                stale=0,
                seen=[key(seed, initial[i])],
                rounds=[],
                archive={},
                calibration=hardware,
                options=seed,
                best=initial[i].record(),
            ),
        )
        if s.get("stop") == "plateau":
            continue
        if s["uuid"] != str(props.uuid):
            raise ValueError("Changed GPU during region search")
        c.hw = machine(s["calibration"])
        c.prepare([initial[i]])
        torch.cuda.empty_cache()
        snaps = shared_prefixes(
            model,
            args.prefix_bank,
            {n: prompts_all[n] for n in points},
            ck,
            64,
            offload=True,
        )
        extra = (
            expanded_inputs(model, base, snaps, endings) if i == len(policy) - 1 else {}
        )
        refs = {n: reference(model, base, snap, 64) for n, snap in snaps.items()}
        refs.update({n: reference(model, base, snap, 32) for n, snap in extra.items()})
        print(
            "region",
            i,
            points,
            "ending checks",
            list(extra),
            "device",
            s["uuid"],
            flush=True,
        )
        while not s.get("stop") and len(s["rounds"]) < args.rounds:
            evaluate(c, s, seed, initial[i], cfg, snaps, refs, extra, base)
            save(args.output, out)
        print("stop", i, s.get("stop", "budget"), flush=True)
        del snaps, refs, extra
    finish(out, args.output)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path)
    ap.add_argument(
        "--parent",
        type=Path,
        default=FACTORY / "results/inst-qwen4-joint-h100.json.gz",
    )
    ap.add_argument("--prefix-bank", type=Path)
    ap.add_argument("--suffixes", type=Path, default=FACTORY / "qwen4/holdout.json")
    ap.add_argument(
        "--regions", type=int, choices=range(4), nargs="+", default=[0, 1, 2, 3]
    )
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--merge", nargs="+", type=Path)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--network", action="store_true", help="Search the complete lane timeline"
    )
    ap.add_argument("--seed", type=int, default=94317)
    ap.add_argument("--rounds", type=int, default=24)
    ap.add_argument("--gain", type=float, default=0.0006)
    ap.add_argument("--width", type=int, default=5)
    ap.add_argument("--finalists", type=int, default=3)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--confirm", type=int, default=7)
    args = ap.parse_args()
    if args.merge:
        merge(args.merge, args.output)
    else:
        if (
            not args.model
            or not args.prefix_bank
            or not 0 < args.gain < 1
            or min(args.width, args.finalists, args.rounds, args.patience, args.confirm)
            < 1
        ):
            ap.error("Need weights, prefix bank and valid search budget")
        run(args)
