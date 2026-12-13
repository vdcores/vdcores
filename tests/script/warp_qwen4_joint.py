"""Reopen instruction ownership, warp placement, and runtime edges after qualification."""

import argparse
import json
import random
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "experiments/warp_factory")
)
from inst_evolve import digest, save
from qwen4 import flow, joint, repair, repartition
from qwen4.converge import confirmed, ratio
from qwen4.cuda import InfeasiblePlacement
from qwen4.joint import Placement
from qwen4.prefix import Rewind, shared_prefixes, slices
from qwen4.runtime import MAX_CONTEXT, Decoder
from qwen4.selection import resolve
from qwen4.tune import read
from qwen4.weights import load
from tokenizers import Tokenizer
from warp_qwen4_greedy import FACTORY, LENGTHS, fingerprint, measure, prompts, reference
from warp_qwen4_pipeline import controls, mutate


def key(opt, p):
    return digest([opt, p.record()])[:16]


def proposal(seed, opt, p, kind):
    a, b = seed["flow"], opt["flow"]
    edits = {
        pc: b.get(pc) for pc in sorted(a.keys() | b.keys()) if a.get(pc) != b.get(pc)
    }
    return dict(kind=kind, edits=edits, placement=p.record())


def recover(seed, record):
    layout = dict(seed["flow"])
    for pc, cfg in record["edits"].items():
        if cfg is None:
            del layout[pc]
        else:
            layout[pc] = cfg
    return dict(seed, flow=layout), Placement(**record["placement"])


def shape(opt, p):
    if p.group:
        return p.group, p.terms
    base = next((s for s in opt["flow"].values() if s.get("link") == "carry"), None)
    return (base["warps"], base["terms"]) if base else (4, 128)


def checks(opt, p, seed, initial, long):
    """All final controls compete directly. Deduplicate aliases of the incumbent."""
    yield "origin", seed, initial
    for label, q in controls(p, *shape(opt, p)).items():
        yield label, opt, q
    yield "publish", opt, replace(p, retire=not p.retire)
    yield (
        "hint",
        opt,
        replace(p, hint="off" if p.hint == "codes" else "codes", deferred_mib=0),
    )
    if long:
        yield "packed", opt, replace(p, expanded=not p.expanded)
        yield "overlap", opt, replace(p, overlap=not p.overlap)
        yield "digits", opt, replace(p, precision=3 - p.precision)
        for n in (0, -1, 124):
            yield f"limit{n}", opt, replace(p, limit=n, deferred_mib=0)
        if p.limit > 0:
            for mib in (0, 1, 2, 4):
                yield f"defer{mib}", opt, replace(p, hint="codes", deferred_mib=mib)


def propose(model, state, seed, initial, cfg, rng, audit):
    opt, p = state["options"], Placement(**state["best"])
    long = state["region"] == len(cfg["groups"]) - 1
    batch = {}
    seen = set() if audit else set(state["seen"])

    def add(label, v, q):
        k = key(v, q)
        if k != key(opt, p) and k not in seen:
            batch[k] = proposal(seed, v, q, label)
            seen.add(k)

    if audit:
        for entry in checks(opt, p, seed, initial, long):
            add(*entry)
        return batch

    # Explore new partitions throughout the search. A stalled round can
    # change both the macro and its physical connection in one move.
    families = defaultdict(list)
    for label, v in repartition.edits(model, opt, state["sms"], rng):
        families[label].append(v)
    j = sum(t["phase"] == "search" for t in state["rounds"])
    for kind, pool in families.items():
        for v in pool[j % len(pool) :] + pool[: j % len(pool)]:
            before = len(batch)
            if j % 3 == 2:
                add(kind + "+tail", v, replace(p, retire=not p.retire))
            else:
                add(kind, v, p)
            if len(batch) > before:
                break

    # Mix the best *measured* neighbors with a new mapping rather than
    # restarting exclusively from the current winner.
    parents = [(opt, p)]
    for t in reversed(state["rounds"]):
        if t["phase"] != "search":
            continue
        keys = [k for k in t["plans"] if k not in t["rejected"]]
        for k in sorted(keys, key=lambda k: ratio(t["screen"], k))[:2]:
            parents.append(recover(seed, t["plans"][k]))
        break
    target = len(batch) + cfg["width"]
    for i in range(20 * cfg["width"]):
        v, q = rng.choice(parents) if i % 4 == 3 else (opt, p)
        if i % 6 == 0:
            q = replace(
                q,
                tail=rng.choice(("queue", "warp", "local")),
                retire=rng.choice((True, False)),
                tail_warps=rng.choice((2, 4, 8)),
                queues=rng.choice((1, 2, 4, 8)),
                prefix=rng.choice((0, 1, 2)),
            )
        elif i % 6 == 1:
            q = replace(
                q,
                group=shape(v, q)[0],
                terms=shape(v, q)[1],
                atomic=not q.atomic,
                pdl=rng.choice((True, False)),
            )
        elif i % 6 == 2 and long:
            q = replace(
                q,
                limit=rng.choice((100, 112, 116, 120, 124, 128, 136)),
                precision=rng.choice((1, 2)),
                lanes=rng.choice((8, 16, 32)),
                batch=rng.choice((2, 3, 4, 5)),
                expanded=rng.choice((True, False)),
            )
        elif i % 6 == 3:
            q = replace(
                q,
                seeds=rng.choice((64, 128, 256, 384, 512, 768)),
                seed_warps=rng.choice((2, 4, 8)),
                rows=rng.choice((1, 2, 4)),
                warps=rng.choice((2, 4, 8)),
                read=rng.randrange(2),
            )
        else:
            q = mutate(q, rng, shape(v, q))
        add("crossover" if v != opt else "placement", v, q)
        if len(batch) >= target:
            break
    return batch


def capture(c, trials, dense):
    values = [p for _, p in trials.values()]
    c.prepare(values)
    sources = set()
    errors = {}
    for k, (opt, p) in trials.items():
        try:
            opts, layout = c.layout(opt, p)
            flow.compose(c.view, opts, layout, sources)
            for raw, cfg in c.tiles(opt, p).values():
                code = repair.emit(c.view, raw, cfg, p)
                if code:
                    sources.add(code)
            sources.update(t[1] for t in c.programs(opt, p).values())
        except (ValueError, InfeasiblePlacement) as exc:
            errors[k] = str(exc)
    flow.build(sources)
    graphs = {}
    counts = {}
    for k, (opt, p) in trials.items():
        if k in errors:
            continue
        try:
            g = c.capture(opt, p, dense)
            graphs[k] = ((0, g),)
            counts[k] = len(c.calls(opt, p))
        except (ValueError, InfeasiblePlacement) as exc:
            errors[k] = str(exc)
    if "incumbent" not in graphs or len(graphs) < 2:
        raise RuntimeError(errors)
    return graphs, errors, counts


def viable(rows, gain):
    return [
        k
        for k in next(iter(rows.values()))["samples"]
        if k != "incumbent" and confirmed(rows, k, gain)
    ]


def decision(rows, extra, gain):
    winners = viable(rows, gain)
    return min(
        (k for k in winners if not extra or confirmed({**rows, **extra}, k, gain)),
        key=lambda k: ratio(rows, k),
        default=None,
    )


def expanded_inputs(m, base, snaps, endings):
    """Save the newly written suffix as well as the mutable ring and earlier patch union."""
    more = {}
    for n in (min(snaps), max(snaps)):
        for ids in endings:
            length = n + len(ids)
            snap = snaps[n]
            snap.rewind(m)
            m.schedule = base
            m.state["history"][n + 2 : length + 2].copy_(
                torch.tensor(ids, dtype=torch.int)
            )
            m.state["position"][1] = length
            m.run(len(ids))
            saved = [(dst, dst.clone()) for _, dst in slices(m.state, n, length, False)]
            more[length] = Rewind(m, [*snap.patches, *saved], offload=True)
    return more


def evaluate(c, state, seed, initial, cfg, snaps, refs, extra):
    j = len(state["rounds"])
    audit = j == 0 or state["stale"] >= cfg["patience"]
    rng = random.Random(cfg["seed"] + state["region"] * 1009 + j)
    gain = cfg["gain"]
    candidates = propose(c.model, state, seed, initial, cfg, rng, audit)
    trials = {"incumbent": (state["options"], Placement(**state["best"]))}
    trials.update({k: recover(seed, record) for k, record in candidates.items()})
    print("capture", j, "controls" if audit else "search", len(candidates), flush=True)
    graphs, rejected, counts = capture(c, trials, state["region"] == 0)
    if rejected:
        print("infeasible", rejected, flush=True)
    screen = {}
    choices = [k for k in graphs if k != "incumbent"]
    if audit:
        if rejected:
            raise RuntimeError("Unmeasured control", rejected)
        finalists = choices
    else:
        n = list(snaps)[j % len(snaps)]
        screen = measure(c, graphs, {n: snaps[n]}, refs, 64 if extra else 16, 3, rng)
        finalists = sorted(choices, key=lambda k: ratio(screen, k))[: cfg["finalists"]]

    def subset(keys):
        return {k: graphs[k] for k in ["incumbent", *keys]}

    rows = measure(
        c,
        subset(finalists),
        snaps,
        refs,
        64,
        cfg["confirm"],
        rng,
        verify=True,
        queue_stats=True,
    )
    eligible = viable(rows, gain)
    transfer = {}
    if extra and eligible:
        transfer = measure(
            c,
            subset(eligible),
            extra,
            refs,
            32,
            cfg["confirm"],
            rng,
            verify=True,
            queue_stats=True,
        )
    winner = decision(rows, transfer, gain)
    record = dict(
        phase="controls" if audit else "search",
        plans=candidates,
        rejected=rejected,
        owners=counts,
        screen=screen,
        confirmation=rows,
        endings=transfer,
        promotion=winner,
    )
    state["rounds"].append(record)
    state["seen"].extend(candidates)
    if winner:
        opt, p = trials[winner]
        state.update(options=opt, best=p.record(), stale=0)
    elif audit and state["stale"] >= cfg["patience"]:
        state["stop"] = "plateau"
    elif not audit:
        state["stale"] += 1
    print(
        "decision",
        j,
        winner,
        candidates[winner]["kind"] if winner else "-",
        "stale",
        state["stale"],
        "eligible",
        eligible,
        "ratios",
        {f"{candidates[k]['kind']}/{k}": round(ratio(rows, k), 6) for k in finalists},
        flush=True,
    )


def finish(report, path):
    if "validation" in report:
        resolve(report)
        save(path, report)
        return
    if len(report["states"]) == len(report["policy"]) and all(
        s.get("stop") == "plateau" for s in report["states"].values()
    ):
        states = [report["states"][str(i)] for i in range(len(report["policy"]))]
        report["policy"] = [
            [cut, s["options"]]
            for (cut, _), s in zip(report["policy"], states, strict=True)
        ]
        report["validation"] = dict(
            policy=report["policy"],
            placements=[s["best"] for s in states],
            search=digest({k: v for k, v in report.items() if k != "validation"}),
        )
        resolve(report)
    save(path, report)


def merge(files, path):
    r = read(files[0])
    for f in files[1:]:
        other = read(f)
        if (
            any(r[k] != other[k] for k in ("config", "policy", "checkpoint"))
            or r["states"].keys() & other["states"].keys()
        ):
            raise ValueError("Overlapping or incompatible searches")
        r["states"].update(other["states"])
    finish(r, path)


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
        endings=endings,
        **{
            k: getattr(args, k)
            for k in ("seed", "gain", "width", "patience", "confirm", "finalists")
        },
    )
    if [n for ns in cfg["groups"] for n in ns] != LENGTHS:
        raise ValueError("Changed lengths")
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
    model = Decoder(load(args.model), MAX_CONTEXT)
    torch.cuda.empty_cache()
    base = model.install(policy)
    c = joint.Compiler(model)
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
                options=seed,
                best=initial[i].record(),
            ),
        )
        if s.get("stop") == "plateau":
            continue
        if s["uuid"] != str(props.uuid):
            raise ValueError("Changed GPU during region search")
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
            evaluate(c, s, seed, initial[i], cfg, snaps, refs, extra)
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
        default=FACTORY / "results/inst-qwen4-pipeline-h100.json.gz",
    )
    ap.add_argument("--prefix-bank", type=Path)
    ap.add_argument("--suffixes", type=Path, default=FACTORY / "qwen4/holdout.json")
    ap.add_argument(
        "--regions", type=int, choices=range(4), nargs="+", default=[0, 1, 2, 3]
    )
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--merge", nargs="+", type=Path)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=88175)
    ap.add_argument("--rounds", type=int, default=24)
    ap.add_argument("--gain", type=float, default=0.0006)
    ap.add_argument("--width", type=int, default=9)
    ap.add_argument("--finalists", type=int, default=2)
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
