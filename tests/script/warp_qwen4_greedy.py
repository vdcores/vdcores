"""Optimize complete serial decode for exact greedy IDs, with shuffled confirmations."""

import argparse
import json
import random
import sys
from dataclasses import replace
from pathlib import Path
from statistics import median

import torch
from warp_qwen4_compare import FACTORY, fingerprint, prompts
from warp_qwen4_prefixes import LENGTHS

sys.path.insert(0, str(FACTORY))
from inst_evolve import digest, save
from qwen4 import greedy, repair
from qwen4.converge import confirmed, ratio
from qwen4.cuda import InfeasiblePlacement, flow_version
from qwen4.greedy import DOMAINS, Placement
from qwen4.prefix import shared_prefixes
from qwen4.runtime import MAX_CONTEXT, Decoder
from qwen4.tune import read
from qwen4.weights import load


def controls():
    """Hold the projection, candidate order and activation fixed for the connection trials."""
    for bits in (4, 3):
        p = Placement(bits=bits)
        yield p
        yield replace(p, tail="local")
        for n in (1, 8):
            for prefix in (0, 1):
                yield replace(p, tail="queue", blocks=528, queues=n, prefix=prefix)
        if bits == 4:
            yield replace(p, pdl=True)
            yield replace(p, hint="off")
            yield replace(p, advance=False)
            yield replace(p, digits=1)


def name(p):
    return digest(p.record())[:12]


def propose(state, peers, rng, width):
    """Recombine screens across placements and retain independent and joint changes."""
    if not state["rounds"]:
        return list(controls())
    best = Placement(**(state["best"] or {}))
    trials = {}
    seen = state["seen"]

    def add(p):
        k = name(p)
        if k not in seen and len(trials) < width:
            trials[k] = p

    rank = []
    for step in state["rounds"]:
        for k, plan in step["plans"].items():
            if any(k in r["samples"] for r in step["screen"].values()):
                rank.append((ratio(step["screen"], k), k, plan))
    leaders = [Placement(**t[2]) for t in sorted(rank)[:4]]
    stall = state["stale"]
    # A small candidate set favors direct assignment. A wide or highly
    # variable tail warrants measuring ticket cost with different static waves.
    active = state["profile"][str(best.bits)]
    lanes_per_warp = max(1, 32 * active["median"] / 248320)
    goal = max(132, active["median"] / best.tail_warps)
    blocks = sorted(DOMAINS["blocks"], key=lambda b: abs(b - goal))
    if lanes_per_warp == 1:
        add(replace(best, tail="warp", span=rng.choice([8, 16, 32])))
    add(replace(best, tail="queue", queues=1, blocks=blocks[stall % len(blocks)], prefix=1))
    add(replace(best, pdl=not best.pdl))
    # Preserve cross-region winners as independent candidates after a restart.
    if peers:
        other = peers.copy()
        rng.shuffle(other)
        for p in other:
            add(p)
            if len(trials) >= width // 2:
                break
    for _ in range(width * 20):
        if len(trials) == width:
            break
        donor = rng.choice(leaders)
        patch = {}
        if rng.random() < 0.5:
            for k in rng.sample(
                ("bits", "read", "warps", "rows", "seeds", "hint", "seed_warps", "tail", "pdl"), 4
            ):
                patch[k] = getattr(donor, k)
        axes = list(best.record())
        for k in rng.sample(axes, rng.randint(1, min(len(axes), 2 + stall))):
            patch[k] = rng.choice(DOMAINS[k])
        try:
            add(replace(best, **patch))
        except ValueError:
            continue
    return list(trials.values())


def propose_repairs(state, peers, rng, width):
    """Recombine correction loads with the profile-dependent amount of exact row work."""
    previous = repair.Placement(**state["best"])
    trials = {}

    def add(p):
        if name(p) not in state["seen"] and p != previous:
            trials[name(p)] = p

    # Compare the independent packet shapes and their combination first.
    # Alternate the issue order to work on the same physical quartet.
    primary = replace(previous, one="local/paired/80")
    second = replace(previous, two="local/linear/64")
    joint = replace(primary, two=second.two)
    if not state["rounds"]:
        for p in (
            primary,
            second,
            joint,
            replace(joint, two="local/paired/0"),
            replace(joint, one="local/paired/64"),
            replace(joint, pdl=not joint.pdl),
        ):
            add(p)
        return list(trials.values())
    for p in peers:
        add(p)
    add(replace(previous, pdl=not previous.pdl))
    add(replace(previous, queues=8 if previous.queues == 1 else 1))
    counts = state["profile"]["3"]
    if counts["median"] < previous.blocks * previous.tail_warps * 2:
        add(replace(previous, bits=3))
    for _ in range(width * 16):
        if len(trials) >= width:
            break
        key = rng.choice(("one", "two"))
        start = getattr(previous, key) or getattr(joint, key)
        memory, order, _ = start.split("/")
        if rng.random() < 0.33:
            memory = rng.choice(("local", "global", "stream"))
        if rng.random() < 0.33:
            order = rng.choice(("paired", "linear"))
        cap = rng.choice((0, 56, 64, 72, 80, 88, 96))
        p = replace(previous, **{key: f"{memory}/{order}/{cap}"})
        if state["stale"] and rng.random() < 0.6:
            p = replace(p, pdl=rng.choice((False, True)), queues=rng.choice((1, 2, 4, 8)))
        add(p)
    return list(trials.values())[:width]


def reference(m, graphs, snap, steps):
    m.schedule = graphs
    snap.rewind(m)
    xs, ys = [], []
    for _ in range(steps):
        m.run(1)
        xs.append(m.buf["x"].clone())
        ys.append(m.buf["logits"].cpu())
    return torch.stack(xs), torch.stack(ys)


def measure(compiler, graphs, snaps, refs, steps, repeats, rng, *, verify=False, queue_stats=False):
    """A replay always includes the whole decoder, state updates and the ID write."""
    m = compiler.model
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    rows = {}
    for n, snap in snaps.items():
        expected = refs[n][1][:steps].float().argmax(1).to(device="cuda")
        snap.resident(True)
        names = list(graphs)
        samples = {k: [] for k in names}
        checks = {}
        for i in range(-1, repeats):
            if i >= 0:
                rng.shuffle(names)
            for k in names:
                snap.rewind(m)
                m.schedule = graphs[k]
                m.graph = graphs[k][0][1]
                if i == -1 and verify and k != "incumbent":
                    trace, counts = [], []
                    for j in range(steps):
                        m.run(1)
                        if queue_stats:
                            # Device State::count and head, sampled outside all timed blocks.
                            counts.append(compiler.scratch[1][8:24].clone())
                        upper = compiler.scratch[3]
                        full = refs[n][1][j].to(device="cuda")
                        trace.append(
                            torch.stack(
                                (
                                    # An unordered comparison cannot certify a bound.
                                    (~(upper >= full)).sum(),
                                    (m.buf["x"] != refs[n][0][j]).sum(),
                                    (upper >= full.max()).sum(),
                                )
                            )
                        )
                    errors = torch.stack(trace).cpu()
                    if errors[:, :2].any():
                        raise AssertionError(f"Bound or activation mismatch at {n}")
                    checks[k] = dict(
                        scores=compiler.n * steps,
                        violations=0,
                        activation_mismatches=0,
                        contenders=errors[:, 2].tolist(),
                    )
                    if counts:
                        checks[k]["counters"] = torch.stack(counts).tolist()
                    y = m.buf["history"][n + 3 : n + 3 + steps]
                else:
                    a.record()
                    y = m.run(steps)
                    b.record()
                    b.synchronize()
                    if i >= 0:
                        samples[k].append(a.elapsed_time(b) / steps)
                if not torch.equal(y, expected):
                    raise AssertionError(f"Argmax mismatch at {n} for {k}")
        rows[str(n)] = dict(
            samples=samples,
            median_ms={k: median(v) for k, v in samples.items()},
            matching_ids=steps,
            checks=checks,
        )
        snap.resident(False)
    return rows


def calibration(compiler, refs, points, steps):
    """Measure screen selectivity on live activations independently of assignment."""
    result = {}
    m = compiler.model
    for bits in (3, 4):
        p = Placement(bits=bits, advance=False)
        ops = greedy.bind(
            (*compiler.operands[:3], *compiler.encoded[bits], *compiler.scratch, *compiler.operands[3:]), p
        )
        counts = []
        errors = []
        for n in points:
            x, logits = refs[n]
            for j in range(steps):
                m.buf["x"].copy_(x[j])
                for op in ops:
                    op.invoke(torch.cuda.current_stream().cuda_stream)
                y = logits[j].to(device="cuda")
                counts.append((compiler.scratch[3] >= y.max()).sum())
                errors.append(((compiler.scratch[3] < y).any() | (m.buf["token"] != y.argmax())))
        if torch.stack(errors).any():
            raise AssertionError("Calibration failed")
        vals = torch.stack(counts).tolist()
        result[str(bits)] = dict(median=median(vals), maximum=max(vals), counts=vals)
    return result


def contrasts(p):
    """Change one assignment or connection at a time under the qualified prefix."""
    if p.tail != "queue":
        raise ValueError("Queue controls require a queue incumbent")
    return {
        "chosen": p,
        "warp": replace(p, tail="warp", span=32),
        "cta": replace(p, tail="local"),
        "ticket": replace(p, prefix=0),
        "striped": replace(p, queues=8),
        "striped_ticket": replace(p, queues=8, prefix=0),
        "pdl": replace(p, pdl=not p.pdl),
        "no_hint": replace(p, hint="off"),
        "separate": replace(p, advance=False),
        "three_bits": replace(p, bits=3),
    }


def reprice(args, out, compiler, base, snaps, refs):
    validation = out["validation"]
    record = dict(search=digest(out), repeats=args.confirm, trials=[])
    for i, (points, (_, options), plan) in enumerate(
        zip(out["config"]["groups"], out["policy"], validation["placements"], strict=True)
    ):
        plans = contrasts(type_for(out)(**plan))
        subset = {n: snaps[n] for n in points}
        graphs = {"incumbent": base}
        for k, p in plans.items():
            graphs[k] = ((0, compiler.capture(options, p, dense=i == 0)),)
        rows = measure(
            compiler,
            graphs,
            subset,
            refs,
            64,
            args.confirm,
            random.Random(args.seed + i + 10319),
            verify=True,
            queue_stats=True,
        )
        record["trials"].append(dict(plans={k: p.record() for k, p in plans.items()}, rows=rows))
        for n, row in rows.items():
            data = row["samples"]
            print(
                n,
                {
                    k: round(1000 * median(x - y for x, y in zip(v, data["chosen"], strict=True)), 2)
                    for k, v in data.items()
                },
                flush=True,
            )
        del graphs
        save(args.output, record)


def type_for(out):
    return repair.Placement if out["config"].get("repair") else Placement


def search(args, out, m, compiler, base, snaps, refs):
    plan_type = type_for(out)
    cfg = out["config"]
    policy = out["policy"]
    peers = [plan_type(**s["best"]) for s in out["states"] if s.get("best")] if args.extend else []
    if args.extend:
        out["peers"] = [p.record() for p in peers]
        out.pop("validation", None)
        for s in out["states"]:
            s.setdefault("restarts", []).append(len(s["rounds"]))
            s["stale"] = 0
            s.pop("stop", None)
        save(args.output, out)
    peers = [plan_type(**p) for p in out.get("peers", [])]
    for i, (points, state) in enumerate(zip(cfg["groups"], out["states"], strict=True)):
        if state.get("stop") == "plateau":
            continue
        subset = {n: snaps[n] for n in points}
        if not state.get("profile"):
            state["profile"] = calibration(compiler, refs, points, args.steps)
        start = state.get("restarts", [0])[-1]
        while state["stale"] < args.patience and len(state["rounds"]) < start + args.rounds:
            j = len(state["rounds"])
            rng = random.Random(args.seed + int(1009 * i) + j)
            propose_batch = propose_repairs if cfg.get("repair") else propose
            plans = propose_batch(state, peers, rng, args.width)
            if not plans:
                break
            print("region", i, "round", j, "plans", len(plans), flush=True)
            graphs = {"incumbent": base}
            if state["best"]:
                p = plan_type(**state["best"])
                graphs["incumbent"] = ((0, compiler.capture(policy[i][1], p, dense=i == 0)),)
            compiler.prepare(plans)
            if cfg.get("repair"):
                compiler.prepare_tiles(policy[i][1], plans)
            for p in plans:
                k = name(p)
                state["seen"].append(k)
                try:
                    graphs[k] = ((0, compiler.capture(policy[i][1], p, dense=i == 0)),)
                except InfeasiblePlacement as exc:
                    state["rejected"][k] = str(exc)
            screen = measure(compiler, graphs, subset, refs, args.steps, args.repeats, rng)
            candidates = sorted([k for k in graphs if k != "incumbent"], key=lambda k: ratio(screen, k))
            # The full 64 steps include low-margin positions missed by the short screen.
            finalists = candidates[:2]
            if not state["rounds"] and not any(p.bits == 4 and name(p) in finalists for p in plans):
                finalists.append(
                    next(k for k in candidates if next(p for p in plans if name(p) == k).bits == 4)
                )
            finalist = {k: graphs[k] for k in ("incumbent", *finalists)}
            confirm = measure(compiler, finalist, subset, refs, 64, args.confirm, rng, verify=True)
            key = min(
                (k for k in finalists if confirmed(confirm, k, args.gain)),
                key=lambda k: ratio(confirm, k),
                default=None,
            )
            rec = dict(
                incumbent=state["best"],
                plans={name(p): p.record() for p in plans},
                screen=screen,
                confirmation=confirm,
                promotion=key,
            )
            state["rounds"].append(rec)
            if key:
                state.update(best=rec["plans"][key], stale=0)
            else:
                state["stale"] += 1
            print(
                "decision",
                i,
                j,
                key,
                state["stale"],
                {k: round(ratio(confirm, k), 5) for k in finalists},
                flush=True,
            )
            del graphs, finalist
            save(args.output, out)
        state["stop"] = "plateau" if state["stale"] >= args.patience else "budget"
        save(args.output, out)
    if not all(s["best"] for s in out["states"]):
        raise RuntimeError("A region retained full projection, inspect controls before deployment")
    selected = [plan_type(**s["best"]) for s in out["states"]]
    graphs = {"incumbent": base, "chosen": compiler.install(policy, selected)}
    rows = measure(
        compiler, graphs, snaps, refs, 64, args.confirm, random.Random(args.seed + 965139), verify=True
    )
    out["validation"] = dict(
        rows=rows, policy=policy, placements=[p.record() for p in selected], implementation=m.lib.version
    )
    save(args.output, out)
    print("selected", out["validation"]["placements"])
    print("full", [(n, t["median_ms"]) for n, t in rows.items()])


@torch.inference_mode()
def run(args):
    if args.extend and not args.resume:
        raise ValueError("Extension requires a checkpoint")
    if (
        not 1 <= args.steps <= 64
        or min(args.confirm, args.repeats, args.rounds, args.patience, args.width) < 1
    ):
        raise ValueError("Invalid search budget")
    torch.set_num_threads(4)
    ref = read(args.parent)
    check = fingerprint(json.loads((args.model / "model.safetensors.index.json").read_text()))
    policy = ref["validation"]["policy"]
    groups = ref["config"]["groups"]
    if check != ref["checkpoint"] or flow_version() != ref["config"]["backend"]:
        raise ValueError("Unmatched reference")
    if [n for group in groups for n in group] != LENGTHS or [g[0] for g in groups[1:]] != [
        c[0] for c in policy[1:]
    ]:
        raise ValueError("Unexpected region layout")
    prop = torch.cuda.get_device_properties(0)
    config = dict(
        parent=digest(ref),
        backend=flow_version(),
        selector=greedy.version(),
        groups=groups,
        device=prop.name,
        uuid=str(prop.uuid),
        **{
            k: getattr(args, k)
            for k in ("steps", "seed", "repeats", "confirm", "width", "patience", "gain")
        },
    )
    if args.refine:
        if args.refine.resolve() == args.output.resolve():
            raise ValueError("Store the new search separately from its seed")
        previous = read(args.refine)
        if (
            previous["config"]["parent"] != digest(ref)
            or previous["config"]["selector"] != greedy.version()
            or previous["validation"]["policy"] != policy
            or previous["checkpoint"] != check
        ):
            raise ValueError("Incompatible greedy seed")
        config.update(repair=repair.version(), predecessor=digest(previous))
    if args.controls and (args.resume or args.extend or args.controls.resolve() == args.output.resolve()):
        raise ValueError("Use a separate output for matched controls")
    if args.resume or args.controls:
        out = read(args.controls or args.output)
        if out["config"] != config or out["policy"] != policy or out["checkpoint"] != check:
            raise ValueError("Search configuration changed")
    else:
        out = dict(
            checkpoint=check,
            config=config,
            policy=policy,
            states=[dict(best=None, stale=0, rounds=[], seen=[], rejected={}) for _ in groups],
        )
        if args.refine:
            for state, plan in zip(out["states"], previous["validation"]["placements"], strict=True):
                initial = repair.Placement(**plan)
                state.update(best=initial.record(), seen=[name(initial)])
    weights = load(args.model)
    torch.cuda.empty_cache()
    m = Decoder(weights, MAX_CONTEXT)
    # Pack before the reference graph captures the original head.
    compiler = (repair if args.refine else greedy).Compiler(m)
    compiler.prepare(list(controls()))
    base = m.install(policy)
    compiler.view.index_lib = m.index_lib
    compiler.view.flow_workspace = m.flow_workspace
    inputs = prompts(args.model, LENGTHS)
    snaps = shared_prefixes(m, args.prefix_bank, inputs, check, 64, offload=True)
    print("Collecting exact logits", torch.cuda.mem_get_info(), flush=True)
    refs = {n: reference(m, base, s, 64) for n, s in snaps.items()}
    if args.controls:
        if out["validation"]["policy"] != policy:
            raise ValueError("Unmatched qualified prefix")
        reprice(args, out, compiler, base, snaps, refs)
    else:
        search(args, out, m, compiler, base, snaps, refs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--parent", type=Path, default=FACTORY / "results/inst-qwen4-flow-h100.json.gz")
    parser.add_argument("--prefix-bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=928165)
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=18)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--confirm", type=int, default=5)
    parser.add_argument("--gain", type=float, default=0.0006)
    parser.add_argument(
        "--controls", type=Path, help="Compare a qualified queue schedule with matched edits"
    )
    parser.add_argument(
        "--refine", type=Path, help="Extend a greedy schedule to include packet restoration"
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--extend", action="store_true")
    run(parser.parse_args())
