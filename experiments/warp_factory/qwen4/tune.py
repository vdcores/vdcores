"""Measure full autoregressive cycles. Resume by adding a fixed number of epochs."""

import argparse
import gc
import gzip
import json
import random
from pathlib import Path
from statistics import mean, median

import torch
from inst_evolve import digest, save
from inst_population import progress, scores, specialists

from .cuda import InfeasiblePlacement
from .placement import place
from .runtime import DEFAULT, DOMAIN, Decoder, compile_graph
from .weights import load


def read(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
        return json.load(f)


def screen(model, lengths, seed, prefix=None):
    """Snapshot real causal states. A rewind copies state outside the timer."""
    model.capture(prefix or {})
    ids = torch.randint(32, 12000, (max(lengths),), generator=torch.Generator().manual_seed(seed)).tolist()
    model.reset(ids)
    result = {}
    for n in sorted(set(lengths)):
        model.run(n - model.pos)
        snap = {key: v.clone() for key, v in model.state.items()}
        snap["position"][1] = n
        snap["history"][2 + n] = model.buf["token"]
        result[n] = snap
    return result


def evaluate(model, arms, snapshots, steps, repeats, seed, check_all=False, *, control=None, dense=False):
    if dense and max(snapshots) + steps > 2051:
        raise ValueError("Cannot omit live index selection")
    graphs = {
        key: (model.install(p) if isinstance(p, list) else ((0, model.capture(p, _dense=dense)),))
        for key, p in {"incumbent": control or {}, **arms}.items()
    }
    rng = random.Random(seed)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    rows = {}

    def evaluate_point(n, snap):
        samples = {k: [] for k in graphs}
        names = list(graphs)
        tokens = {}
        logits = {}

        def run(key, timed):
            if isinstance(snap, dict):
                for v, t in snap.items():
                    model.state[v].copy_(t)
            else:
                snap.rewind(model)
            model.schedule = graphs[key]
            model.graph = model.schedule[0][1]
            model.pos = n
            if timed:
                events[0].record()
            if not timed and check_all:
                y = torch.cat([step_and_record(model, logits, key) for _ in range(steps)])
            else:
                y = model.run(steps)
            if timed:
                events[1].record()
                events[1].synchronize()
                samples[key].append(events[0].elapsed_time(events[1]) / steps)
                if not torch.equal(y, tokens[key]):
                    raise AssertionError(f"unstable replay {key}")
            else:
                tokens[key] = y.clone()
                logits[key] = torch.stack(logits[key]) if check_all else model.buf["logits"].clone()

        # Compare each full logit trace during warmup, keeping only the
        # reference across candidates. Large screens otherwise retain one
        # steps x vocabulary FP32 buffer per graph next to the full KV cache.
        exact, matches = {}, {}
        for key in names:
            run(key, False)
            matches[key] = int((tokens[key] == tokens["incumbent"]).sum())
            exact[key] = torch.equal(logits[key], logits["incumbent"])
            if not logits[key].isfinite().all():
                raise AssertionError(key)
            if key != "incumbent":
                del logits[key]
                p = arms[key]
                if (isinstance(p, list) or ordered(p)) and (not exact[key] or matches[key] != steps):
                    raise AssertionError(f"schedule changed arithmetic {key} {p} at {n}")
        logits.clear()
        for _ in range(repeats):
            rng.shuffle(names)
            for key in names:
                run(key, True)
        times = {k: median(v) for k, v in samples.items()}
        rows[str(n)] = dict(samples=samples, median_ms=times, matching_tokens=matches, exact_logits=exact)
        print(n, {k: round(v, 4) for k, v in times.items()}, flush=True)

    for n, snap in snapshots.items():
        evaluate_point(n, snap)
    return rows


def step_and_record(model, logits, key):
    y = model.run(1)
    logits.setdefault(key, []).append(model.buf["logits"].clone())
    return y


def ordered(p):
    return bool(p.get("score_ctas")) or (p.get("splits", 1) == 1 and p.get("scan", 256) == 256)


def canonical(p):
    if p.get("pv_window"):
        p = dict(p, pack_values=True)
    else:
        p = dict(p, pv_pdl=False)
    if p.get("early_dn"):
        p = dict(p, preload_dn=False)
    if not (p.get("stage_gamma") and p.get("fold_out")):
        p = dict(p, gamma_from_out=False)
    if not (p.get("stage_gamma") and p.get("fold_combine")):
        p = dict(p, gamma_from_mix=False)
    if p.get("next_route", "off") != "off":
        p = dict(p, preload_next=False)
    if p.get("out_split", 1) != 2:
        p = dict(p, stage_out=False)
    if p.get("pack_values"):
        p = dict(p, dense_values=False, score_ctas=p.get("score_ctas") or 32)
    if p.get("score_ctas"):
        p = dict(p, scan=256, splits=1)
    if p.get("fold_combine") and p.get("fold_out"):
        p = dict(p, inject_rms=False)
    if p.get("interleave") and (not p.get("dispatch") or p.get("shared_first") or p.get("gu", 4) < 4):
        p = dict(p, interleave=False)
    if p.get("dense_values") and not p.get("score_ctas"):
        p = dict(p, score_ctas=32)
    return {k: v for k, v in p.items() if v is not None and DEFAULT.get(k, False) != v}


def propose(report, width, seed):
    """Calibration, cost-biased crossover and novelty after a plateau."""
    rng = random.Random(seed)
    history = report["history"]
    arms = report["arms"]
    batch = {}

    def add(p):
        p = canonical(p)
        key = digest(p)[:10]
        if not report.get("change_arithmetic") and not ordered(p):
            return
        if (
            p
            and key not in arms
            and key not in report.get("rejected", {})
            and len(batch) < width
            and p.get("down_warps", 8) >= p.get("down_split", 1)
        ):
            batch[key] = p

    combined = dict(inject_rms=True, mix_local=True, down_split=8, out_split=2, state=8)
    for p in [
        dict(down_split=8),
        dict(down_split=4),
        dict(inject_rms=True),
        dict(mix_local=True),
        combined,
        dict(combined, preload_state=True, preload_up=True, preload_dn=True, shared_first=True),
        dict(combined, gu=8, dn=2),
        dict(combined, gu=16, dn=1),
        dict(combined, preload_up=True),
        dict(combined, preload_state=True),
        dict(combined, preload_dn=True),
        dict(combined, shared_first=True),
    ]:
        add(p)
    if history:
        results = scores(history)
        eligible = [k for k, p in arms.items() if report.get("change_arithmetic") or ordered(p)]
        rank = sorted(eligible, key=lambda k: mean(row[k] for row in results.values()))
        best = arms[rank[0]]
        champions = list(dict.fromkeys(min(eligible, key=row.get) for row in results.values()))
        pool = list(dict.fromkeys([*champions, *rank[:5]]))
        # Allocate part of each epoch to resource-driven placements.
        for policy in place(report, best, rng, width):
            if len(batch) >= max(1, width // 2):
                break
            add(policy)
        # Recalibrate a newly introduced lowering on the measured leaders.
        for key, choices in DOMAIN.items():
            if not report.get("change_arithmetic") and key in ("scan", "splits"):
                continue
            if not any(key in p for p in arms.values()):
                add(dict(best, **{key: choices[-1]}))
        if report.get("change_arithmetic"):
            for count in (4, 8, 16, 32):
                add(dict(best, score_ctas=0, dense_values=False, pack_values=False, splits=count))
        for route in ("off", "cta", "sm"):
            add(dict(best, stage_in=True, stage_out=True, next_route=route))
        add(dict(best, next_route="cta"))
        for ct in (16, 32, 64):
            add(dict(best, pack_values=True, score_ctas=ct))
        add(dict(best, pack_values=True, preload_next=True))
        add(dict(best, score_ctas=0, dense_values=False, pack_values=False))
        add(dict(best, stage_gamma=True, interleave=True, preload_low=True))
        add(dict(best, stage_gamma=True, interleave=True))
        add(dict(best, stage_gamma=True, preload_low=True))
        add(dict(best, fold_combine=True, fold_out=True, dense_values=True))
        add(dict(best, fold_combine=True, fold_out=True))
        for key in champions:
            add(dict(arms[key], dispatch=True, fold_low=True))
            add(dict(arms[key], dispatch=True, fold_low=True, score_ctas=32))
        stale = len(history) > 2 and progress(history) > progress(history[:-2]) - 0.001
        costs = report["signals"]
        keys = list(DOMAIN)
        if not report.get("change_arithmetic"):
            keys.remove("splits")
            keys.remove("scan")
        for i in range(150 * width):
            if len(batch) >= width:
                break
            parent = best if i % 2 == 0 else arms[rng.choice(pool)]
            candidate = dict(parent)
            if i % 4 == 1:
                other = arms[rng.choice(pool)]
                candidate.update({k: v for k, v in other.items() if rng.random() < 0.6})
            for _ in range(1 + (i % 3 == 2) + (stale and i % 2)):
                key = rng.choices(keys, weights=[max(costs.get(k, 50), 50) ** 0.65 for k in keys])[0]
                candidate[key] = rng.choice(DOMAIN[key])
            add(candidate)
    return batch


def signals(trace):
    costs = {}
    for row in trace["rows"].values():
        for name, us in row["cost"].items():
            costs[name] = max(costs.get(name, 0), us)
    labels = {
        "down_split": "mv8192",
        "down_warps": "mv8192",
        "projection": "mv2048",
        "vocab": "mv2048/248320",
        "out_split": "mv4096",
        "out_warps": "mv4096",
        "mix_local": "mv256",
        "up_warps": "mv256",
        "inject_rms": "rms",
        "state": "delta",
        "gu": "gu",
        "dn": "dn",
        "scan": "scan",
        "splits": "scan",
        "preload_state": "delta",
        "preload_up": "mv256",
        "preload_dn": "dn",
    }
    labels.update(
        stage_in="mv2048",
        stage_out="mv4096",
        stage_gamma="rms",
        preload_low="mv8192",
        interleave="gu",
        preload_next="mv2048/248320",
        next_route="mv2048/248320",
        fold_combine="combine",
        fold_out="mv4096",
        dispatch=("route", "dispatch"),
        fold_low=("activate", "mv8192"),
        score_ctas=("scan", "scores"),
        dense_values=("scan", "values", "pv_dense"),
        pack_values=("scan", "packed_values"),
    )
    labels.update(
        pv_window=("packed_values", "window"),
        pv_pdl=("softmax", "window"),
        select_cta=("select", "compact"),
        early_dn=("dn", "early_dn"),
        early_gate=("gated_norm", "gate_stage"),
        gamma_from_mix="combine",
        gamma_from_out="mv4096",
    )
    return {key: sum(v for k, v in costs.items() if k.startswith(label)) for key, label in labels.items()}


@torch.inference_mode()
def main(args):
    torch.set_num_threads(4)
    m = Decoder(load(args.model), args.capacity)
    schema = dict(
        checkpoint=digest(json.loads((args.model / "model.safetensors.index.json").read_text())),
        gpu=torch.cuda.get_device_name(),
        capacity=m.capacity,
        ir=digest(m.ir),
        instructions=len(m.ir["instructions"]),
        feedback=len(m.ir["feedback"]),
        seed=args.seed,
        lengths=args.lengths,
    )
    if args.resume:
        report = read(args.output)
        if any(report[k] != v for k, v in schema.items()):
            raise ValueError("Incompatible search")
    else:
        if args.trace:
            data = read(args.trace)
            trace = data.get("base", data)
        else:
            from .observe import observe

            trace = observe(m, {}, points=(min(args.lengths), max(args.lengths)))
        report = dict(schema, arms={}, history=[], trace=trace, signals=signals(trace))
    if report.get("dataflow", digest(m.actions)) != digest(m.actions):
        raise ValueError("Incompatible tile dataflow")
    report["dataflow"] = digest(m.actions)
    report.pop("validation", None)
    if args.reprofile and report["history"]:
        from .observe import observe

        board = scores(report["history"])
        leader = min(
            (k for k, p in report["arms"].items() if args.change_arithmetic or ordered(p)),
            key=lambda k: mean(row[k] for row in board.values()),
        )
        trace = observe(m, report["arms"][leader], points=(min(args.lengths), max(args.lengths)))
        report.setdefault("profiles", []).append(dict(epoch=len(report["history"]), arm=leader, trace=trace))
        report["signals"] = signals(trace)
    report["change_arithmetic"] = args.change_arithmetic
    snaps = screen(m, args.lengths, args.seed)
    for _ in range(args.epochs):
        i = len(report["history"])
        batch = {}
        # Use the compiled register count and actual CUDA occupancy. Skip an
        # impossible launch before warmup and refill the remaining budget.
        for _attempt in range(4):
            proposals = propose(report, args.width, args.seed + i)
            for key, policy in proposals.items():
                if key in batch:
                    continue
                try:
                    compile_graph(m, policy)
                except InfeasiblePlacement as err:
                    print("rejected", key, str(err), flush=True)
                    report.setdefault("rejected", {})[key] = dict(schedule=policy, reason=str(err))
                else:
                    batch[key] = policy
                if len(batch) >= args.width:
                    break
            if len(batch) >= args.width or not proposals:
                break
        if not batch:
            save(args.output, report)
            break
        print("epoch", i, batch, flush=True)
        measurements = evaluate(m, batch, snaps, args.steps, args.repeats, args.seed + i)
        report["arms"].update(batch)
        report["history"].append(
            dict(
                measurements=measurements,
                arms=list(batch),
                steps=args.steps,
                implementation=m.lib.version,
                seed=args.seed + i,
            )
        )
        report["resources"] = m.lib.resources
        print("progress", progress(report["history"]), specialists(report["history"]), flush=True)
        save(args.output, report)
        gc.collect()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--trace", type=Path)
    p.add_argument("--reprofile", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--width", type=int, default=6)
    p.add_argument("--capacity", type=int, default=2048)
    p.add_argument("--lengths", nargs="+", type=int, default=[16, 256, 1024])
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=17211)
    p.add_argument("--change-arithmetic", action="store_true")
    args = p.parse_args()
    if (
        min(args.width, args.epochs, args.repeats, args.steps, *args.lengths) < 1
        or max(args.lengths) + args.steps > args.capacity
    ):
        p.error("Invalid search budget or position range")
    main(args)
