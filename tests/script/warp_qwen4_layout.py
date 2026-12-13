"""Search cross-position ownership and warp counts with paired, causal graph replays."""

import argparse
import json
import random
import sys
from pathlib import Path
from statistics import median

import torch
from warp_qwen4_compare import FACTORY, fingerprint, prompts
from warp_qwen4_prefixes import LENGTHS

sys.path.insert(0, str(FACTORY))
from inst_evolve import digest, save
from qwen4.converge import confirmed, ratio
from qwen4.cuda import InfeasiblePlacement, flow_version
from qwen4.prefix import shared_prefixes
from qwen4.runtime import MAX_CONTEXT, Decoder
from qwen4.tune import read
from qwen4.weights import load
from qwen4.window import options_for_window, window_plan


def moves(width, best, first, overrides=None):
    """Try independent neighbors and move several axes together on the first pass."""
    factors = [j for j in range(1, width + 1) if not width % j]
    if first:
        yield dict(gather=True)
        anchor = dict(gather=True, mix=width, grid=dict(out_warps=4))
        yield anchor
        yield dict(anchor, split_share=1)
        yield dict(anchor, split_share=1, grid=dict(out_warps=2, projection=4))
        yield dict(anchor, mix=1, split_share=1)
    else:
        yield dict(best, gather=not best.get("gather"))
        for k in ("mix", "split_share"):
            for j in factors:
                yield dict(best, **{k: j})
        for k, options in dict(out_warps=(2, 4, 8, 16), projection=(2, 4, 8), up_warps=(4, 8, 16)).items():
            for j in options:
                yield dict(best, grid={**best.get("grid", {}), k: j})

        if overrides:
            # The verifier changes live register counts. Re-tile each
            # inherited projection independently, including odd widths.
            grid = best.get("grid", {})
            base = grid.get("tile_warps", overrides)
            yield dict(best, grid=dict(grid, tile_warps={}))
            for shape, original in overrides.items():
                here = base.get(shape, original)
                for w in sorted({1, 2, 4, 8, 16, 32, max(1, here - 1), min(32, here + 1)}):
                    if w != base.get(shape):
                        yield dict(best, grid=dict(grid, tile_warps={**base, shape: w}))


def measure(snapshots, refs, candidates, repeats, rng):
    first = candidates["incumbent"]
    model = first.model
    width = first.width
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    rows = {}
    for n, snapshot in snapshots.items():
        ids, logits = refs[n]
        snapshot.rewind(model)
        first.reset()
        # Each graph reads the same immutable prefix and row zero and
        # overwrites all its own append rows. No proposal is committed.
        for plan in candidates.values():
            plan.verify(ids[:width])
            if not torch.equal(plan.logits, logits[:width]):
                raise AssertionError((n, width, plan.placement))
        samples = {k: [] for k in candidates}
        keys = list(samples)
        for _ in range(repeats):
            rng.shuffle(keys)
            for key in keys:
                start.record()
                candidates[key].graph.replay()
                stop.record()
                stop.synchronize()
                samples[key].append(start.elapsed_time(stop))
        rows[n] = dict(samples=samples, median_ms={k: median(v) for k, v in samples.items()})
    return rows


def search(args, m, options, width, snapshots, refs):
    rng = random.Random(args.seed + width)
    record = dict(rounds=[], chosen={})
    seen = {digest({})}
    current = window_plan(m, width, options, {}, search=True)
    overrides = options.get("tile_warps") if args.tile_widths else None
    for i in range(args.rounds):
        configs = {}
        screen = {}
        for choice in moves(width, record["chosen"], i == 0, overrides):
            key = digest(choice)
            if key in seen:
                continue
            seen.add(key)
            try:
                trial = window_plan(m, width, options, choice, states=current.rows, search=True)
            except InfeasiblePlacement as error:
                record.setdefault("infeasible", {})[key] = dict(plan=choice, reason=str(error))
                continue
            configs[key] = choice
            screen[key] = measure(snapshots, refs, {"incumbent": current, key: trial}, args.repeats, rng)
            del trial
        if not configs:
            record["stop"] = "exhausted"
            break
        finalists = sorted(configs, key=lambda k: ratio(screen[k], k))[:2]
        plans = {"incumbent": current}
        for k in finalists:
            plans[k] = window_plan(m, width, options, configs[k], states=current.rows, search=True)
        check = measure(snapshots, refs, plans, args.confirm, rng)
        winner = min(
            (k for k in finalists if confirmed(check, k, args.gain)),
            key=lambda k: ratio(check, k),
            default=None,
        )
        record["rounds"].append(dict(configs=configs, screen=screen, confirmation=check, promotion=winner))
        print(width, i, len(configs), configs.get(winner), flush=True)
        if not winner and i:
            record["stop"] = "plateau"
            break
        if winner:
            current = plans[winner]
            record["chosen"] = configs[winner]
        del plans
    record.setdefault("stop", "budget")
    start = window_plan(m, width, options, {}, states=current.rows)
    # Compile the selected forms in isolation just as the application does.
    end = window_plan(m, width, options, record["chosen"], states=current.rows)
    final = measure(snapshots, refs, dict(incumbent=start, chosen=end), args.confirm, rng)
    record["validation"] = final
    record["resized"] = dict(incumbent=start.resized, chosen=end.resized)
    if not confirmed(final, "chosen", args.gain):
        record["rejected"] = record["chosen"]
        record["chosen"] = {}
    print(
        "selected",
        width,
        record["chosen"],
        {n: round(v["median_ms"]["chosen"], 3) for n, v in final.items()},
        flush=True,
    )
    return record


@torch.inference_mode()
def main(args):
    torch.set_num_threads(4)
    parent = read(args.parent)
    checkpoint = fingerprint(json.loads((args.model / "model.safetensors.index.json").read_text()))
    if parent["checkpoint"] != checkpoint:
        raise ValueError("Checkpoint mismatch")
    policy = parent["validation"]["policy"]
    options = options_for_window(policy)
    inputs = prompts(args.model, LENGTHS)
    weights = load(args.model)
    torch.cuda.empty_cache()
    m = Decoder(weights, MAX_CONTEXT)
    m.install(policy)
    points = shared_prefixes(m, args.prefix_bank, {n: inputs[n] for n in args.points}, checkpoint, 8)
    refs = {}
    for n, s in points.items():
        s.rewind(m)
        ids = []
        logits = []
        for j in range(8):
            ids.append(int(m.buf["history"][n + 2 + j]))
            m.run(1)
            logits.append(m.buf["logits"].clone())
        refs[n] = ids, torch.stack(logits)
    # After the last reference replay, verifier plans read the original
    # weights. Release the scalar graphs before their packet allocations.
    torch.cuda.synchronize()
    m.schedule = ()
    m.graph = None
    if hasattr(m, "packets"):
        m.packets.clear()
    torch.cuda.empty_cache()
    config = dict(
        checkpoint=checkpoint,
        backend=flow_version(),
        policy=options,
        seed=args.seed,
        rounds=args.rounds,
        points=args.points,
        repeats=args.repeats,
        confirm=args.confirm,
        gain=args.gain,
        device=str(torch.cuda.get_device_properties(0).uuid),
    )
    if args.tile_widths:
        config["tile_widths"] = True
    result = read(args.output) if args.resume else dict(**config, widths={})
    if any(result[k] != v for k, v in config.items()):
        raise ValueError("Changed layout experiment")
    for width in args.widths:
        if str(width) not in result["widths"]:
            result["widths"][str(width)] = search(args, m, options, width, points, refs)
            save(args.output, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--prefix-bank", type=Path, required=True)
    p.add_argument("--points", type=int, choices=LENGTHS, nargs="+", default=[16, 131072, 1048511])
    p.add_argument(
        "--widths",
        type=int,
        nargs="+",
        choices=(2, 3, 4, 6, 8),
        default=[8, 6, 4, 3, 2],
    )
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--confirm", type=int, default=7)
    p.add_argument("--gain", type=float, default=0.003)
    p.add_argument("--seed", type=int, default=18571)
    p.add_argument(
        "--tile-widths",
        action="store_true",
        help="Re-tile inherited projection widths per verification window",
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
