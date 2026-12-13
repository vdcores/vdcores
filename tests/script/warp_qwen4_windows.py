"""Measure verification width, common packet reuse and proposal reliability together."""

import argparse
import random
import sys
import time
from pathlib import Path
from statistics import median

import torch
from warp_qwen4_compare import FACTORY, prompts
from warp_qwen4_prefixes import LENGTHS

sys.path.insert(0, str(FACTORY))
from inst_evolve import save
from qwen4.prefix import shared_prefixes
from qwen4.runtime import MAX_CONTEXT, Decoder
from qwen4.tune import read
from qwen4.weights import load
from qwen4.window import Lookup, Window, decode, options_for_window, verifier


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    version = read(args.parent)
    policy = version["validation"]["policy"]
    inputs = prompts(args.model, LENGTHS)
    weights = load(args.model)
    torch.cuda.empty_cache()
    m = Decoder(weights, MAX_CONTEXT)
    options = options_for_window(policy)
    base = verifier(m, options, [1, 2, 3, 4, 6, 8], reuse=0, direct=True)
    layouts = {"all": base}
    # Alter the number of positions owning each independent load. All
    # graphs commit to the same row zero, including direct singleton runs.
    for reuse in (1, 2, 4):
        layout = base.copy()
        for w in (4, 6, 8):
            if w % reuse or w == reuse:
                continue
            share = {n: reuse for n in (12352, 9216, 1281, 640, 2048, 260, 248320)}
            layout[w] = Window(m, w, options, share=share, states=base[w].rows)
            layout[w].states = base[w].states
        layouts[str(reuse)] = layout
    m.install(policy)
    checks = shared_prefixes(
        m, args.prefix_bank, {n: inputs[n] for n in args.points}, version["checkpoint"], 64
    )
    report = dict(
        parent=str(args.parent.name),
        checkpoint=version["checkpoint"],
        points={},
        seed=args.seed,
        device=str(torch.cuda.get_device_properties(0).uuid),
    )
    rng = random.Random(args.seed)
    for n, snap in checks.items():
        snap.rewind(m)
        first = int(m.state["history"][2 + n])
        expected = m.run(64).tolist()
        cases = {f"share-{name}": (layout, 3, 0.85) for name, layout in layouts.items()}
        for width in (2, 4, 6):
            cases[f"limit-{width}"] = ({k: v for k, v in base.items() if k <= width}, 3, 0.85)
        for count, confidence in ((1, 0.0), (1, 0.7), (2, 0.85), (3, 0.5), (4, 0.85), (8, 0.8)):
            cases[f"support-{count}-{confidence}"] = (base, count, confidence)
        samples = {k: [] for k in cases}
        commits = {}
        for i in range(args.repeats + 1):
            keys = list(cases)
            rng.shuffle(keys)
            for key in keys:
                plans, support, threshold = cases[key]
                snap.rewind(m)
                plans[max(plans)].reset()
                d = Lookup(inputs[n][-4096:] + [first], support=support)
                torch.cuda.synchronize()
                start = time.perf_counter()
                tokens, trace = decode(plans, d, 64, threshold)
                torch.cuda.synchronize()
                elapsed = (time.perf_counter() - start) * 1000 / 64
                if tokens != expected:
                    raise AssertionError(f"Changed greedy ids at {n} for {key}")
                if i:
                    samples[key].append(elapsed)
                commits[key] = trace
        results = {k: median(v) for k, v in samples.items()}
        report["points"][n] = dict(samples=samples, median_ms=results, commits=commits, serial=expected)
        save(args.output, report)
        print(n, {k: round(v, 4) for k, v in results.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--prefix-bank", type=Path, required=True)
    p.add_argument("--points", type=int, nargs="+", choices=LENGTHS, default=LENGTHS)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=20261213)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
