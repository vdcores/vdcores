"""Compare converged policies with their parent on fresh autoregressive prefixes."""

import argparse
import json
from pathlib import Path

import torch
from inst_evolve import digest, save

from .converge import BASE, CASES, confirmed, ratio
from .runtime import Decoder
from .tune import evaluate, read, screen
from .validate import layout
from .weights import load


@torch.inference_mode()
def qualify(args):
    torch.set_num_threads(4)
    history = read(args.search)
    baseline = read(args.baseline)["validation"]["policy"]
    if (
        digest(baseline) != history["baseline"]
        or digest(json.loads((args.model / "model.safetensors.index.json").read_text()))
        != history["checkpoint"]
    ):
        raise ValueError("Search and control mismatch")
    if args.seed == history["seed"] or torch.cuda.get_device_name() != history["gpu"]:
        raise ValueError("Use a fresh seed on the same GPU model")
    if not all(history["cases"][case].get("stop") for case in CASES):
        raise ValueError("Both cache regimes must finish")
    w = load(args.model)
    validation = dict(seed=args.seed, repeats=args.repeats, steps=args.steps, measurements={}, decisions={})
    policy = []
    for case, (capacity, _) in CASES.items():
        m = Decoder(w, capacity)
        state = history["cases"][case]
        if digest(m.actions) != state["ir"] or m.lib.version != state["library"]:
            raise ValueError("Changed library or dataflow")
        validation["implementation"] = m.lib.version
        cut = 0 if case == "dense" else 2051
        lengths = (
            [16, 128, 256, 512, 1024, 1536, 2024] if case == "dense" else [16, 256, 1024, 2048, 4096, 8192]
        )
        best = dict(state["best"])
        # The selector is absent in small caches. In larger allocations its
        # early exit also avoids a redundant top-k before the first 513 groups.
        if case == "dense" and history["cases"]["indexed"]["best"].get("select_cta"):
            best["select_cta"] = True
        test = policy + [[cut, best]]
        rows = evaluate(
            m,
            {"candidate": test},
            screen(m, lengths, args.seed, baseline[0][1]),
            args.steps,
            args.repeats,
            args.seed + 1,
            True,
            control=baseline,
        )
        if case == "indexed":
            early = {str(n): rows.pop(str(n)) for n in lengths if n < 2048}
            validation["indexed_short"] = early
            if test[0] != baseline[0] and not confirmed(early, "candidate", history["threshold"]):
                raise ValueError("Short-context policy failed on an indexed cache")
        gain = 1 - ratio(rows, "candidate")
        accept = confirmed(rows, "candidate", history["threshold"])
        if accept:
            policy = test
        else:
            old = next(p for c, p in reversed(baseline) if c <= cut)
            policy.append([cut, old])
        validation["measurements"].update(rows)
        validation["decisions"][case] = dict(
            accepted=accept, latency_reduction=gain, layout=layout(m, policy[-1][1])
        )
        print(case, "accepted", accept, "reduction", gain, flush=True)
    validation["policy"] = policy if policy[0][1] != policy[1][1] else policy[:1]
    history["validation"] = validation
    save(args.output, history)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--search", required=True, type=Path)
    p.add_argument("--baseline", type=Path, default=BASE)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--seed", type=int, default=9318)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--repeats", type=int, default=9)
    args = p.parse_args()
    if args.repeats < 3 or not 4 <= args.steps <= 24:
        p.error("Use 4-24 steps and at least 3 repeats")
    qualify(args)
