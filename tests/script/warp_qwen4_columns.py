"""Compare two physical cache layouts with the same policy, causal prefixes and reduction order."""

import argparse
import json
import random
import sys
from pathlib import Path

import torch
from warp_qwen4_compare import FACTORY, fingerprint, prompts
from warp_qwen4_connections import paired
from warp_qwen4_prefixes import LENGTHS

sys.path.insert(0, str(FACTORY))
from inst_evolve import save
from qwen4.cuda import flow_version
from qwen4.prefix import columns, shared_prefixes
from qwen4.runtime import MAX_CONTEXT, Decoder
from qwen4.tune import read
from qwen4.weights import load


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    parent = read(args.parent)
    checkpoint = fingerprint(json.loads((args.model / "model.safetensors.index.json").read_text()))
    if checkpoint != parent["checkpoint"]:
        raise ValueError("Wrong model")
    policy = parent["validation"]["policy"]
    inputs = prompts(args.model, LENGTHS)
    weights = load(args.model)
    torch.cuda.empty_cache()
    model = Decoder(weights, MAX_CONTEXT, reverse_index=False)
    # Both graphs use the same physical buffer. Convert only the immutable
    # rows, before timing, then invert the permutation before rewinding.
    snaps = shared_prefixes(model, args.prefix_bank, inputs, checkpoint, args.steps, offload=True)
    torch.cuda.empty_cache()
    trials = {"original": model.install(policy)}
    model.reverse_index = True
    trials["reversed"] = model.install(policy)

    def invert(n):
        for k, t in model.state.items():
            if k.endswith(".index_cache"):
                for chunk in t[4 : 4 + n // 4].split(16384):
                    chunk.copy_(columns(chunk))

    rng = random.Random(args.seed)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    rows = {}
    order = list(trials)
    for n in inputs:
        samples = {k: [] for k in trials}
        snaps[n].resident(True)
        reference = None
        for i in range(args.repeats + 1):
            rng.shuffle(order)
            for key in order:
                schedule = trials[key]
                snaps[n].rewind(model)
                if key == "reversed":
                    invert(n)
                model.schedule = schedule
                model.graph = schedule[0][1]
                if not i:
                    logits = []
                    for _ in range(args.steps):
                        model.run(1)
                        logits.append(model.buf["logits"].clone())
                    logits = torch.stack(logits)
                    if reference is None:
                        reference = logits
                    elif not torch.equal(logits, reference) or not reference.isfinite().all():
                        raise AssertionError(f"Logits at {n} depend on the index layout")
                    if key == "reversed":
                        invert(n)
                    continue
                events[0].record()
                model.run(args.steps)
                events[1].record()
                events[1].synchronize()
                samples[key].append(events[0].elapsed_time(events[1]) / args.steps)
                if key == "reversed":
                    invert(n)
        snaps[n].resident(False)
        rows[n] = dict(samples=samples, exact_logits=True)
        print(n, paired(rows, "reversed", "original")[n], flush=True)
    save(
        args.output,
        dict(
            checkpoint=checkpoint,
            backend=flow_version(),
            policy=fingerprint(policy),
            steps=args.steps,
            seed=args.seed,
            repeats=args.repeats,
            uuid=str(torch.cuda.get_device_properties(0).uuid),
            rows=rows,
            paired=paired(rows, "reversed", "original"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prefix-bank", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=73567)
    parser.add_argument("--repeats", type=int, default=9)
    run(parser.parse_args())
