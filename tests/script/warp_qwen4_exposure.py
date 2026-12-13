"""Reconcile per-instruction timing with the union of active GPU intervals."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median

import torch
from warp_qwen4_compare import FACTORY, fingerprint, prompts
from warp_qwen4_prefixes import LENGTHS

sys.path.insert(0, str(FACTORY))
from inst_evolve import save
from qwen4.cuda import flow_version
from qwen4.observe import exposed, observe
from qwen4.prefix import shared_prefixes
from qwen4.program import program
from qwen4.runtime import MAX_CONTEXT, Decoder
from qwen4.tune import read
from qwen4.weights import load


def costs(samples, policy):
    _, regions = program(True)
    names = {}
    for r in regions:
        group = r.kind
        if group == "mv":
            group += "." + r.reads[0].split(".")[-1]
        for pc in range(r.first, r.end):
            link = policy["flow"].get(str(pc), {}).get("link")
            names[str(pc)] = group if link in (None, "indexed") else link
    totals = []
    for sample in samples:
        cells = Counter()
        for pc, ns in exposed(sample["intervals"]).items():
            cells[names[pc]] += ns
        assert sum(cells.values()) == round((sample["span"] - sample["idle"]) * 1000)
        totals.append(cells)
    return {k: median(row[k] for row in totals) / 1000 for k in sorted(set().union(*totals))}


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    target = read(args.policy)
    checkpoint = fingerprint(json.loads((args.model / "model.safetensors.index.json").read_text()))
    if target["checkpoint"] != checkpoint or target["config"]["backend"] != flow_version():
        raise ValueError("Wrong model or backend")
    policies = target["validation"]["policy"]
    inp = prompts(args.model, LENGTHS)
    weights = load(args.model)
    torch.cuda.empty_cache()
    m = Decoder(weights, MAX_CONTEXT)
    snaps = shared_prefixes(
        m, args.prefix_bank, {n: inp[n] for n in args.points}, checkpoint, args.repeats, offload=True
    )
    torch.cuda.empty_cache()
    result = {}
    for n, snap in snaps.items():
        snap.resident(True)
        policy = next(p for i, p in reversed(policies) if n >= i)
        result[n] = {}
        for name, cfg in (
            (
                "parent",
                next(
                    t for g, t in zip(target["config"]["groups"], target["initial"], strict=True) if n in g
                ),
            ),
            ("chosen", policy),
        ):
            prof = observe(
                m, cfg, [n], args.repeats, snapshots=snaps, dense=n + args.repeats <= 2051, trace=True
            )
            samples = prof["rows"][n]["samples"]
            for row in samples:
                del row["roles"]
            table = costs(samples, cfg)
            result[n][name] = dict(cost=table, samples=samples)
            print(n, name, Counter(table).most_common(10), flush=True)
        snap.resident(False)
    save(
        args.output,
        dict(
            profiles=result,
            checkpoint=checkpoint,
            policy=fingerprint(policies),
            backend=flow_version(),
            uuid=str(torch.cuda.get_device_properties(0).uuid),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prefix-bank", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--points", type=int, nargs="+", default=[16, 8192, 131072, 1048511], choices=LENGTHS
    )
    parser.add_argument("--repeats", type=int, default=7)
    run(parser.parse_args())
