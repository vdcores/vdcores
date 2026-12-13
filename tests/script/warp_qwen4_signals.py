"""Compare overlapping launch intervals with independent paired latency measurements."""

import argparse
import json
import sys
from pathlib import Path
from statistics import median

import torch
from warp_qwen4_compare import FACTORY, fingerprint, prompts
from warp_qwen4_prefixes import LENGTHS

sys.path.insert(0, str(FACTORY))
from inst_evolve import digest, save
from qwen4 import evidence
from qwen4.cuda import flow_version
from qwen4.explore import prepare
from qwen4.observe import observe
from qwen4.prefix import shared_prefixes
from qwen4.runtime import MAX_CONTEXT, Decoder
from qwen4.tune import read
from qwen4.weights import load


def deltas(report, profiles):
    """Use differences of medians for separate profiles and paired trials for latency."""
    for key, profile in profiles.items():
        if key == "incumbent":
            continue
        pair = report["paired"][key]
        parent = pair["parent"]
        if parent not in profiles:
            continue
        ref = profiles[parent]
        for n, samples in profile["rows"].items():

            def change(field, data=samples, baseline=ref["rows"][n]):
                return median(s[field] for s in data) - median(s[field] for s in baseline)

            yield dict(
                arm=key,
                control=parent,
                prompt=int(n),
                pdl_us=change("pdl_us"),
                overlap_us=change("overlap"),
                span_us=change("span"),
                idle_us=change("idle"),
                paired_us=pair["rows"][str(n)]["median_us"],
            )


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    report = read(args.trials)
    checkpoint = fingerprint(json.loads((args.model / "model.safetensors.index.json").read_text()))
    evidence.validate(report, flow_version(), checkpoint)
    if not 1 <= args.repeats <= report["steps"]:
        raise ValueError("Profile only positions covered by the logit check")
    names = args.arms or list(report["arms"])
    arms = {}
    for name in names:
        parent = report["paired"][name]["parent"]
        if parent != "incumbent":
            arms[parent] = report["arms"][parent]
        arms[name] = report["arms"][name]
    inputs = prompts(args.model, LENGTHS)
    model = Decoder(load(args.model), MAX_CONTEXT)
    torch.cuda.empty_cache()
    points = list(map(int, report["rows"]))
    snaps = shared_prefixes(
        model,
        args.prefix_bank,
        {n: inputs[n] for n in points},
        checkpoint,
        args.repeats,
        offload=len(points) > 4,
    )
    trial = dict(seen=[], visits={}, rejected={})
    valid = prepare(model, {k: ("trace", p) for k, p in arms.items()}, trial)
    if valid.keys() != arms.keys():
        raise ValueError(trial["rejected"])
    profiles = {}
    for name, policy in {"incumbent": report["parent"], **arms}.items():
        print("trace", name, flush=True)
        trace = observe(model, policy, points, args.repeats, snapshots=snaps, edges=True)
        if model.flow_workspace.any():
            raise AssertionError("Undrained counters")
        profiles[name] = dict(
            calls=trace["calls"],
            pdl=trace["pdl"],
            rows={
                str(n): [{k: v for k, v in s.items() if k != "roles"} for s in row["samples"]]
                for n, row in trace["rows"].items()
            },
        )
    result = dict(
        trials=digest(report),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        repeats=args.repeats,
        profiles=profiles,
        deltas=list(deltas(report, profiles)),
    )
    save(args.output, result)
    for r in result["deltas"]:
        print(
            r["arm"],
            r["prompt"],
            *(round(r[k], 1) for k in ("pdl_us", "overlap_us", "span_us", "paired_us")),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prefix-bank", type=Path, required=True)
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--arms", nargs="+")
    run(parser.parse_args())
