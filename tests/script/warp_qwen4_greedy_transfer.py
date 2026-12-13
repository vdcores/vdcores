"""Reprice variable work on new question endings inside a long causal context."""

import argparse
import json
import random
import sys
from dataclasses import replace
from pathlib import Path

import torch
from tokenizers import Tokenizer
from warp_qwen4_greedy import FACTORY, LENGTHS, fingerprint, measure, prompts, reference

sys.path.insert(0, str(FACTORY))
from inst_evolve import digest, save
from qwen4 import greedy, repair
from qwen4.converge import confirmed, ratio
from qwen4.prefix import Rewind, shared_prefixes
from qwen4.runtime import MAX_CONTEXT, Decoder
from qwen4.tune import read
from qwen4.weights import load


def contrasts(p):
    """Hold all other placements fixed across width, prelaunch and restoration trials."""
    wide = replace(p, bits=4)
    candidates = {
        "selected": p,
        "alternate": replace(p, bits=7 - p.bits),
        "handoff": replace(wide, pdl=not wide.pdl),
        "paired": replace(wide, one="local/paired/80", two="local/linear/64", pdl=False),
        "both": replace(wide, one="local/paired/80", two="local/linear/64", pdl=True),
    }
    unique = {}
    for name, plan in candidates.items():
        if plan not in unique.values():
            unique[name] = plan
    return unique


def decide(samples, threshold):
    """Reapply the search's paired test, including the per-prompt regression guard."""
    rows = {}
    for i, case in enumerate(samples):
        row = case["row"]
        rows[i] = {k: dict(row[k], incumbent=row[k]["selected"]) for k in ("samples", "median_ms")}
    names = set(rows[0]["samples"]) - {"incumbent", "selected"}
    return min(
        (k for k in sorted(names) if confirmed(rows, k, threshold)),
        key=lambda k: ratio(rows, k),
        default="selected",
    )


@torch.inference_mode()
def main(args):
    torch.set_num_threads(4)
    if args.search.resolve() == args.output.resolve():
        raise ValueError("Store qualification separately from the search")
    report = read(args.search)
    cfg = report["config"]
    checkpoint = fingerprint(json.loads((args.model / "model.safetensors.index.json").read_text()))
    if (
        report["checkpoint"] != checkpoint
        or cfg["repair"] != repair.version()
        or cfg["selector"] != greedy.version()
        or report["policy"] != report["validation"]["policy"]
        or cfg["uuid"] != str(torch.cuda.get_device_properties(0).uuid)
    ):
        raise ValueError("Qualification requires the same checkpoint, backend, policy and device")
    start, options = report["policy"][-1]
    points = cfg["groups"][-1]
    if points[0] != start or points[-1] + 64 > MAX_CONTEXT:
        raise ValueError("Unexpected long-region sweep")
    policy = report["validation"]["placements"]
    plans = contrasts(repair.Placement(**policy[-1]))
    tok = Tokenizer.from_file(str(args.model / "tokenizer-compat/tokenizer.json"))
    texts = json.loads(args.suffixes.read_text())
    endings = [tok.encode(t, add_special_tokens=False).ids for t in texts]
    if not endings or any(not v or len(v) > 32 for v in endings):
        raise ValueError("Supply a nonempty list of 1–32 token endings")
    w = load(args.model)
    torch.cuda.empty_cache()
    model = Decoder(w, MAX_CONTEXT)
    compiler = repair.Compiler(model)
    compiler.prepare(plans.values())
    base = model.install(report["policy"])
    compiler.view.index_lib = model.index_lib
    compiler.view.flow_workspace = model.flow_workspace
    compiler.prepare_tiles(options, plans.values())
    graphs = {"incumbent": base}
    for name, p in plans.items():
        graphs[name] = ((0, compiler.capture(options, p)),)
    inputs = {n: ids for n, ids in prompts(args.model, LENGTHS).items() if n in points}
    snaps = shared_prefixes(model, args.prefix_bank, inputs, checkpoint, 64, offload=True)
    rng = random.Random(cfg["seed"] + 7652)
    cases = []
    for n, snap in snaps.items():
        trials = [[]]
        if n in (points[0], points[-1]):
            trials += endings
        for ids in trials:
            length = n + len(ids)
            steps = 32 if ids else 64
            snap.rewind(model)
            model.schedule = base
            if ids:
                # Replace the predicted continuation by the supplied prompt ending.
                model.state["history"][n + 2 : length + 2].copy_(
                    torch.tensor(ids, dtype=torch.int, device="cuda")
                )
                model.state["position"][1] = length
                model.run(len(ids))
            first = int(model.state["history"][length + 2])
            s = Rewind(model, offload=True)
            refs = reference(model, base, s, steps)
            tokens = [first] + refs[1].float().argmax(1).tolist()
            rows = measure(
                compiler,
                graphs,
                {length: s},
                {length: refs},
                steps,
                cfg["confirm"],
                rng,
                verify=True,
                queue_stats=True,
            )
            row = rows[str(length)]
            cases.append(dict(prefix=n, ending=ids, steps=steps, tokens=tokens, row=row))
            print(n, len(ids), {k: round(v, 5) for k, v in row["median_ms"].items()}, flush=True)
    pick = decide(cases, cfg["gain"])
    report["qualification"] = dict(
        parent=digest(report),
        endings=endings,
        plans={k: p.record() for k, p in plans.items()},
        samples=cases,
        selected=pick,
        placements=policy[:-1] + [plans[pick].record()],
    )
    save(args.output, report)
    print("Deployment", pick, plans[pick].record())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prefix-bank", type=Path, required=True)
    parser.add_argument("--search", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suffixes", type=Path, default=FACTORY / "qwen4/holdout.json")
    main(parser.parse_args())
