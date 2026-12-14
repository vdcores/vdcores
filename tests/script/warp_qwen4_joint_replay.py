"""Compare greedy and full-logit serial replay across each cut and at capacity."""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "experiments/warp_factory")
)
from qwen4 import schedule
from qwen4.iteration import Decoder, Group
from qwen4.prefix import Rewind, columns, restore, slices
from qwen4.schedule import Placement
from qwen4.selection import install, resolve
from warp_qwen4_greedy import (
    FACTORY,
    LENGTHS,
    MAX_CONTEXT,
    fingerprint,
    load,
    prompts,
    read,
)

RESULTS = FACTORY / "results"


def operands(compiler, parent):
    """Check the actual physical buffer selected by the inherited long-prefix move."""
    _, _, meta = resolve(parent)
    p = Placement(**meta["selection"][-1])
    options = parent["policy"][-1][1]
    compiler.prepare([p])

    def targets(limit):
        plans = compiler.programs(options, replace(p, limit=limit, deferred_mib=0))
        return {pc: op for pc, (_, _, _, op) in plans.items() if op is not None}

    wide, narrow, dynamic = targets(0), targets(-1), targets(124)
    affected = {pc for pc, op in wide.items() if op is compiler.encoded[4][0]}
    assert affected and wide.keys() == narrow.keys()
    assert dynamic.keys() == wide.keys() - affected
    for pc in affected:
        assert narrow[pc] is compiler.rotated[0]
    for pc in dynamic:
        assert wide[pc] is narrow[pc] is dynamic[pc]
    print("Checked physical projection hints at", sorted(affected), flush=True)


def replay(m, reference, selected, steps):
    # Keep the cache resident. At full capacity there is little headroom
    # for additional GPU copies of the projection.
    start = m.pos
    snapshot = Rewind(m, offload=True)

    def outputs():
        rows = dict(slices(m.state, start, start + steps))
        rows.update({k: m.buf[k] for k in ("position", "history", "x", "token")})
        return rows

    def check(expected):
        assert m.pos == start + steps
        for k, v in outputs().items():
            assert torch.equal(expected[k], v.cpu()), (start, k)

    m.schedule = reference
    logits, tokens = [], []
    for _ in range(steps):
        m.run(1)
        tokens.append(m.buf["token"].cpu())
        logits.append(m.buf["logits"].cpu())
    expected = {k: v.cpu() for k, v in outputs().items()}
    snapshot.rewind(m)
    m.schedule = selected
    for i in range(steps):
        m.run(1)
        top = logits[i].float().flatten()
        bound = m.greedy.scratch[3].cpu().flatten()
        assert torch.isfinite(top).all() and torch.all(bound >= top), (start, i)
        assert m.buf["token"].item() == tokens[i].item() == top.argmax().item(), (
            start,
            i,
        )
    check(expected)
    snapshot.rewind(m)
    m.run(steps)
    check(expected)
    snapshot.rewind(m)
    print(
        "Checked IDs, bounds and state from",
        start,
        "steps",
        steps,
        "scores",
        steps * top.numel(),
        flush=True,
    )


@torch.no_grad()
def verify(args):
    torch.set_num_threads(4)
    report, parent = read(args.policy), read(args.parent)
    index = json.loads((args.model / "model.safetensors.index.json").read_text())
    assert report["config"]["parent"] == fingerprint(parent)
    assert report["checkpoint"] == parent["checkpoint"] == fingerprint(index)
    ids = prompts(args.model, LENGTHS)[max(LENGTHS)]
    w = load(args.model)
    torch.cuda.empty_cache()
    m = Decoder(w, MAX_CONTEXT)
    ref = m.install(parent["policy"])
    if args.stress_links:
        backend, _, metadata = resolve(report)
        # Joint policies predate linked groups. Use the iteration compiler
        # for those policies and preserve the graph compiler for lane maps.
        if "schedule" not in report["config"]:
            backend = schedule
        plans = [
            Placement(
                **(
                    v
                    | dict(
                        repeat=(3, 4, 2, 3)[i],
                        join=("fold", "pdl", "pdl", "fold")[i],
                        retire=i == 1,
                        entry_warps=5,
                        broadcast_rows=4,
                        disjoint=i == 0,
                    )
                )
            )
            for i, v in enumerate(metadata["selection"])
        ]
        backend.Compiler(m).install(report["policy"], plans)
        for (_, group), plan in zip(reversed(m.schedule), plans, strict=True):
            assert isinstance(group, Group) and group.repeat == plan.repeat
    else:
        install(m, report)
    operands(m.greedy, parent)
    selected = m.schedule
    previous = 0
    for n in [cut for cut, _ in report["policy"][1:]] + [len(ids)]:
        # Restore the snapshot immediately preceding this milestone.
        start = previous
        while True:
            entry = json.loads((args.prefix_bank / f"after-{start}.json").read_text())
            assert start < entry["end"] <= n
            if entry["end"] == n:
                break
            start = entry["end"]
        assert previous < start <= n - 6
        restore(m, args.prefix_bank, ids[:start], report["checkpoint"], previous)
        m.state["history"][start + 2 : n + 2].copy_(
            torch.tensor(ids[start:n], dtype=torch.int32)
        )
        m.state["position"][1] = n
        m.run(n - start - 6)
        replay(m, ref, selected, 70)
        m.run(6)
        tensors = torch.load(
            args.prefix_bank / f"{n}.pt",
            mmap=True,
            weights_only=True,
            map_location="cpu",
        )
        for k, v in slices(m.state, start, n):
            saved = tensors[k]
            if k.endswith(".index_cache") and m.reverse_index and saved.numel():
                saved = columns(saved)
            assert torch.equal(v.cpu(), saved), (n, k)
        assert m.buf["token"].item() == entry["token"]
        print("Reproduced causal state at", n, flush=True)
        previous = n


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy", type=Path, default=RESULTS / "inst-qwen4-joint-h100.json.gz"
    )
    parser.add_argument(
        "--parent", type=Path, default=RESULTS / "inst-qwen4-pipeline-h100.json.gz"
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prefix-bank", type=Path, required=True)
    parser.add_argument(
        "--stress-links",
        action="store_true",
        help="Stress non-dividing PDL and fused iteration groups with the joint policy",
    )
    verify(parser.parse_args())
