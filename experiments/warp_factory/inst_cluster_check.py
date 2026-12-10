"""Exercise ordinary and clustered graph nodes with fresh BF16 inputs on every replay."""

import argparse
import json
from pathlib import Path
import torch
from inst_cluster import Unavailable
from inst_compiler import compile_program
from inst_ir import value
from inst_recompose_check import program
from inst_runtime import CompiledProgram
from inst_tune import profile


def build(b, size):
    ir = program(b, size, False)
    vals = ir["values"]
    vals["in"] = value([b, size], role="input")
    vals["row"]["role"] = "temp"
    vals["out"] = value([b, size])
    vals["side"] = value([b, size], role="input")
    ir["instructions"].insert(
        0, dict(op="silu", inputs=["in"], outputs=["row"], attrs={})
    )
    ir["instructions"].append(
        dict(op="mul", inputs=["norm", "side"], outputs=["out"], attrs={})
    )
    ir["outputs"] = {"result": "out", "normalized": "norm", "row": "row"}
    return ir


@torch.inference_mode()
def run():
    torch.manual_seed(37411)
    rows = []
    for b in (1, 3):
        size = 2048
        ir = build(b, size)
        for ranks in (1, 2, 4, 8, 16):
            for strategy in ("cuda", "pdl"):
                schedule = {"normalization": {"norm_cluster": ranks}}
                plan = compile_program(
                    ir,
                    profiles=[],
                    schedule_profile=profile(ir, schedule, 90),
                    strategy=strategy,
                )
                args = {
                    k: torch.randn(shape, device="cuda", dtype=torch.bfloat16)
                    for k, shape in [
                        ("in", (b, size)),
                        ("gamma", (size,)),
                        ("side", (b, size)),
                    ]
                }
                try:
                    runner = CompiledProgram(plan, args)
                except Unavailable as exc:
                    rows.append(
                        dict(
                            batch=b,
                            ranks=ranks,
                            strategy=strategy,
                            unavailable=str(exc),
                        )
                    )
                    continue
                runner.capture()
                counts = runner.captured_edges
                assert len(plan["macros"]) == 3 and counts["pdl"] == (
                    2 if strategy == "pdl" else 0
                ), (plan["macros"], counts)
                for _ in range(12):
                    for t in args.values():
                        t.normal_()
                    for t in runner.outputs.values():
                        t.fill_(float("nan"))
                    runner.graph.replay()
                    row = torch.nn.functional.silu(args["in"].float()).bfloat16()
                    norm = (
                        row.float()
                        * torch.rsqrt(
                            row.float().square().mean(-1, keepdim=True) + 1e-5
                        )
                        * args["gamma"].float()
                    ).bfloat16()
                    torch.testing.assert_close(
                        row, runner.outputs["row"], atol=2e-5, rtol=0.008
                    )
                    torch.testing.assert_close(
                        norm, runner.outputs["normalized"], atol=2e-5, rtol=0.009
                    )
                    torch.testing.assert_close(
                        (runner.outputs["normalized"] * args["side"]),
                        runner.outputs["result"],
                        atol=0,
                        rtol=0,
                    )
                rows.append(
                    dict(
                        batch=b,
                        ranks=ranks,
                        strategy=strategy,
                        edges=counts,
                        clusters=runner.libraries["donor"].cluster_info,
                        replays=12,
                    )
                )
                runner.calls.clear()
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(run(), indent=2) + "\n")
