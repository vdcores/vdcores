"""Compare the public ATen argmax dispatcher with compiled argmax warp instructions."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from inst_compiler import compile_program
from inst_partition_check import sample_program
from inst_runtime import CompiledProgram


def elapsed_us(replay):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(48):
        replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / 48


def benchmark(batch, width):
    ir = sample_program(batch, width)
    ir["model"] = {}
    x = torch.empty(batch, width, device="cuda", dtype=torch.bfloat16)
    plan = compile_program(ir, costs={"sample/cuda/aten": 0.01}, profiles=[])
    assert plan["macros"][0]["attrs"]["pair_body"] == "aten"
    run = CompiledProgram(plan, {"logits": x})
    run.capture()
    expected = torch.empty(batch, device="cuda", dtype=torch.int64)
    reference = torch.cuda.CUDAGraph()
    with torch.cuda.graph(reference):
        torch.argmax(x, dim=-1, out=expected)

    for idx in range(12):
        x.normal_()
        if idx % 3 == 0:
            x[:, 0] = x[:, -1] = float("nan")
        elif idx % 3 == 1:
            x.fill_(-float("inf"))
        else:
            x.fill_(-3)
            x[:, 1], x[:, -1] = -0.0, 0.0
        run.graph.replay()
        reference.replay()
        assert torch.equal(run.outputs["token"], expected)

    samples = []
    replays = [run.graph.replay, reference.replay]
    for idx in range(11):
        pair = [None, None]
        for j in [0, 1] if idx % 2 else [1, 0]:
            pair[j] = elapsed_us(replays[j])
        samples.append(pair)
    return dict(batch=batch, width=width, samples_us=samples, checks=12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    header = Path(torch.__file__).parent / "include/ATen/native/SharedReduceOps.h"
    rows = [benchmark(b, w) for b, w in [(1, 128256), (8, 128256), (3, 2051), (2, 9)]]
    report = dict(
        torch=torch.__version__,
        gpu=str(torch.cuda.get_device_properties(0).uuid),
        header_sha256=hashlib.sha256(header.read_bytes()).hexdigest(),
        results=rows,
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
