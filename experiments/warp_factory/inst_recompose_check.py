"""Time fresh compiler output against FlashInfer RMSNorm and ATen gather + RMSNorm."""

import argparse
import json
import random
import statistics
from pathlib import Path

import torch

from inst_compiler import compile_program
from inst_ir import Builder
from inst_runtime import CompiledProgram
from inst_donors.original import production_norm


def program(batch, width, gather):
    ir = Builder({"eps": 1e-5}, batch, 1)
    if gather:
        ir.bind("ids", [batch], "input", dtype="i64")
        ir.bind("table", [128256, width], "weight")
    ir.bind("row", [batch, width], "temp" if gather else "input")
    ir.bind("gamma", [width], "weight")
    ir.bind("norm", [batch, width], "temp")
    ir.bind("inv", [batch], "temp", dtype="fp32")
    ir.bind("x", [], "fragment")
    ir.bind("sums", [], "fragment", dtype="fp32")
    if gather:
        ir.emit("embed.gather", ["ids", "table"], ["row"])
    ir.emit("norm_load", ["row"], ["x"])
    ir.emit("norm_sumsq", ["x"], ["sums"])
    ir.emit("norm_reduce", ["sums"], ["inv"])
    ir.emit("norm_apply", ["x", "gamma", "inv"], ["norm"])
    ir.program["outputs"] = {"norm": "norm"}
    if gather:
        ir.program["outputs"]["row"] = "row"
    return ir.program


@torch.inference_mode()
def measure(batch, width):
    refs = production_norm()

    def tensor(*shape):
        return torch.empty(shape, device="cuda", dtype=torch.bfloat16)

    table = tensor(128256, width)
    ids = torch.arange(batch, device="cuda") * 53 + 491
    row, gamma = tensor(batch, width), tensor(width)
    original_row, original_norm = torch.empty_like(row), torch.empty_like(row)
    results = []
    for gather in (False, True):
        plan = compile_program(program(batch, width, gather), profiles=[])
        bindings = {"gamma": gamma, **({"table": table, "ids": ids} if gather else {"row": row})}
        compiled = CompiledProgram(plan, bindings)

        def original():
            if gather:
                torch.index_select(table, 0, ids, out=original_row)
            x = original_row if gather else row
            rc = refs.original(
                x.data_ptr(),
                gamma.data_ptr(),
                original_norm.data_ptr(),
                batch,
                width,
                1e-5,
                torch.cuda.current_stream().cuda_stream,
            )
            if rc:
                raise RuntimeError(f"FlashInfer returned {rc}")

        graphs = []
        for call in (compiled.execute, original):
            call()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(32):
                    call()
            graphs.append(graph)
        unequal = 0
        for _ in range(12):
            row.normal_()
            gamma.normal_()
            table.index_copy_(0, ids, row)
            for graph in graphs:
                graph.replay()
            if gather:
                assert torch.equal(compiled.outputs["row"], original_row)
            unequal += (compiled.outputs["norm"] != original_norm).sum().item()
            torch.testing.assert_close(compiled.outputs["norm"], original_norm, rtol=0.008, atol=0)
        samples = [[], []]
        rng = random.Random(784)
        for _ in range(11):
            order = [0, 1]
            rng.shuffle(order)
            for i in order:
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                for _ in range(4):
                    graphs[i].replay()
                end.record()
                end.synchronize()
                samples[i].append(1000 * start.elapsed_time(end) / (32 * 4))
        candidate, reference = map(statistics.median, samples)
        results.append(
            dict(
                batch=batch,
                width=width,
                gather=gather,
                plan_sha256=compiled.plan_sha,
                program_sha256=plan["program_sha256"],
                decisions=plan["decisions"],
                reference_us=reference,
                compiled_us=candidate,
                speedup=reference / candidate,
                unequal_bf16=unequal,
                checked_words=12 * batch * width,
                samples_us=samples,
            )
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(876)
    report = dict(
        torch=torch.__version__,
        gpu=str(torch.cuda.get_device_properties(0).uuid),
        seed=876,
        results=[r for b in (1, 8) for w in (2048, 4096) for r in measure(b, w)],
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
