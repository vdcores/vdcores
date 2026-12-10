"""Verify generated dense producer/consumer PDL edges and split/rounded memory transfers."""

import argparse
import ctypes
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import inst_dense
import packed
import packed_packet
import torch
from executor import DecodeProgram, build_library


@torch.inference_mode()
def run(output):
    torch.manual_seed(743)
    shell = DecodeProgram.__new__(DecodeProgram)
    shell.device = torch.device("cuda")
    shell.lib = build_library()
    shell.lib.wf_graph_pdl_edges.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
    ]
    codec = packed.build_library()
    first = inst_dense.DenseSpec(
        2048,
        2048,
        3,
        role="out",
        warps=8,
        splits=2,
        residual=True,
        materialize="rounded",
    )
    last = inst_dense.DenseSpec(1024, 2048, 3, role="projection", warps=8)
    early = replace(
        first,
        trigger=True,
        reduce_acquire=True,
        reduce_trigger=True,
        epilogue_acquire=True,
        epilogue_trigger=True,
    )
    wait = replace(last, acquire=True)
    lib = inst_dense.compile_many([first, last, early, wait])

    def encoded(s):
        source = (
            torch.randn((s.rows, s.cols), device="cuda", dtype=torch.bfloat16) * 0.01
        )
        lane = torch.empty_like(source)
        shell.call("pack", source, lane, s.rows, s.cols, 0)
        return packed_packet.prepare_from_dense(codec, lane, s.warps, lane_repair=True)

    a, z = encoded(first), encoded(last)
    x = torch.zeros((3, 2048), device="cuda", dtype=torch.bfloat16)
    residual = torch.empty_like(x)
    graphs = {}
    streams = {}
    meta = {}
    for name, s, t in (("cuda", first, last), ("pdl", early, wait)):
        parts = torch.empty((2, 3, 2048), device="cuda", dtype=torch.float32)
        rounded = torch.empty_like(x)
        summed = torch.empty_like(x)
        result = torch.empty((3, 1024), device="cuda", dtype=torch.bfloat16)
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph):
            lib.project(s, a, x, partial=parts)
            lib.reduce(s, parts, rounded)
            lib.epilogue(s, rounded, summed, residual)
            lib.project(t, z, summed, result)
        n = ctypes.c_int()
        err = shell.lib.wf_graph_pdl_edges(graph.raw_cuda_graph(), ctypes.byref(n))
        if err or n.value != (3 if name == "pdl" else 0):
            raise ValueError(f"Captured {name} edge count {n.value}, error {err}")
        graphs[name] = graph
        streams[name] = [parts, rounded, summed, result]
        meta[name] = {"verified_programmatic_edges": n.value, "cuda_nodes": 4}
    for r in range(40):
        x.normal_()
        residual.normal_()
        for name in ("cuda", "pdl"):
            for t in streams[name]:
                t.fill_(float("nan"))
            graphs[name].replay()
        for a, z in zip(streams["cuda"], streams["pdl"], strict=True):
            if not torch.isfinite(z).all().item() or not torch.equal(a, z):
                raise ValueError(f"Produced values differ at replay {r}")
    receipt = {
        "device": torch.cuda.get_device_name(),
        "replays": 40,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "edges": meta,
        "cuda_library": lib.manifest,
        "verification": "Four-node chain: split projection, FP32 collect into rounded BF16, residual epilogue, next projection. Before every replay poison all four intermediates and replace activation/residual. All partials, rounded rows, residual result and following dot compare bitwise.",
    }
    output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(meta, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    run(p.parse_args().output)
