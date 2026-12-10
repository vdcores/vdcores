"""Check parallel vocabulary retirement and compare it with installed torch.argmax."""

import argparse
import ctypes
import json
from pathlib import Path
import random
import statistics

import torch

from executor import VOCAB, build_library


def main(output):
    torch.manual_seed(791)
    lib = build_library()
    p, i = ctypes.c_void_p, ctypes.c_int
    lib.wf_argmax.argtypes = [p, p, p, i, i, i, p]
    results = []
    rng = random.Random(791)
    for b in range(1, 9):
        logits = torch.randn(b, VOCAB, device="cuda", dtype=torch.bfloat16)
        tests = [
            logits,
            logits[:, :65539].contiguous(),
            torch.full_like(logits, -float("inf")),
        ]
        special = torch.full_like(logits, -1)
        special[:, 3] = -0.0
        special[:, VOCAB - 1] = 0.0
        tests.append(special)
        mixed = logits.clone()
        mixed[:, 313] = float("nan")
        mixed[:, VOCAB - 2] = -float("nan")
        tests.append(mixed)
        graphs = {}
        chunk_sizes = [0, 256, 1024, 2048, 4096, 8192]
        for chunk in chunk_sizes:
            tokens = torch.empty((b,), device="cuda", dtype=torch.int64)
            work = torch.empty(
                (b, (VOCAB + 255) // 256), device="cuda", dtype=torch.int64
            )

            def run(x):
                if not chunk:
                    torch.argmax(x, dim=-1, out=tokens)
                    return
                e = lib.wf_argmax(
                    x.data_ptr(),
                    work.data_ptr(),
                    tokens.data_ptr(),
                    x.size(1),
                    b,
                    chunk,
                    torch.cuda.current_stream().cuda_stream,
                )
                if e:
                    raise RuntimeError(f"Greedy selection failed with CUDA error {e}")

            for x in tests:
                run(x)
                if not torch.equal(tokens, x.argmax(-1)):
                    raise AssertionError(
                        f"Wrong first greedy token for B{b}/width{x.size(1)}/chunk{chunk}"
                    )
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run(logits)
            for _ in range(4):
                graph.replay()
            graphs[chunk] = (graph, tokens, work)
        samples = {s: [] for s in chunk_sizes}
        for _ in range(7):
            rng.shuffle(chunk_sizes)
            for chunk in chunk_sizes:
                graph = graphs[chunk][0]
                a, z = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                a.record()
                for _ in range(20):
                    graph.replay()
                z.record()
                z.synchronize()
                samples[chunk].append(a.elapsed_time(z) * 50)
        results.append(dict(batch=b, passed=True, microseconds=samples))
        print(
            b,
            {s: round(statistics.median(values), 2) for s, values in samples.items()},
            flush=True,
        )
    output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
