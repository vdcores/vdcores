"""Check the fixed placement of the original BF16 RMS and fused residual retirement."""

import argparse
import json
import statistics
from pathlib import Path

import torch
from executor import DecodeProgram, build_library


def time_graph(f):
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        f()
    for _ in range(5):
        g.replay()
    samples = []
    for _ in range(7):
        a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        a.record()
        for _ in range(50):
            g.replay()
        b.record()
        b.synchronize()
        samples.append(a.elapsed_time(b) * 20)
    return samples


@torch.inference_mode()
def run(path):
    torch.manual_seed(779)
    dev = torch.device("cuda")
    probe = DecodeProgram.__new__(DecodeProgram)
    probe.device = dev
    probe.lib = build_library()
    results = []
    for batch in range(1, 9):
        x = torch.randn(batch, 4096, device=dev, dtype=torch.bfloat16)
        w = torch.randn(4096, device=dev, dtype=torch.bfloat16)
        reference = torch.empty_like(x)
        eps = 1e-5
        probe.call("norm", x, w, reference, batch, eps, 0)
        y = torch.empty_like(x)
        for name in ("stock", "fixed", "staged"):

            def action():
                if name == "stock":
                    probe.call("norm", x, w, y, batch, eps, 0)
                else:
                    probe.call(
                        "fixed_norm", x, w, y, batch, eps, 0, int(name == "staged")
                    )

            action()
            if not torch.equal(y.view(torch.int16), reference.view(torch.int16)):
                raise RuntimeError(f"Changed BF16 RMS at {batch=} {name=}")
            samples = time_graph(action)
            results.append(
                dict(
                    batch=batch,
                    kind=name,
                    median_us=statistics.median(samples),
                    samples_us=samples,
                )
            )
        # Reuse the verified B fragment permutation as an independent layout oracle.
        import packed_multi

        expected_b = packed_multi.pack_activation(
            packed_multi.build_library(), reference
        )
        actual_b = torch.empty_like(expected_b)

        def write_b():
            probe.call("fixed_norm", x, w, actual_b, batch, eps, 0, 2)

        write_b()
        if not torch.equal(expected_b, actual_b):
            raise RuntimeError(f"Changed normalized MMA B fragment in batch {batch}")
        samples = time_graph(write_b)
        results.append(
            dict(
                batch=batch,
                kind="staged_mma_b",
                median_us=statistics.median(samples),
                samples_us=samples,
            )
        )

        for splits in (2, 4, 8):
            parts = torch.randn(splits, batch, 4096, device=dev)
            ordered = parts[0].clone()
            for tail in parts[1:]:
                ordered += tail
            hidden = ordered.bfloat16() + x
            probe.call("norm", hidden, w, reference, batch, eps, 0)
            got_hidden = torch.empty_like(x)

            def fused():
                probe.call(
                    "collect_norm", parts, x, w, got_hidden, y, batch, splits, eps, 0
                )

            fused()
            if not torch.equal(
                hidden.view(torch.int16), got_hidden.view(torch.int16)
            ) or not torch.equal(y.view(torch.int16), reference.view(torch.int16)):
                raise RuntimeError(f"Changed BF16 collect/RMS at {batch=} {splits=}")
            samples = time_graph(fused)
            results.append(
                dict(
                    batch=batch,
                    kind="collect_norm",
                    splits=splits,
                    median_us=statistics.median(samples),
                    samples_us=samples,
                )
            )
    path.write_text(json.dumps(results, indent=2) + "\n")
    for b in (1, 8):
        print(
            b,
            [(r["kind"], round(r["median_us"], 2)) for r in results if r["batch"] == b],
            flush=True,
        )


@torch.inference_mode()
def check_fp32(path):
    import ctypes
    import packed
    import packed_multi

    torch.manual_seed(913)
    lib = packed.load_library("rms_fp32")
    pack = packed_multi.build_library()
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    lib.wf_rms_fp32.argtypes = [
        ptr,
        ptr,
        ptr,
        integer,
        ctypes.c_float,
        integer,
        integer,
        ptr,
    ]
    records = []
    for batch in range(1, 9):
        x = torch.randn(batch, 4096, device="cuda", dtype=torch.bfloat16)
        gamma = torch.randn(4096, device="cuda", dtype=torch.bfloat16)
        for scale in (0.0, 1e-5, 1.0, 500.0):
            data = (x * scale).contiguous()
            out = torch.empty_like(data)
            stream = torch.cuda.current_stream().cuda_stream

            def launch(target, fragment):
                err = lib.wf_rms_fp32(
                    data.data_ptr(),
                    gamma.data_ptr(),
                    target.data_ptr(),
                    batch,
                    1e-5,
                    int(fragment),
                    0,
                    stream,
                )
                if err:
                    raise RuntimeError(
                        f"FP32 normalization launch failed with CUDA error {err}"
                    )

            launch(out, False)
            reference = (
                data.double()
                * torch.rsqrt(data.double().square().mean(-1, keepdim=True) + 1e-5)
                * gamma.double()
            )
            rounded = reference.bfloat16()
            torch.testing.assert_close(
                out.double(), rounded.double(), rtol=2**-7, atol=1e-12
            )
            expected_b = packed_multi.pack_activation(pack, out)
            actual_b = torch.empty_like(expected_b)
            launch(actual_b, True)
            if not torch.equal(actual_b, expected_b):
                raise ValueError(
                    "Direct normalized MMA B differs from the separately packed output"
                )
            records.append(
                dict(
                    batch=batch,
                    scale=scale,
                    max_error_fp64=(reference - out.double()).abs().max().item(),
                    differing_bf16_words=(rounded != out).sum().item(),
                    fragment_bitwise=True,
                )
            )
    path.write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--fp32-only", action="store_true")
    args = ap.parse_args()
    (check_fp32 if args.fp32_only else run)(args.output)
