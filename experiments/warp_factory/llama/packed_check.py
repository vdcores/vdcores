"""Check the split/collect and lane-packed activation ABI used by the graph composer."""

import packed
import packed_multi
import torch
from executor import DecodeProgram
from executor import build_library as action_library


@torch.inference_mode()
def main():
    torch.manual_seed(1904)
    codec = packed.build_library()
    b_library = packed_multi.build_library()
    shell = DecodeProgram.__new__(DecodeProgram)
    shell.lib = action_library()
    shell.device = torch.device("cuda")
    rows, cols, splits = 128, 4096, 4
    raw = (torch.randn(rows, cols, device="cuda") * 0.02).bfloat16()
    count = 0
    for stripe in (0, 8):
        dense = torch.empty_like(raw)
        shell.call("pack", raw, dense, rows, cols, stripe)
        for mode in (0, 1, 2, 3):
            w = packed.prepare(codec, dense, mode=mode, stripe=stripe)
            for batch in range(1, 9):
                x = torch.randn(batch, cols, device="cuda", dtype=torch.bfloat16)
                residual = torch.randn(batch, rows, device="cuda", dtype=torch.bfloat16)
                actual = torch.empty_like(residual)
                partial = torch.empty((splits, batch, rows), device="cuda", dtype=torch.float32)
                expected = torch.empty_like(actual)
                expected_partial = torch.empty_like(partial)
                packed.project(
                    codec,
                    dense,
                    x,
                    expected,
                    expected_partial,
                    residual,
                    rows,
                    cols,
                    batch,
                    8,
                    splits,
                    1,
                    stripe,
                )
                b = packed_multi.pack_activation(b_library, x)
                packed.project(
                    codec,
                    w,
                    b,
                    actual,
                    partial,
                    residual,
                    rows,
                    cols,
                    batch,
                    8,
                    splits,
                    1,
                    b_layout=True,
                )
                if not torch.equal(actual.view(torch.int16), expected.view(torch.int16)):
                    raise AssertionError(f"wrong layout result {mode=} {stripe=} {batch=}")
                actual.fill_(float("nan"))
                partial.fill_(float("nan"))
                packed.project(
                    codec,
                    w,
                    b,
                    actual,
                    partial,
                    residual,
                    rows,
                    cols,
                    batch,
                    8,
                    splits,
                    1,
                    b_layout=True,
                    defer_collect=True,
                )
                if not torch.equal(partial.view(torch.int32), expected_partial.view(torch.int32)):
                    raise AssertionError(f"wrong deferred FP32 partials {mode=} {stripe=} {batch=}")
                if not actual.isnan().all():
                    raise AssertionError("deferred projection wrote final output")
                count += 1
    print(
        f"{count} activation layouts passed exact BF16 output, FP32 partials and deferred write checks"
    )


if __name__ == "__main__":
    main()
