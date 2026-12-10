"""Check Hopper warp placement, lossless fragment layout and each live output column."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import inst_dense
import packed
import packed_multi
import packed_packet
from inst_runtime import lane_weight


def check_placement():
    spec = inst_dense.DenseSpec(
        256,
        1024,
        1,
        warps=2,
        depth=4,
        atom="wgmma_rs",
        a_stages=2,
        a_prefill=2,
        acquire=True,
    )
    program = inst_dense.instruction_lists(spec)
    seq = program["dense"]
    ops = [i["op"] for i in seq]
    issue = seq[ops.index("wgmma.m64n8k16.rs")]
    assert issue["execution"] == {
        "first_warp": 0,
        "warp_count": 8,
        "collective_threads": 128,
    }
    producer = seq[ops.index("packet.copy.async")]
    assert (
        producer["execution"]["first_warp"] == 8
        and producer["execution"]["warp_count"] == 1
    )
    assert (
        ops.index("packet.prefill.copy")
        < ops.index("pdl.acquire")
        < ops.index("packet.wait.ready")
    )
    for mutation in ("split collective", "release before read"):
        broken = deepcopy(program)
        body = broken["dense"]
        if mutation == "split collective":
            body[ops.index("wgmma.m64n8k16.rs")]["execution"]["collective_threads"] = 32
        else:
            body.insert(
                ops.index("packet.read.shared"), body.pop(ops.index("packet.release"))
            )
        try:
            inst_dense.emit(spec, broken)
        except ValueError:
            continue
        raise AssertionError(f"accepted {mutation}")


def main():
    check_placement()
    torch.manual_seed(128)
    specs = []
    for batch, fragments, producer, period in (
        (1, False, "cooperative", 1),
        (1, True, "loader_warp", 4),
        (3, False, "loader_pair", 2),
        (8, True, "cooperative", 8),
    ):
        spec = inst_dense.DenseSpec(
            256, 1024, batch, warps=2, depth=8, input_fragments=fragments
        )
        specs.extend(
            [
                spec,
                replace(spec, atom="wgmma_rs", b_producer=producer, issue_group=period),
            ]
        )
    base = inst_dense.DenseSpec(256, 1024, 1, warps=2, depth=4)
    for atom in ("mma", "wgmma_rs"):
        for stages in (1, 2):
            specs.extend([base, replace(base, atom=atom, a_stages=stages)])
            specs.extend(
                [base, replace(base, atom=atom, a_stages=stages, a_prefill=stages)]
            )
    specs.extend([base, replace(base, preload_warps=1, preload_issuer=1)])
    specs.extend([base, replace(base, atom="wgmma_rs", splits=2, cluster_reduce=True)])
    specs.extend([base, replace(base, depth=12, prefetch="decoded_all")])
    lib = inst_dense.compile_many(specs)
    print(lib.path, flush=True)
    codec = packed.build_library()
    matrix = torch.randint(-8, 9, (256, 1024), device="cuda").bfloat16()
    # Mix exponent ranges so each schedule consumes both packed values and
    # verbatim repairs. Every row is an integer multiple of one power of two.
    matrix[: matrix.shape[0] // 2].mul_(2**-10)
    weights = packed_packet.prepare_from_dense(
        codec, lane_weight([matrix], False), 2, lane_repair=True
    )
    for base, group in zip(specs[::2], specs[1::2]):
        x = torch.randint(-4, 5, (base.batch, base.cols), device="cuda").bfloat16()
        ref = (x.float() @ matrix.float().T).bfloat16()
        if base.input_fragments:
            x = packed_multi.pack_activation(packed_multi.build_library(), x).view(
                torch.bfloat16
            )
        for spec in (base, group):
            y = torch.full_like(ref, float("nan"))
            lib.project(spec, weights, x, y)
            torch.testing.assert_close(y, ref, atol=0, rtol=0)
        print(
            f"B{base.batch} {group.b_producer} {group.atom} group={group.issue_group} slots={group.a_stages} prefill={group.a_prefill} split={group.splits} exact",
            flush=True,
        )


if __name__ == "__main__":
    main()
