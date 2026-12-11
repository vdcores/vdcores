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

    def instructions(body):
        return [{k: v for k, v in inst.items() if k != "execution"} for inst in body]

    single = replace(spec, compute_groups=1)
    one = inst_dense.instruction_lists(single)["dense"]
    assert instructions(one) == instructions(seq)
    assert one[ops.index("wgmma.m64n8k16.rs")]["execution"]["warp_count"] == 4
    assert one[ops.index("packet.copy.async")]["execution"]["first_warp"] == 4
    assert single.work_packets == 2 * spec.work_packets

    for ranks in (0, 1):
        for point in ("entry", "after_acquire", "input_ready"):
            mma = inst_dense.DenseSpec(256, 1024, 1, acquire=True)
            for base, move in (
                (single, "packet.prefill.copy"),
                (replace(mma, preload_warps=1), "preload.issue"),
                (mma, "load.weight.prefetch"),
            ):
                placed = replace(base, norm_ranks=ranks, a_prefill_at=point)
                plan = inst_dense.instruction_lists(placed)
                inst_dense.emit(placed, plan)
                names = [i["op"] for i in plan["dense"]]
                copy = names.index(move)
                assert (copy < names.index("pdl.acquire")) == (point == "entry")
                if ranks:
                    assert (copy < names.index("norm_load")) == (point != "input_ready")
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
    from inst_warp_order import WarpOrder
    for groups, window, atom, phase in (
        (2, 0, "mma", "operand"),
        (4, 2, "mma", "issue"),
        (2, 1, "wgmma_rs", "issue"),
        (2, 2, "wgmma_rs", "retire"),
    ):
        ref = replace(base, warps=4, atom=atom, depth=8)
        specs.extend([ref, replace(ref, warp_order=WarpOrder(phase, groups, groups-1, window))])
    for splits, policy in ((1, "progress"), (2, "progress_hint"), (3, "progress_on_full")):
        ref = replace(base, batch=3, splits=splits)
        specs.extend([ref, replace(ref, a_stages=2, packet_order=policy)])
    specs.extend([base, replace(base, preload_warps=1, preload_issuer=1)])
    specs.extend([base, replace(base, atom="wgmma_rs", splits=2, cluster_reduce=True)])
    specs.extend([base, replace(base, depth=12, prefetch="decoded_all")])
    for groups in (1, 2):
        for knobs in (
            dict(depth=8, batch=3, b_producer="loader_pair", weight_layout="tile8"),
            dict(depth=4, a_stages=2, a_prefill=2, weight_layout="k-major"),
            dict(depth=4, splits=2, cluster_reduce=True),
        ):
            ref_spec = replace(base, warps=4, batch=knobs.get("batch", 1),
                               depth=knobs["depth"], weight_layout=knobs.get("weight_layout", "row"))
            candidate = replace(ref_spec, atom="wgmma_rs", compute_groups=groups, **knobs)
            specs.extend([ref_spec, candidate])
    lib = inst_dense.compile_many(specs)
    print(lib.path, flush=True)
    codec = packed.build_library()
    matrix = torch.randint(-8, 9, (256, 1024), device="cuda").bfloat16()
    # Mix exponent ranges so each schedule consumes both packed values and
    # verbatim repairs. Every row is an integer multiple of one power of two.
    matrix[: matrix.shape[0] // 2].mul_(2**-10)
    original = packed_packet.prepare_from_dense(
        codec, lane_weight([matrix], False), 2, lane_repair=True
    )
    layouts = {}
    for base, group in zip(specs[::2], specs[1::2]):
        key = (base.warps, base.weight_layout)
        if key not in layouts:
            layouts[key] = inst_dense.prepare_weight(original, base)
        weights = layouts[key]
        x = torch.randint(-4, 5, (base.batch, base.cols), device="cuda").bfloat16()
        ref = (x.float() @ matrix.float().T).bfloat16()
        if base.input_fragments:
            x = packed_multi.pack_activation(packed_multi.build_library(), x).view(
                torch.bfloat16
            )
        for spec in (base, group):
            y = torch.full_like(ref, float("nan"))
            if spec.global_partials:
                partial = torch.empty((spec.splits, *ref.shape), device="cuda", dtype=torch.float32)
                lib.project(spec, weights, x, partial=partial)
                lib.reduce(spec, partial, y)
            else:
                lib.project(spec, weights, x, y)
            torch.testing.assert_close(y, ref, atol=0, rtol=0)
        print(
            f"B{base.batch} {group.b_producer} {group.atom} groups={group.k_groups} "
            f"issue={group.issue_group} slots={group.a_stages} prefill={group.a_prefill} "
            f"split={group.splits} order={group.packet_order or group.warp_order} exact",
            flush=True,
        )


if __name__ == "__main__":
    main()
