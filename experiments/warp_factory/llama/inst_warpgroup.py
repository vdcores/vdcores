"""Place a register/shared CUTLASS GMMA atom on four consecutive Hopper warps."""


def specialize(s, seq, make):
    """Replace the abstract contraction while retaining its normalization and epilogue SSA."""
    begin = next(i for i, op in enumerate(seq) if op["op"] == "loop.k.begin")
    end = next(i for i, op in enumerate(seq) if op["op"] == "loop.k.end")
    ready = next(i["inputs"][0] for i in seq if i["op"] == "load.activation.fragment")
    prefix = []
    prime = make("weight.prime.register", ["weight"], ["first_packet"])
    for op in seq[:begin]:
        if op["op"] == "load.weight.prefetch":
            prefix.append(prime)
        elif op["op"] == "pdl.acquire":
            prefix.append(
                make("pdl.acquire", ["activation", "first_packet"], ["ready"])
            )
        else:
            prefix.append(op)
    if not s.acquire:
        prefix.append(prime)
    # Immutable A is independent of both the activation acquire and the B producer.
    prefix += [
        make("activation.stage.shared", [ready], ["b_stage"]),
    ]
    staged = "b_stage"
    if not s.input_fragments and not s.norm_ranks:
        prefix += [
            make("copy.commit", [staged], ["b_issued"]),
            make("copy.wait", ["b_issued"], ["b_copied"]),
        ]
        staged = "b_copied"
    prefix += [
        make("activation.publish", [staged, "first_packet"], ["b_shared"]),
        make("loop.k.begin", ["initial", "b_shared"], ["iter", "acc0"]),
    ]
    loop = []
    for k in range(0, s.depth, s.issue_group):
        for j in range(k, k + s.issue_group):
            p = j // 4
            if j % 4 == 0:
                loop.append(
                    make(
                        "load.weight.packet",
                        ["weight", "iter", "first_packet"],
                        [f"p{p}"],
                        packet=p,
                    )
                )
            loop += [
                make("decode.weight.fragment", [f"p{p}", "weight"], [f"a{j}"], step=j),
                make("gmma.descriptor.b", ["b_shared", "iter"], [f"b{j}"], step=j),
            ]
        fragments = [f"a{j}" for j in range(k, k + s.issue_group)]
        loop.append(make("warpgroup.fence", [f"acc{k}", *fragments], [f"issue{k}"]))
        token = f"issue{k}"
        for j in range(k, k + s.issue_group):
            loop.append(
                make("wgmma.m64n8k16.rs", [token, f"a{j}", f"b{j}"], [f"flight{j}"])
            )
            token = f"flight{j}"
        last = k + s.issue_group
        loop += [
            make("warpgroup.commit", [token], [f"committed{last}"]),
            make("warpgroup.wait", [f"committed{last}", *fragments], [f"acc{last}"]),
        ]
    result = prefix + loop + seq[end:]
    compute = 4 * s.k_groups
    total = compute + s.loader_warps + int(bool(s.a_stages))
    for inst in result:
        op = inst["op"]
        if op in ("activation.stage.shared", "copy.commit", "copy.wait"):
            first, count, width = (
                (compute, s.loader_warps, 32) if s.loader_warps else (0, compute, 32)
            )
        elif op.startswith(("warpgroup.", "wgmma.")):
            first, count, width = 0, compute, 128
        elif op in (
            "partial.reduce.warps",
            "bf16.round",
            "silu",
            "gate.multiply",
            "residual.add",
            "output.store",
            "rounded.store",
        ) or op.startswith("argmax."):
            first, count, width = 0, 4, 32
        elif op in (
            "activation.publish",
            "pdl.trigger",
            "pdl.acquire",
            "cta.broadcast",
        ) or op.startswith("norm_"):
            first, count, width = 0, total, 32
        else:
            first, count, width = 0, compute, 32
        inst["execution"] = {
            "first_warp": first,
            "warp_count": count,
            "collective_threads": width,
        }
    return result


LOOP_OPS = {
    "gmma.descriptor.b",
    "warpgroup.fence",
    "wgmma.m64n8k16.rs",
    "warpgroup.commit",
    "warpgroup.wait",
}


def lower(s, i):
    op, a, v = i["op"], i["inputs"], i["outputs"]
    w = s.warps
    placement = i.get("execution", {})
    loader = placement.get("first_warp", 0) > 0
    place = f"StripePlacement<{w},{s.k_groups}>"
    readers = s.k_groups * 128
    dedicated = f"threadIdx.x >= {readers}"
    if op == "load.weight.prefetch":
        # The first actual register load is hoisted across the acquire below.
        return ""
    if op == "weight.prime.register":
        return (
            f"packed_packet::Quartet prime{{}}; if(threadIdx.x < {readers}) "
            f"prime=early_packet<{w},{s.tile_group},{s.packets}>(weight,tile,{place}::packet(first),{place}::rank(first,warp),lane);"
        )
    if op == "activation.stage.shared":
        count = s.cols // 8 + 7 if s.batch == 1 else s.cols
        tid, stride = (
            (
                f"threadIdx.x-{32 * placement['first_warp']}",
                str(32 * placement["warp_count"]),
            )
            if loader
            else ("threadIdx.x", str(readers))
        )
        return (
            f"__shared__ __align__(128) uint4 staged_b[{count}]; "
            + (f"if({dedicated}) " if loader else f"if(threadIdx.x < {readers}) ")
            + f"stage_activation<{s.cols},{s.batch},{str(s.input_fragments).lower()},"
            f"{str(bool(s.norm_ranks)).lower()}>(staged_b,activation,{tid},{stride});"
        )
    if op in ("copy.commit", "copy.wait"):
        call = "commit_group()" if op == "copy.commit" else "wait_group<0>()"
        return (
            f"if({dedicated}) " if loader else f"if(threadIdx.x < {readers}) "
        ) + f"copy_async::{call};"
    if op == "activation.publish":
        return (
            'asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); __syncthreads();'
            + (f" if({dedicated}) return;" if s.loader_warps else "")
        )
    if op == "loop.k.begin":
        unroll = "" if s.unroll_k else " 1"
        return f"float4 accum=initial;\n#pragma unroll{unroll}\nfor(int iter=first;iter<end;iter+={s.depth // 4}) {{"
    if op == "load.weight.packet":
        p = i["attrs"]["packet"]
        expr = f"load_packet<{w},{s.tile_group},{s.packets}>(weight,tile,{place}::packet(iter+{p}),{place}::rank(iter+{p},warp),lane)"
        return f"auto {v[0]}=" + (f"iter==first?prime:{expr};" if not p else expr + ";")
    if op == "gmma.descriptor.b":
        step = i["attrs"]["step"]
        return (
            f"auto {v[0]}=b_descriptor<{s.batch}>(staged_b,{place}::k_tile(iter+{step // 4},warp,{step % 4}));"
        )
    if op == "warpgroup.fence":
        return (
            " ".join(f"wg_operand({val});" for val in ["accum", *a[1:]])
            + " cute::warpgroup_arrive();"
        )
    if op == "wgmma.m64n8k16.rs":
        return f"gmma_rs({a[1]},{a[2]},accum);"
    if op == "warpgroup.commit":
        return "cute::warpgroup_commit_batch();"
    if op == "warpgroup.wait":
        return "cute::warpgroup_wait<0>(); " + " ".join(
            f"wg_operand({val});" for val in ["accum", *a[1:]]
        )
    if op == "loop.k.end":
        return "} auto loop_sum=accum;"
    if s.k_groups == 1:
        if op in ("partial.publish", "cta.sync"):
            return ""
        if op == "partial.reduce.warps":
            return f"auto reduced={a[0]};"
    if op == "cta.sync":
        retire = "" if s.cluster_reduce else " if(warp) return;"
        return f'asm volatile("bar.sync 1, {readers};" ::: "memory");' + retire
    return None


def donor_headers(upstream):
    import hashlib
    import os
    import sys
    from pathlib import Path

    include = Path(os.environ.get("CUTLASS_PATH", sys.prefix)) / "include"
    hashes = {}
    for root, path, expected in (
        (
            include,
            "cute/arch/mma_sm90_gmma.hpp",
            "3c7eb20a05841cb2e8ebf6de16c1c2451b1a315e9398a66f9ef45f5b69639108",
        ),
        (
            include,
            "cute/arch/copy_sm90_desc.hpp",
            "8fee5344c919e47bcb9329be5424630bf88ea7bf97fee6c3ad1ec61b5ae6cc37",
        ),
        (
            include,
            "cute/arch/copy_sm90_tma.hpp",
            "78d928e2551e698a46fe7f282792613cc9ca6dc679a00a8914e918de618b19e7",
        ),
        (
            upstream / "include",
            "flashinfer/cp_async.cuh",
            "957a02a9d471280d333d7a2a98729f3753de69041870526e73a4f47bc6c94f06",
        ),
    ):
        file = root / path
        if (
            not file.exists()
            or hashlib.sha256(file.read_bytes()).hexdigest() != expected
        ):
            raise ValueError(
                f"Expected pinned donor {file}. Set CUTLASS_PATH to a CUTLASS 4.8.0 checkout for CuTe."
            )
        hashes[path] = expected
    return include, hashes
