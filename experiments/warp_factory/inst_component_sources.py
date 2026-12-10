"""Source receipts for the physical warp actions selected by the compiler."""

CUTLASS = "https://github.com/NVIDIA/cutlass/blob/098de2a652cf8f00fd70b2df54051c7eccbb855a/include/"
FLASHINFER = "https://github.com/flashinfer-ai/flashinfer/blob/f0f9df2bc4f0f8115cc128a6ea15891b2cd152bd/include/flashinfer/"
VLLM = "https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/csrc/activation_kernels.cu"
COLLECTIVE = (
    CUTLASS + "cutlass/gemm/collective/sm90_mma_tma_gmma_rs_warpspecialized.hpp"
)


def receipt(mode, source, symbol, **details):
    return dict(mode=mode, source=source, symbol=symbol, **details)


def component(op, macro):
    attrs = macro.get("attrs", {})
    if op.startswith("warpgroup.") or op == "wgmma.m64n8k16.rs":
        symbol = {
            "warpgroup.fence": "warpgroup_arrive",
            "warpgroup.wait": "warpgroup_wait<0>",
            "warpgroup.commit": "warpgroup_commit_batch",
            "wgmma.m64n8k16.rs": "SM90::GMMA::MMA_64x8x16_F32BF16BF16_RS::fma",
        }[op]
        return receipt(
            "direct",
            CUTLASS + "cute/arch/mma_sm90_gmma.hpp",
            symbol,
            donor_mainloop=COLLECTIVE,
        )
    if op in (
        "packet.copy.async",
        "packet.hint",
        "preload.issue",
        "packet.prefill.copy",
    ):
        symbol = "SM90_BULK_COPY_G2S::" + (
            "PREFETCH::copy" if op == "packet.hint" else "copy"
        )
        return receipt(
            "direct",
            CUTLASS + "cute/arch/copy_sm90_tma.hpp",
            symbol,
            donor_mainloop=COLLECTIVE,
        )
    if op in (
        "packet.init",
        "packet.slot.acquire",
        "packet.expect.bytes",
        "packet.wait.ready",
        "packet.release",
        "packet.prefill.expect",
        "preload.init",
        "preload.expect",
        "preload.wait",
    ):
        symbol = {
            "packet.init": "initialize_barrier",
            "packet.slot.acquire": "wait_barrier",
            "packet.expect.bytes": "set_barrier_transaction_bytes",
            "packet.wait.ready": "wait_barrier",
            "packet.prefill.expect": "set_barrier_transaction_bytes",
            "preload.init": "initialize_barrier",
            "preload.expect": "set_barrier_transaction_bytes",
            "preload.wait": "wait_barrier",
            "packet.release": "arrive_barrier",
        }[op]
        return receipt(
            "direct",
            CUTLASS + "cute/arch/copy_sm90_desc.hpp",
            symbol,
            protocol=CUTLASS + "cutlass/pipeline/sm90_pipeline.hpp",
        )
    if op in ("copy.commit", "copy.wait") or (
        op == "activation.stage.shared"
        and attrs.get("in_layout", "row") == "row"
        and not attrs.get("norm_ranks")
    ):
        symbol = {
            "copy.commit": "cp_async::commit_group",
            "copy.wait": "cp_async::wait_group<0>",
            "activation.stage.shared": "cp_async::load<128,kPrefetch>",
        }[op]
        return receipt(
            "direct",
            FLASHINFER + "cp_async.cuh",
            symbol,
            donor_mainloop=FLASHINFER + "attention/decode.cuh",
        )
    if op in (
        "norm_load",
        "norm_sumsq",
        "norm_reduce",
        "norm_apply",
        "norm.apply.register",
    ):
        adapter = (
            "llama/inst_norm_register.cuh"
            if attrs.get("norm_delivery") == "warp_registers"
            else "inst_donors/norm.cuh"
        )
        return receipt(
            "adapted", FLASHINFER + "norm.cuh", "RMSNormKernel", adapter=adapter
        )
    if macro["kind"] == "lane":
        return receipt("project", "inst_lane.py", "emit")
    if macro["kind"] == "ready_group":
        lane = macro["stages"][0]["kind"] == "pointwise"
        return receipt(
            "project",
            "inst_ready_lane.py" if lane else "inst_ready.py",
            "emit" if lane else "attention_code",
        )
    if op in ("attn_qk", "attn_online", "attn_pv"):
        return receipt(
            "direct" if op == "attn_pv" else "adapted",
            FLASHINFER + "attention/decode.cuh",
            "update_local_state" if op == "attn_pv" else "compute_qk",
            adapter="inst_donors/attention.cuh",
        )
    if op in ("attn_normalize", "attn_merge"):
        return receipt(
            "direct primitive",
            FLASHINFER + "attention/state.cuh",
            "state_t::normalize" if op == "attn_normalize" else "state_t::merge",
            adapter="inst_donors/attention.cuh",
        )
    if op == "argmax.load_pair":
        source = "https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/aten/src/ATen/native/SharedReduceOps.h"
        direct = attrs.get("pair_body") == "aten"
        return receipt(
            "direct primitive" if direct else "adapted",
            source,
            "ArgMaxOps<float>::reduce" if direct else "GreaterOrNan",
            adapter="inst_aten.cuh" if direct else "inst_misc.cuh",
        )
    if op == "silu":
        return receipt(
            "adapted",
            VLLM,
            "silu_kernel",
            adapter="llama/inst_dense.cuh"
            if macro["kind"] == "dense"
            else "inst_donors/pointwise.cuh",
        )
    if op in ("decode.weight.fragment", "weight.prime.fragment"):
        return receipt("project", "llama/packed_packet.cuh", "packed_packet::fragment")
    if op == "mma.m16n8k16":
        return receipt("project PTX", "llama/inst_dense.cuh", "inst_dense::mma")
    if op in ("activation.stage.shared", "gmma.descriptor.b"):
        return receipt(
            "project",
            "llama/inst_warpgroup.cuh",
            "stage_activation" if op == "activation.stage.shared" else "b_descriptor",
        )
    if op in ("rope_q", "rope_kv"):
        return receipt("project", "inst_donors/attention.cuh", op)
    if op == "embed.gather":
        return (
            receipt("project", "inst_misc.cuh", "embedding")
            if macro["kind"] == "embed"
            else receipt("project", "inst_donors/lower.py", "emit")
        )
    if op in ("weight.prime.register", "activation.publish"):
        return receipt("project", "llama/inst_warpgroup.py", "lower")
    if op.startswith("preload."):
        return receipt("project", "llama/inst_bulk_ring.py", "lower_preload")
    if op.startswith("packet."):
        return receipt("project", "llama/inst_bulk_ring.py", "lower")
    if macro["kind"].startswith("dense"):
        return receipt("project", "llama/inst_dense.py", "_emit_inst")
    if macro["kind"].startswith("argmax"):
        return receipt("project", "inst_misc.py", "emit")
    if macro["kind"] == "retire_norm":
        return receipt("project", "inst_retire.py", "emit")
    return receipt("project", "inst_donors/lower.py", "emit")


def attach(macros):
    sources = {}
    for macro in macros:
        ids = {}
        for op in dict.fromkeys(i["op"] for i in macro["insts"]):
            record = component(op, macro)
            if record:
                key = record["source"].rsplit("/", 1)[-1] + "#" + record["symbol"]
                if "adapter" in record:
                    key += "@" + record["adapter"]
                sources[key] = record
                ids[op] = key
        if ids:
            macro["component_sources"] = ids
    return sources
