"""Provenance for the manual decomposition. This module does not download code."""

from .program import STAGES

HF = "https://github.com/huggingface/transformers/blob/3924b12e5eb50c905ddbca311c829b31e8b2707b/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py"
VLLM = "https://github.com/vllm-project/vllm/blob/5d8fb5b037fee1be5cb579ce992bf22ca201882e/"
FI = "https://github.com/flashinfer-ai/flashinfer/blob/af40ba3b27c126e67db8855c189c3b0669b353de/flashinfer/gdn_kernels/gdn_decode_pretranspose.py"
PTX = "https://docs.nvidia.com/cuda/parallel-thread-execution/index.html"
MODEL = "https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/96ea0a8503cae69ab63ba4710bce595e50d2998e"
MOE = VLLM + "vllm/model_executor/layers/fused_moe/fused_moe.py#L606-L626"

# The middle column identifies logical tile ownership before placement.
GROUPS = [
    (
        "embed",
        "16 x 128 E4M3 table columns and four BF16 streams",
        "Qwen4MoeTextNGramEmbedding",
        [HF + "#L792-L907", MODEL],
    ),
    (
        "ple_gate ple_add",
        "4 x 2048 channels, four taps at dilation three",
        "Qwen4MoeTextPLELayer",
        [HF + "#L908-L990"],
    ),
    ("norm", "2048-wide FP32 accumulator, BF16 affine output", "Qwen4MoeTextRMSNorm", [HF + "#L75-L99"]),
    (
        "mv",
        "8 BF16 elements per lane per step, FP32 dot and ordered stripe sum",
        "Qwen4MoeTextDecoderLayer projections, Hopper GEMV decomposition",
        [HF + "#L1521-L1574", PTX],
    ),
    (
        "activate",
        "8192 to 256 plus four injection scalars",
        "hc_down_silu_kernel, Hopper adaptation",
        [VLLM + "csrc/qwen4_exp/hc_down_silu.cu#L406", HF + "#L1490-L1520"],
    ),
    (
        "mix inject",
        "four parallel stream gates per output feature",
        "hc_up_gate_mix_kernel and Qwen4MoeTextGatedResidual",
        [VLLM + "csrc/qwen4_exp/hc_up_gate_mix.cu#L211", HF + "#L1490-L1520"],
    ),
    (
        "conv delta",
        "one FP32 state row per warp, four keys per lane",
        "gdn_decode_kernel_small_batch_pretranspose and torch_recurrent_gated_delta_rule",
        [FI + "#L49-L371", HF + "#L384-L646"],
    ),
    ("gated_norm", "128 elements per value head", "Qwen4MoeTextRMSNormGated", [HF + "#L103-L122"]),
    (
        "pool group_scores select",
        "mean over four keys, four query heads, top 512 completed groups",
        "Qwen4MoeTextQSAIndexer and select_compression_indices",
        [HF + "#L1180-L1244", HF + "#L1291-L1359"],
    ),
    (
        "rope scan",
        "256 channels, 64 rotary, eight queries per KV head",
        "Qwen4MoeTextAttention and eager_attention_forward",
        [HF + "#L1372-L1489"],
    ),
    (
        "route shared_act combine",
        "256 logits to eight probabilities plus one shared branch",
        "Qwen4MoeTextSparseMoeBlock",
        [HF + "#L647-L742"],
    ),
    (
        "quant requant",
        "one dynamic E4M3 scale per 128 features",
        "dynamic activation scale and SiLU",
        [MODEL, MOE, HF + "#L647-L703"],
    ),
    (
        "fp8",
        "16 rows x 128 K per warp, four m16n8k32 instructions, FP32 block scale",
        "fused_moe_kernel and PTX MMA operand mapping",
        [MOE, PTX + "#warp-level-matrix-fragment-mma-16832-float"],
    ),
    (
        "sample advance",
        "one greedy ID and one device cursor",
        "PyTorch argmax and WarpFactory feedback",
        ["https://docs.pytorch.org/docs/stable/generated/torch.argmax.html", "../inst_generation.py"],
    ),
]


def manifest():
    result = {}
    for groups, tile, source, links in GROUPS:
        for kind in groups.split():
            if kind in result:
                raise KeyError(kind)
            result[kind] = dict(actions=STAGES[kind].split(), tile=tile, source=source, links=links)
    if result.keys() != STAGES.keys():
        raise ValueError("Missing action provenance")
    return result


if __name__ == "__main__":
    import json

    print(json.dumps(manifest(), indent=2))
