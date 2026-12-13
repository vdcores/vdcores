"""Load Qwen4-35B-A3B-FP8 text operands and pack E4M3 fragments once."""

import json
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open


def validate(config):
    c = config["text_config"]
    dims = dict(
        model_type="qwen4_moe_text",
        num_hidden_layers=40,
        hidden_size=2048,
        vocab_size=248320,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        hc_count=4,
        hc_lowrank=256,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        num_experts=256,
        num_experts_per_tok=8,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        output_gate_type="sigmoid",
        indexer_budget=2048,
        indexer_compress_ratio=4,
        ple_layer_ids=[2],
        ple_embed_dim=2048,
        ple_conv_kernel_size=4,
        hidden_act="silu",
        attention_bias=False,
        indexer_head_dim=128,
        indexer_kv_heads=1,
        indexer_n_heads=4,
        linear_conv_kernel_dim=4,
        ngram_size=3,
        heads_per_ngram=8,
        eos_token_id=248044,
        rms_norm_eps=1e-6,
    )
    quant = config["quantization_config"]
    if (
        any(c.get(k) != v for k, v in dims.items())
        or quant["weight_block_size"] != [128, 128]
        or quant["activation_scheme"] != "dynamic"
        or quant["quant_method"] != "fp8"
        or c["layer_types"] != (["linear_attention"] * 3 + ["full_attention"]) * 10
        or c["rope_parameters"]["rope_theta"] != 10000000
        or c["rope_parameters"]["partial_rotary_factor"] != 0.25
        or not c.get("norm_topk_prob", True)
    ):
        raise ValueError("Expected the Qwen4-35B-A3B-FP8 checkpoint and dynamic 128x128 blocks")
    return c


def pack(weight):
    """Order m16n8k32 A fragments as [expert,row tile,k tile,lane,reg,byte]."""
    e, n, k = weight.shape
    if weight.dtype != torch.float8_e4m3fn:
        raise ValueError("Expected E4M3 weights")
    return (
        weight.view(torch.uint8)
        .view(e, n // 16, 2, 8, k // 32, 2, 4, 4)
        .permute(0, 1, 4, 3, 6, 5, 2, 7)
        .contiguous()
        .view(e, n, k)
    )


def unpack(weight):
    e, n, k = weight.shape
    return (
        weight.view(e, n // 16, k // 32, 8, 4, 2, 2, 4)
        .permute(0, 1, 6, 3, 2, 5, 4, 7)
        .contiguous()
        .view(e, n, k)
        .view(torch.float8_e4m3fn)
    )


@torch.inference_mode()
def load(path):
    if torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("The Qwen4 action library targets Hopper sm_90a")
    path = Path(path)
    config = validate(json.loads((path / "config.json").read_text()))
    names = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    w = {}
    prefix = "model.language_model."
    with ExitStack() as stack:
        handles = {
            n: stack.enter_context(safe_open(path / n, framework="pt", device="cpu"))
            for n in set(names.values())
        }

        def cpu(k):
            k = prefix + k if k != "lm_head.weight" else k
            return handles[names[k]].get_tensor(k)

        def join(key, parts):
            data = [cpu(n + ".weight") for n in parts]
            w[key] = (torch.cat(data) if len(data) > 1 else data[0]).cuda()
            if w[key].dtype != torch.bfloat16:
                raise TypeError(key)

        def hyper(k, src, last=False):
            join(k + ".gamma", [src + ".hc_norm"])
            join(
                k + ".down",
                [src + ".input_mix_weight_down"] + ([] if last else [src + ".block_inject_weight"]),
            )
            join(k + ".up", [src + ".input_mix_weight_up"])

        join("embedding", ["embed_tokens"])
        join("head", ["lm_head"])
        hyper("last", "hyper_connection_mixer", True)
        ple = "layers.1.ple."
        pg = ple + "ple_embedding."
        w["meta"] = torch.cat(
            [cpu(pg + x) for x in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")]
        ).cuda()
        w["table_scale"] = cpu(pg + "ngram_embedding.weight_scale").cuda()
        cols = config["split_ngram_parts"]
        base = pg + "ngram_embedding.shard_"
        size = cpu(base + "0.weight").shape[0]
        table = torch.empty(cols, size, 128, dtype=torch.float8_e4m3fn, device="cuda")
        for i in range(cols):
            table[i].copy_(cpu(base + str(i) + ".weight"))
        meta = w["meta"]
        if meta.shape != (35,) or meta.dtype != torch.long or w["table_scale"].dtype != torch.bfloat16:
            raise ValueError("Invalid n-gram metadata")
        factors, sizes, starts = meta.split([3, 16, 16])
        if (
            (factors <= 0).any()
            or factors.max().item() * 248319 >= 2**63
            or (sizes <= 0).any()
            or (starts < 0).any()
        ):
            raise ValueError("Invalid n-gram hashing range")
        if table.numel() // 128 < (sizes + starts).max().item():
            raise ValueError("Incomplete n-gram embedding")
        w["table"] = table.flatten(0, 1)
        for name in ("norm_conv", "norm_query", "norm_key", "conv1d"):
            join("ple." + name, [ple + name])
        join("ple.kv", [ple + "key_proj", ple + "value_proj"])
        for i, kind in enumerate(config["layer_types"]):
            k = f"{i}."
            src = f"layers.{i}."
            for side in ("attn", "mlp"):
                hyper(k + side, src + side + "_hyper_connection")
            if kind == "linear_attention":
                m = src + "linear_attn."
                join(k + "in", [m + "in_proj_" + t for t in ("qkv", "z", "a", "b")])
                for name in ("norm", "conv1d"):
                    join(k + name, [m + name])
                for name in ("dt_bias", "A_log"):
                    w[k + name] = cpu(m + name).cuda()
                join(k + "out", [m + "out_proj"])
            else:
                m = src + "self_attn."
                join(k + "in", [m + t + "_proj" for t in "qkv"])
                for name in (
                    "q_norm",
                    "k_norm",
                    "indexer.q_layernorm",
                    "indexer.k_layernorm",
                    "indexer.index_qk_proj",
                ):
                    join(k + name, [m + name])
                join(k + "out", [m + "o_proj"])
            m = src + "mlp."
            join(
                k + "router",
                [
                    m + t
                    for t in (
                        "gate",
                        "shared_expert_gate",
                        "shared_expert.gate_proj",
                        "shared_expert.up_proj",
                    )
                ],
            )
            join(k + "shared", [m + "shared_expert.down_proj"])
            for name, parts in (("gu", ("gate", "up")), ("dn", ("down",))):
                keys = [m + f"experts.{j}.{t}_proj." for j in range(256) for t in parts]
                weights = torch.stack([cpu(n + "weight").view(torch.uint8) for n in keys]).cuda()
                w[k + name] = pack(weights.view(256, -1, weights.shape[-1]).view(torch.float8_e4m3fn))
                scales = torch.stack([cpu(n + "weight_scale_inv") for n in keys])
                if scales.dtype != torch.float32:
                    raise TypeError("Expected FP32 block scales")
                w[k + name + ".sc"] = scales.reshape(256, -1, scales.shape[-1]).cuda()
                del weights
    check_layout(w)
    return w


def check_layout(weights):
    """Validate all fixed-size pointer bindings before entering CUDA."""

    def expect(name, *shape, dtype=torch.bfloat16):
        t = weights[name]
        if t.dtype != dtype or tuple(t.shape) != shape or not t.is_contiguous():
            raise ValueError(f"Invalid {name} operand {t.dtype} {tuple(t.shape)}")

    def hyper(k, last=False):
        expect(k + ".gamma", 8192)
        expect(k + ".down", 256 if last else 260, 8192)
        expect(k + ".up", 8192, 256)

    expect("embedding", 248320, 2048)
    expect("head", 248320, 2048)
    expect("table_scale", 1)
    hyper("last", True)
    for name in ("norm_key", "norm_query", "norm_conv"):
        expect("ple." + name, 8192)
    expect("ple.kv", 10240, 2048)
    expect("ple.conv1d", 8192, 1, 4)
    for i in range(40):
        k = f"{i}."
        for group in ("attn", "mlp"):
            hyper(k + group)
        expect(k + "in", 9216 if i % 4 == 3 else 12352, 2048)
        expect(k + "out", 2048, 4096)
        if i % 4 == 3:
            for side in ("q", "k"):
                expect(k + side + "_norm", 256)
                expect(k + "indexer." + side + "_layernorm", 128)
            expect(k + "indexer.index_qk_proj", 640, 2048)
        else:
            expect(k + "norm", 128)
            expect(k + "conv1d", 8192, 1, 4)
            for name in ("A_log", "dt_bias"):
                expect(k + name, 32)
        expect(k + "router", 1281, 2048)
        expect(k + "shared", 2048, 512)
        for name, n, d in [("gu", 1024, 2048), ("dn", 2048, 512)]:
            expect(k + name, 256, n, d, dtype=torch.uint8)
            expect(k + name + ".sc", 256, n // 128, d // 128, dtype=torch.float32)
