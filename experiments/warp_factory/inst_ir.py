"""SSA warp instructions for a single decode step. Shapes denote logical tensors.

Each producer defines named fragment or tensor values for its consumers. Checkpoint bindings never name kernels.
"""

from __future__ import annotations

from collections import Counter


def model_shape(config):
    keys = {
        "hidden": "hidden_size",
        "intermediate": "intermediate_size",
        "layers": "num_hidden_layers",
        "heads": "num_attention_heads",
        "kv_heads": "num_key_value_heads",
        "vocab": "vocab_size",
        "eps": "rms_norm_eps",
    }
    dims = {name: config[key] for name, key in keys.items()}
    dims["head_dim"] = config.get("head_dim", dims["hidden"] // dims["heads"])
    if dims["hidden"] != dims["heads"] * dims["head_dim"] or dims["heads"] % dims["kv_heads"]:
        raise ValueError("Inconsistent query/head dimensions")
    return dims


def value(shape, dtype="bf16", role="temp", **kwargs):
    return {"shape": list(shape), "dtype": dtype, "role": role, **kwargs}


class Builder:
    def __init__(self, model, batch, context):
        self.program = dict(
            version=1,
            model=model,
            batch=batch,
            context=context,
            values={},
            instructions=[],
            dependencies=[],
            outputs={},
        )
        self.values = self.program["values"]

    def bind(self, name, shape, role, binding=None, dtype="bf16", **kw):
        if name in self.values:
            raise ValueError(f"Duplicate value {name}")
        self.values[name] = value(shape, dtype, role, **kw)
        if binding is not None:
            self.values[name]["binding"] = binding
        return name

    def emit(self, op, inputs, outputs, **attrs):
        self.program["instructions"].append(
            dict(op=op, inputs=list(inputs), outputs=list(outputs), attrs=attrs)
        )
        return len(self.program["instructions"]) - 1

    def order(self, producer, consumer, value, mapping="same_tile"):
        """Make completion of producer's mapped tiles a named input to consumer."""
        self.program["dependencies"].append(
            dict(producer=producer, consumer=consumer, value=value, mapping=mapping)
        )

    def local(self, scope, name, dtype="fp32"):
        return self.bind(f"{scope}/{name}", (), "fragment", dtype=dtype)


def validate(program):
    if program["version"] != 1 or program["batch"] < 1 or program["context"] < 1:
        raise ValueError("Invalid program version or extent")
    vals = program["values"]
    ready = {name for name, v in vals.items() if v["role"] in ("input", "cache", "weight")}
    counts = Counter()
    for pos, inst in enumerate(program["instructions"]):
        for name in inst["inputs"]:
            if name not in ready:
                raise ValueError(f"Read before definition at {pos}: {name}")
            counts[name] += 1
        for name in inst["outputs"]:
            if name in ready or name not in vals:
                raise ValueError(f"Invalid SSA definition at {pos}: {name}")
            ready.add(name)
            if "alias_of" in vals[name] and vals[name]["alias_of"] not in inst["inputs"]:
                raise ValueError(f"In-place write requires previous version of {name}")
    for name in program["outputs"].values():
        if name not in ready:
            raise ValueError(f"Missing program output {name}")
        counts[name] += 1
    return counts


def llama_program(config, batch, context=256):
    from llama.inst_dense import DenseSpec, instruction_lists

    m = model_shape(config)
    h, f, q, kv, d, v = (
        m[k] for k in ("hidden", "intermediate", "heads", "kv_heads", "head_dim", "vocab")
    )
    if not 1 <= batch <= 8 or context < 1:
        raise ValueError("Decode supports one through eight active requests and positive context")
    b = Builder(m, batch, context)
    ids = b.bind("ids", [batch], "input", "ids", "i64")
    embed = b.bind("embedding", [v, h], "weight", "model.embed_tokens.weight")
    c = b.bind("cos", [d], "input", "cos")
    s = b.bind("sin", [d], "input", "sin")
    x = b.bind("embedded", [batch, h], "temp")
    b.emit("embed.gather", [ids, embed], [x])

    def norm(name, x, binding):
        scope = name
        w = b.bind(name + ".gamma", [h], "weight", binding)
        xv = b.local(scope, "xv", "bf16")
        sums = b.local(scope, "warp_sums")
        inv = b.bind(name + ".inv", [batch], "temp", dtype="fp32")
        y = b.bind(name + ".out", [batch, h], "temp")
        b.emit("norm_load", [x], [xv])
        b.emit("norm_sumsq", [xv], [sums])
        b.emit("norm_reduce", [sums], [inv])
        b.emit("norm_apply", [xv, w, inv], [y])
        return y

    def dense(layer, role, x, weight_bindings, residual=None):
        scope = (f"L{layer}." if layer is not None else "") + role
        sizes = {
            "qkv": ([q * d, kv * d, kv * d], h),
            "out": ([h], h),
            "gateup": ([f, f], h),
            "down": ([h], f),
            "head": ([v], h),
        }
        heights, cols = sizes[role]
        rows = sum(heights)
        weights = [
            b.bind(bind, [n, cols], "weight", bind)
            for bind, n in zip(weight_bindings, heights, strict=True)
        ]
        out = b.bind(scope + ".out", [batch, f if role == "gateup" else rows], "temp")
        physical = dict(
            role=role,
            rows=rows,
            cols=cols,
            batch=batch,
            residual=residual is not None,
            warps=8,
            stages=4,
            splits=1,
            in_layout="row",
            out_layout="row",
            acquire=False,
        )
        insts = instruction_lists(DenseSpec.from_attrs(physical))["dense"]
        # Each invocation names the fragment it consumes and produces. A packed
        # read can bind multiple independent HF weight operands to a single tile.
        names = {"weight": weights, "activation": [x], "residual": [residual], "output": [out]}
        for inst in insts:
            inputs = [arg for i in inst["inputs"] for arg in names[i]]
            for o in inst["outputs"]:
                if o not in names:
                    outputs_of_op = {
                        "cta.sync": "token",
                        "load.weight.packet": "u32",
                        "decode.weight.fragment": "bf16",
                        "load.activation.fragment": "bf16",
                        "bf16.round": "bf16",
                        "residual.add": "bf16",
                        "gate.multiply": "bf16",
                    }
                    names[o] = [b.local(scope, o, outputs_of_op.get(inst["op"], "fp32"))]
            outputs = [arg for o in inst["outputs"] for arg in names[o]]
            b.emit(inst["op"], inputs, outputs, **inst.get("attrs", {}))
        return out

    for i in range(m["layers"]):
        base = f"model.layers.{i}."
        att = base + "self_attn."
        n = norm(f"L{i}.pre", x, base + "input_layernorm.weight")
        joined = dense(i, "qkv", n, [att + p + "_proj.weight" for p in ("q", "k", "v")])
        a = f"L{i}.attention"
        cache_shape = [batch, kv, context, d]
        keys, values = [b.bind(f"{z}.{i}", cache_shape, "cache", f"{z}.{i}") for z in ("k", "v")]
        new_k, new_v = [
            b.bind(orig + ".next", cache_shape, "temp", alias_of=orig) for orig in (keys, values)
        ]
        query = b.bind(a + ".q", [batch, q, d], "temp")
        scores, scaled, md, partial, merged, final_md = [
            b.local(a, z) for z in ("scores", "scaled", "md", "pv", "sum", "final_md")
        ]
        y = b.bind(a + ".out", [batch, h], "temp")
        b.emit("rope_q", [joined, c, s], [query])
        b.emit("rope_kv", [joined, c, s, keys, values], [new_k, new_v])
        b.emit("attn_qk", [query, new_k], [scores])
        b.emit("attn_online", [scores], [scaled, md])
        b.emit("attn_pv", [scaled, new_v], [partial])
        b.emit("attn_merge", [partial, md], [merged, final_md])
        b.emit("attn_normalize", [merged, final_md], [y])
        x = dense(i, "out", y, [att + "o_proj.weight"], x)
        n = norm(f"L{i}.post", x, base + "post_attention_layernorm.weight")
        mlp = base + "mlp."
        g = dense(i, "gateup", n, [mlp + "gate_proj.weight", mlp + "up_proj.weight"])
        x = dense(i, "down", g, [mlp + "down_proj.weight"], x)
    n = norm("final", x, "model.norm.weight")
    logits = dense(None, "head", n, ["lm_head.weight"])
    scope = "sampling"
    local, warp, pair = [b.local(scope, z, "i64") for z in ("local", "warp", "pair")]
    tokens = b.bind("tokens", [batch], "temp", dtype="i64")
    b.emit("argmax.load_pair", [logits], [local])
    b.emit("argmax.warp_max", [local], [warp])
    b.emit("argmax.cta_max", [warp], [pair])
    b.emit("argmax.merge", [pair], [tokens])
    b.program["outputs"] = dict(logits=logits, tokens=tokens, normalized=n, hidden=x)
    validate(b.program)
    return b.program
