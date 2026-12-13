"""Qwen4 text graph. Ports identify values, never launch or layer indices."""

from dataclasses import dataclass

from inst_dependencies import dependencies

# The SSA stages are the composable actions within each tile. The lowering
# supplies a different warp count and reduction scope for each placement.
STAGES = {
    "mv": "load.bf16 dot.f32 reduce.k store.bf16",
    "norm": "load.group rms.sum rms.apply",
    "inject": "inject.residual",
    "activate": "silu.lowrank sigmoid.inject",
    "mix": "sigmoid.gate mix.four",
    "embed": "embedding.load ngram.hash ngram.load",
    "ple_gate": "dot.query.key gate.sqrt.sigmoid gate.value",
    "ple_add": "conv.dilated ple.add",
    "conv": "conv.causal silu.qkv normalize.qk decay.beta",
    "delta": "state.load state.decay state.dot.k delta.rank1 state.store state.dot.q",
    "gated_norm": "head.rms gate.sigmoid",
    "rope": "head.rms rotate.partial kv.append",
    "pool": "index.key.mean head.rms rotate.partial index.append",
    "group_scores": "index.dot relu.sum",
    "select": "select.top512",
    "scan": "kv.load dot.qk softmax.online dot.pv",
    "route": "top8.select top8.normalize shared.sigmoid",
    "shared_act": "silu.mul",
    "quant": "absmax.128 scale.128 cast.e4m3",
    "requant": "silu.mul absmax.128 scale.128 cast.e4m3",
    "fp8": "expert.select packet.load mma.m16n8k32 rescale.block reduce.k store.bf16",
    "combine": "weighted.reduce shared.add",
    "sample": "argmax.local argmax.merge",
    "advance": "token.publish cursor.advance",
}


@dataclass
class Region:
    kind: str
    reads: list
    writes: list
    first: int
    end: int


def program(indexed=False):
    """Expand a single autoregressive step before choosing any launch cuts."""
    regions = []
    insts = []
    versions = {}
    values = {}
    carried = {}

    def emit(kind, reads, writes):
        start = len(insts)
        operands = [versions.get(n, n) for n in reads]
        for n in reads:
            if n not in versions:
                carried.setdefault(n, []).append(start)
        stages = STAGES[kind].split()
        for j, op in enumerate(stages):
            new = (
                [f"{name}@{len(insts)}" for name in writes] if j == len(stages) - 1 else [f"frag{len(insts)}"]
            )
            for name in new:
                values[name] = dict(dtype="operand")
            insts.append(dict(op=op, inputs=operands, outputs=new))
            operands = new
        versions.update(zip(writes, new, strict=True))
        regions.append(Region(kind, reads, writes, start, len(insts)))

    def mv(w, x, y):
        emit("mv", [w, x], [y])

    def hyper(name):
        emit("norm", ["h", name + ".gamma"], ["normed"])
        mv(name + ".down", "normed", "low")
        emit("activate", ["low"], ["coeff"])
        mv(name + ".up", "coeff", "high")
        emit("mix", ["normed", "high"], ["x"])

    emit("embed", ["history", "position", "embedding", "meta", "table", "table_scale"], ["h", "ngram"])
    for i in range(40):
        k = f"{i}."
        if i == 1:
            mv("ple.kv", "ngram", "ple_kv")
            emit("norm", ["ple_kv", "ple.norm_key"], ["ple_k"])
            emit("norm", ["h", "ple.norm_query"], ["ple_q"])
            emit("ple_gate", ["ple_k", "ple_q", "ple_kv"], ["ple_g"])
            emit("norm", ["ple_g", "ple.norm_conv"], ["ple_n"])
            emit("ple_add", ["ple_g", "ple_n", "ple_ring", "ple.conv1d", "h", "position"], ["h", "ple_ring"])
        hyper(k + "attn")
        mv(k + "in", "x", "raw")
        if i % 4 != 3:
            emit(
                "conv",
                ["raw", k + "conv1d", k + "ring", "position", k + "A_log", k + "dt_bias"],
                ["qkv", "ab", k + "ring"],
            )
            emit("delta", [k + "state", "qkv", "ab"], ["core", k + "state"])
            emit("gated_norm", ["core", k + "norm", "raw"], ["context"])
        else:
            emit(
                "rope", ["raw", k + "q_norm", k + "k_norm", k + "kv", "position", "trig"], ["query", k + "kv"]
            )
            if indexed:
                mv(k + "indexer.index_qk_proj", "x", "raw_index")
                emit(
                    "pool",
                    [
                        "raw_index",
                        k + "indexer.q_layernorm",
                        k + "indexer.k_layernorm",
                        k + "index_cache",
                        "position",
                        "trig",
                    ],
                    ["index_q", k + "index_cache"],
                )
                emit("group_scores", ["index_q", k + "index_cache", "position"], ["group_scores"])
                emit("select", ["group_scores"], ["selected"])
            emit(
                "scan",
                ["query", k + "kv", "raw", "position"] + (["selected"] if indexed else []),
                ["context"],
            )
        mv(k + "out", "context", "update")
        emit("inject", ["h", "update", "coeff"], ["h"])
        hyper(k + "mlp")
        mv(k + "router", "x", "scores")
        emit("route", ["scores"], ["ids", "prob"])
        emit("quant", ["x"], ["input8", "input_scale"])
        emit("fp8", [k + "gu", k + "gu.sc", "input8", "input_scale", "ids"], ["gu"])
        emit("requant", ["gu"], ["mid8", "mid_scale"])
        emit("fp8", [k + "dn", k + "dn.sc", "mid8", "mid_scale", "ids"], ["down"])
        emit("shared_act", ["scores"], ["shared_x"])
        mv(k + "shared", "shared_x", "shared_y")
        emit("combine", ["down", "prob", "shared_y"], ["update"])
        emit("inject", ["h", "update", "coeff"], ["h"])
    hyper("last")
    mv("head", "x", "logits")
    emit("sample", ["logits"], ["token"])
    emit("advance", ["position", "history", "token"], ["position", "history"])
    ir = dict(instructions=insts, values=values)
    ir["edges"] = dependencies(ir)
    producer = {v: i for i, inst in enumerate(insts) for v in inst["outputs"]}
    ir["feedback"] = [
        dict(operand=n, producer=producer[versions[n]], consumer=start, iteration=1)
        for n, starts in carried.items()
        if n in versions
        for start in starts
    ]
    return ir, regions


def tile_dataflow(ir, regions):
    """Resolve operand readiness within tiles before deciding the launch cuts.

    Weight packets, recurrent rows and the two independent routing branches
    can issue before the corresponding activation is ready. The SSA outputs
    remain stable across different tile placements.
    """
    ops = [dict(op) for op in ir["instructions"]]
    for r in regions:
        actions = ops[r.first : r.end]
        src, dst = actions[0]["inputs"], actions[-1]["outputs"]
        frag = [stage["outputs"][0] for stage in actions[:-1]]
        if r.kind == "mv":
            actions[0]["inputs"] = src[:1]
            actions[1]["inputs"] = [frag[0], src[1]]
        elif r.kind == "mix":
            actions[0]["inputs"] = src[1:]
            actions[1]["inputs"] = [frag[0], src[0]]
        elif r.kind == "embed":
            actions[0].update(inputs=src[:3], outputs=dst[:1])
            actions[1]["inputs"] = src[:2] + src[3:4]
            actions[2].update(inputs=[frag[1], *src[4:]], outputs=dst[1:])
        elif r.kind == "conv":
            actions[0].update(inputs=src[:4], outputs=[frag[0], dst[2]])
            actions[2]["outputs"] = dst[:1]
            actions[3].update(inputs=[src[0], *src[4:]], outputs=dst[1:2])
        elif r.kind == "delta":
            actions[0]["inputs"] = src[:1]
            actions[1]["inputs"] = [frag[0], src[2]]
            actions[2]["inputs"] = [frag[1], src[1]]
            actions[3]["inputs"] = [frag[1], frag[2], src[1], src[2]]
            actions[4]["outputs"] = dst[1:]
            actions[5].update(inputs=[frag[3], src[1]], outputs=dst[:1])
        elif r.kind == "route":
            actions[0]["outputs"] = [dst[0], frag[0]]
            actions[2].update(inputs=[src[0], frag[1]], outputs=dst[1:])
        elif r.kind == "fp8":
            w, sc, x, xs, expert = src
            actions[0]["inputs"] = [expert]
            actions[1]["inputs"] = [frag[0], w]
            actions[2]["inputs"] = [frag[1], x]
            actions[3]["inputs"] = [frag[2], frag[0], sc, xs]
        elif r.kind == "scan":
            actions[0]["inputs"] = [src[1], *src[3:]]
            actions[1]["inputs"] = [frag[0], src[0]]
            actions[3]["inputs"] = [frag[2], frag[0], src[2]]
    graph = dict(instructions=ops, values={name: ir["values"][name] for op in ops for name in op["outputs"]})
    graph["edges"] = dependencies(graph)
    carried = {edge["operand"] for edge in ir["feedback"]}
    produced = {v.split("@")[0]: pc for pc, op in enumerate(ops) for v in op["outputs"]}
    graph["feedback"] = [
        dict(operand=v, producer=produced[v], consumer=pc, iteration=1)
        for pc, op in enumerate(ops)
        for v in op["inputs"]
        if v in carried
    ]
    return graph
