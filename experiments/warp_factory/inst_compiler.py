"""Partition and lower a serialized tile SSA program (or an HF Llama config).

Candidate macro kernels cover sets of SSA instructions connected by operand identity.
The search tracks covered instructions, materialized operands and physical layout.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from inst_ir import llama_program, validate, value
from inst_graph import Graph, projection

NORM = ("norm_load", "norm_sumsq", "norm_reduce", "norm_apply")
ROPE = ("rope_q", "rope_kv")
DECODE = ("attn_qk", "attn_online", "attn_pv", "attn_merge", "attn_normalize")
ARGMAX = ("argmax.load_pair", "argmax.warp_max", "argmax.cta_max", "argmax.merge")


@dataclass
class Choice:
    end: int
    key: str
    cost: float
    macros: list
    values: dict = field(default_factory=dict)
    reads: dict = field(default_factory=dict)
    writes: dict = field(default_factory=dict)


def macro(kind, insts, inputs, outputs, **attrs):
    return dict(kind=kind, insts=insts, inputs=list(inputs), outputs=list(outputs), attrs=attrs)


def dense_choices(graph, indices):
    from llama.inst_dense import DenseSpec, instruction_lists

    base, weights, inp, res, dst, original = projection(graph, indices)
    batch = graph.program["batch"]
    end = len(indices)
    residual = [res] if res else []
    role = base["role"]
    ideal_warps = 4 if role == "gateup" and batch > 1 else 8
    measured = graph.calibration.get(
        (base["rows"], base["cols"], batch, bool(residual), role == "gateup"), {}
    )
    physical = graph.schedule.get("projection", {}).get(f"{base['rows']}x{base['cols']}", {})
    if set(physical) - {"warps", "stages", "order", "weight_layout", "splits"}:
        raise ValueError("Unsupported projection tile placement")
    if "warps" in physical and physical["warps"] not in (2, 4, 8, 16, 32):
        raise ValueError("Unsupported projection warp count")
    if "splits" in physical and physical["splits"] < 1:
        raise ValueError("Invalid K partition count")
    if measured:
        covered = False
        for cost, spec in measured.values():
            il = "mma-B" if spec["input_fragments"] else "row"
            ol = "mma-B" if spec["output_fragments"] else "row"
            attrs = dict(
                base,
                warps=spec["warps"],
                stages=spec["depth"],
                splits=spec["splits"],
                in_layout=il,
                out_layout=ol,
                weight_layout=spec["weight_layout"],
                order=spec["order"],
                materialize=spec["materialize"],
                acquire=False,
            )
            if "splits" in physical and attrs["splits"] != physical["splits"]:
                continue
            attrs.update(physical)
            if attrs["cols"] < 64 * attrs["warps"] * attrs["splits"]:
                continue
            covered = True
            yield measured_dense_choice(attrs, cost, inp, weights, residual, dst, end)
        if covered:
            return
    warp_choices = [physical["warps"]] if "warps" in physical else (4, 8)
    split_choices = (1, 2) if role in ("qkv", "out", "down") else (1,)
    for warps in warp_choices:
        for splits in ([physical["splits"]] if "splits" in physical else split_choices):
            if base["cols"] % (warps * 64 * splits):
                continue
            for il in ("row", "mma-B") if role in ("qkv", "down", "gateup", "out") else ("row",):
                for ol in ("row", "mma-B") if role == "gateup" else ("row",):
                    depth = (
                        8
                        if role == "gateup"
                        or (
                            role != "head"
                            and graph.program.get("model", {}).get("hidden", base["cols"]) == 2048
                        )
                        else 4
                    )
                    attrs = dict(
                        base,
                        warps=warps,
                        splits=splits,
                        stages=depth,
                        in_layout=il,
                        out_layout=ol,
                        acquire=False,
                    )
                    attrs.update(physical)
                    seq = instruction_lists(DenseSpec.from_attrs(attrs))
                    if not physical and depth == 4 and splits == 1:
                        seq["dense"] = original
                    interim = dst + ".partials"
                    acts = [
                        macro(
                            "dense",
                            seq["dense"],
                            [inp, *weights, *(residual if splits == 1 else [])],
                            [dst if splits == 1 else interim],
                            **attrs,
                        )
                    ]
                    temps = {}
                    if splits > 1:
                        temps[interim] = value([splits, batch, base["rows"]], "fp32")
                        acts.append(
                            macro(
                                "dense_reduce",
                                seq["dense_reduce"],
                                [interim, *residual],
                                [dst],
                                **attrs,
                            )
                        )
                    # Initial Hopper estimate from byte traffic and resident CTA waves.
                    # Calibration can replace each complete candidate cost independently.
                    stream_us = base["rows"] * base["cols"] * 1.50 / 2.65e6
                    ideal_splits = (
                        2
                        if (
                            role in ("out", "down")
                            and batch > 1
                            or role in ("qkv", "out", "down")
                            and graph.program.get("model", {}).get("hidden", base["cols"]) == 2048
                        )
                        else 1
                    )
                    ideal_il = role == "down" and batch > 1 or role == "gateup" and batch >= 6
                    cost = 2.1 + stream_us * (
                        1 + 0.037 * (ideal_warps != warps) + 0.027 * (ideal_splits != splits)
                    )
                    cost += 0.26 * ((il == "mma-B") != ideal_il) + 0.16 * (
                        (ol == "mma-B") != (role == "gateup" and batch > 1)
                    )
                    key = f"dense/{role}/w{warps}s{splits}/{il}/{ol}"
                    yield Choice(end, key, cost, acts, temps, {inp: il}, {dst: ol})


def measured_dense_choice(a, cost, inp, weights, residual, dst, end):
    from llama.inst_dense import DenseSpec, instruction_lists

    seq = instruction_lists(DenseSpec.from_attrs(a))
    split = a["splits"]
    deferred = a["materialize"] == "rounded"
    rounded = dst + ".rounded"
    intermediate = rounded if deferred else dst
    partial = dst + ".partials"
    final_args = [] if deferred else residual
    forms = [
        macro(
            "dense",
            seq["dense"],
            [inp, *weights, *(final_args if split == 1 else [])],
            [intermediate if split == 1 else partial],
            **a,
        )
    ]
    added = {}
    if split > 1:
        added[partial] = value([split, a["batch"], a["rows"]], "fp32")
        forms.append(
            macro("dense_reduce", seq["dense_reduce"], [partial, *final_args], [intermediate], **a)
        )
    if deferred:
        added[rounded] = value([a["batch"], a["rows"]])
        forms.append(
            macro("dense_epilogue", seq["dense_epilogue"], [rounded, *residual], [dst], **a)
        )
    il, ol = a["in_layout"], a["out_layout"]
    key = f"dense/{a['role']}/w{a['warps']}s{split}/{il}/{ol}/d{a['stages']}/{a['weight_layout']}/{a['order']}/{a['materialize']}"
    return Choice(end, key, cost, forms, added, {inp: il}, {dst: ol})


def patterns(graph, match, indices):
    program = graph.program
    insts = block = [graph.ops[i] for i in indices]
    first = insts[0]
    pc, end = 0, len(indices)
    ops = tuple(i["op"] for i in block)
    m, b, s = program.get("model", {}), program["batch"], program["context"]

    def norm_choices(start, head=None):
        row = insts[start : start + 4]
        if tuple(i["op"] for i in row) != NORM:
            return
        x = row[0]["inputs"][0]
        xv = row[0]["outputs"]
        partial = row[1]["outputs"]
        inv = row[2]["outputs"]
        if (
            row[1]["inputs"] != xv
            or row[2]["inputs"] != partial
            or row[3]["inputs"][::2] != xv + inv
        ):
            raise ValueError("Invalid normalization SSA")
        w = row[-1]["inputs"][1]
        y = row[-1]["outputs"][0]
        width = program["values"][x]["shape"][-1]
        if head is not None and x != head["outputs"][0]:
            return
        z = start + 4
        for ol in ("row", "mma-B"):
            attrs = dict(
                width=width,
                out_layout=ol,
                trigger=False,
                embed=head is not None,
                padding_initialized=1 < b < 8 and ol == "mma-B",
            )
            attrs.update(graph.schedule.get("normalization",{}))
            if "stage_norm" in row[-1].get("attrs", {}):
                attrs["stage_norm"] = row[-1]["attrs"]["stage_norm"]
            args = [x, w] if head is None else [*head["inputs"], w]
            outs = [y] if head is None else [x, y]
            mac = macro("norm", ([head] if head else []) + row, args, outs, **attrs)
            label = "embed_norm" if head else "norm"
            yield Choice(
                z,
                label + "/" + ol,
                2.50 + 0.12 * (ol == "mma-B") + 0.26 * bool(head),
                [mac],
                reads={} if head else {x: "row"},
                writes={y: ol},
            )
            if head is None:
                before = macro("norm_reduce", row[:3], [x], inv, **attrs)
                after = macro("norm_apply", row[3:], [x, w, *inv], [y], **attrs)
                yield Choice(
                    z,
                    "norm_split/" + ol,
                    4.7 + 0.15 * (ol == "mma-B"),
                    [before, after],
                    reads={x: "row"},
                    writes={y: ol},
                )

    if match == "embed_norm":
        yield from norm_choices(1, first)
    elif match == "embed":
        width = program["values"][first["inputs"][1]]["shape"][-1]
        yield Choice(
            pc + 1,
            "embed",
            1.4,
            [macro("embed", [first], first["inputs"], first["outputs"], width=width)],
        )
    elif ops == NORM:
        yield from norm_choices(pc)
    elif first["op"] == "accumulator.zero":
        yield from dense_choices(graph, indices)
    elif ops == ROPE:
        joined, cos, sin = block[0]["inputs"]
        k, v = block[1]["inputs"][-2:]
        yield Choice(
            end,
            "rotary/publish",
            2.2,
            [
                macro(
                    "rope",
                    block,
                    [joined, cos, sin, k, v],
                    [*block[0]["outputs"], *block[1]["outputs"]],
                    **({"live_prefix": True} if graph.schedule.get("attention", {}).get("publish_rotary") else {}),
                )
            ],
        )
    elif ops in (ROPE + DECODE, DECODE):
        has_rope = ops[:2] == ROPE
        tail = block[2:] if has_rope else block
        q, ks = tail[0]["inputs"]
        vs = tail[2]["inputs"][1]
        if (
            tail[1]["inputs"] != tail[0]["outputs"]
            or tail[2]["inputs"] != [tail[1]["outputs"][0], vs]
            or tail[3]["inputs"] != [tail[2]["outputs"][0], tail[1]["outputs"][1]]
            or tail[4]["inputs"] != tail[3]["outputs"]
        ):
            raise ValueError("Invalid attention component def/use")
        inputs = [q, ks, vs]
        published = []
        if has_rope:
            joined, cos, sin = block[0]["inputs"]
            if (
                block[1]["inputs"][:3] != [joined, cos, sin]
                or block[0]["outputs"] != [q]
                or block[1]["outputs"] != [ks, vs]
            ):
                raise ValueError("Inconsistent rotary operand ownership")
            inputs = [joined, cos, sin, *block[1]["inputs"][-2:]]
            published = [ks, vs]
        key0 = "fused" if has_rope else "published"
        p, md, prob = tail[2]["outputs"][0], tail[1]["outputs"][1], tail[1]["outputs"][0]
        output = tail[-1]["outputs"][0]
        geometry = graph.schedule.get("attention", {})
        if has_rope and geometry.get("publish_rotary"):
            return  # Materialize the rotary outputs through the ordinary SSA cover.
        x, y, z = (geometry.get(k, v) for k, v in (("x", 16), ("y", 4), ("z", 4)))
        for t in [geometry["t"]] if "t" in geometry else (8, 16):
            if (
                min(x, y, z, t) <= 0
                or x not in (16, 32)
                or (m["heads"] // m["kv_heads"]) % y
                or x * y * z > 1024
                or (x * y * z) % 32
                or max(4 * z * t * m["head_dim"], 4 * z * y * (m["head_dim"] + 2)) > 48 * 1024
            ):
                raise ValueError("Invalid attention CTA/position placement")
            chunks = math.ceil(s / (z * t))
            for ol in ("row", "mma-B"):
                a = dict(
                    x=x,
                    y=y,
                    z=z,
                    t=t,
                    fused_rope=has_rope,
                    **({"live_prefix": True} if geometry.get("publish_rotary") else {}),
                    out_layout=ol,
                    padding_initialized=1 < b < 8 and ol == "mma-B",
                )
                cuts = ["row", "chunk", "scores"]
                if (
                    graph.sm >= 90
                    and 2 <= chunks <= 16
                    and graph.schedule.get("cluster_attention")
                ):
                    cuts.append("cluster")
                for cut in cuts:
                    key = f"attention/{key0}/{cut}/t{t}/{ol}"
                    fresh = {}
                    if cut == "cluster":
                        acts = [
                            macro(
                                "attn_row",
                                block,
                                inputs,
                                [*published, output],
                                cluster_merge=True,
                                cluster_ranks=chunks,
                                **a,
                            )
                        ]
                        cost = graph.schedule.get("cluster_attention_us", 4.5) + 0.003 * s
                    elif cut == "row":
                        acts = [macro("attn_row", block, inputs, [*published, output], **a)]
                        cost = 2.2 + 0.055 * s
                    elif cut == "chunk":
                        fresh = {
                            p: value([b, m["heads"], chunks, m["head_dim"]], "fp32"),
                            md: value([b, m["heads"], chunks, 2], "fp32"),
                        }
                        acts = [
                            macro("attn_chunk", block[:-2], inputs, [*published, p, md], **a),
                            macro("attn_merge", block[-2:], [p, md], [output], **a),
                        ]
                        cost = 4.7 + 0.006 * s + 0.18 * b
                    else:
                        fresh = {
                            prob: value([b, m["heads"], chunks, z, t], "fp32"),
                            md: value([b, m["heads"], chunks, z, 2], "fp32"),
                            p: value([b, m["heads"], chunks, z, m["head_dim"]], "fp32"),
                        }
                        sliced = dict(a, state_slices=True)
                        acts = [
                            macro(
                                "attn_scores",
                                block[:-3],
                                inputs if has_rope else [q, ks],
                                [*published, prob, md],
                                **sliced,
                            ),
                            macro("attn_values", tail[2:3], [prob, vs], [p], **sliced),
                            macro("attn_merge", tail[-2:], [p, md], [output], **sliced),
                        ]
                        cost = 9 + 0.02 * s + 0.25 * b
                    cost += 0.35 * (t != (8 if b <= 4 else 16)) + 0.12 * (ol == "mma-B")
                    # Standalone attention consumes a previously materialized Q.
                    if not has_rope:
                        cost -= 0.65
                    yield Choice(end, key, cost, acts, fresh, {inputs[0]: "row"}, {output: ol})
                    queue = graph.schedule.get("ready_queue", {})
                    if has_rope and queue.get("cut") == cut and cut in ("scores", "chunk"):
                        attrs = dict(
                            a,
                            banks=queue["banks"],
                            workers=queue["workers"],
                            trace=queue.get("trace", False),
                            home_bank=queue.get("home_bank","cta"),
                            producer_sm_residues=queue.get("producer_sm_residues",0),
                        )
                        group = macro("ready_group", block, inputs, [*published, output], **attrs)
                        group["stages"] = acts
                        group["workspace_values"] = fresh
                        group["connections"] = [
                            dict(
                                source=j,
                                destination=j + 1,
                                transport="ready_queue",
                                mapping="same_tile"
                                if act["kind"] == "attn_scores"
                                else "reduction",
                                banks=attrs["banks"],
                            )
                            for j, act in enumerate(acts[:-1])
                        ]
                        yield Choice(
                            end,
                            key + f"/ready/{attrs['banks']}/{attrs['workers']}",
                            queue["cost_us"] + 0.12 * (ol == "mma-B"),
                            [group],
                            reads={inputs[0]: "row"},
                            writes={output: ol},
                        )
    elif ops == ARGMAX:
        previous = first
        for op in block[1:]:
            if op["inputs"] != previous["outputs"]:
                raise ValueError("Invalid argmax component def/use")
            previous = op
        x, y = first["inputs"][0], block[-1]["outputs"][0]
        width = program["values"][x]["shape"][-1]
        chunk = 1024
        shards = math.ceil(width / chunk)
        pairs = block[2]["outputs"][0]
        attrs = dict(width=width, chunk=chunk, batch=b)
        first_three = macro("argmax_tiles", block[:3], [x], [pairs], **attrs)
        merge = macro("argmax_merge", block[3:], [pairs], [y], **attrs)
        yield Choice(
            end,
            "sample/cuda",
            4.2 + 0.12 * b,
            [first_three, merge],
            {pairs: value([b, shards], "i64")},
        )
        aten_tile = dict(first_three, attrs=dict(attrs, pair_body="aten"))
        yield Choice(
            end,
            "sample/cuda/aten",
            4.6 + 0.12 * b,
            [aten_tile, merge],
            {pairs: value([b, shards], "i64")},
        )
        for transport in ("atomic", "live_queue"):
            mac = macro("argmax", block, [x], [y], internal_transport=transport, **attrs)
            estimate = 3.0 + 0.19 * b if transport == "atomic" else 3.1 + 0.32 * b
            yield Choice(end, "sample/" + transport, estimate, [mac])
    else:
        raise ValueError(f"No component lowering for {first['op']!r} at {pc}")


def add_compound_choices(graph, candidates):
    from inst_lane import regions

    for ids, args, outs, width in regions(graph):
        insts = [graph.ops[i] for i in ids]
        if graph.schedule.get("lane_queue"):
            from inst_ready_lane import candidate

            queued = candidate(graph, ids, args, outs, width, graph.schedule["lane_queue"])
            if queued:
                candidates.append((ids, queued))
        traffic = (len(args) + len(outs)) * width * graph.program["batch"] * 2
        cost = 1.35 + traffic / 2.5e6 + 0.025 * len(insts)
        for transport in ("cuda", "live_queue", "vdcores"):
            if transport == "vdcores" and len(ids) < 2:
                continue
            cuts = range(1, len(insts)) if transport == "vdcores" else [0]
            for cut in cuts:
                label = "pointwise" if transport == "cuda" else "lane"
                m = macro(label, insts, args, outs, width=width, transport=transport, cut=cut)
                penalty = {"cuda": 0, "live_queue": 1.4, "vdcores": 1.0}[transport]
                key = f"lane/{transport}/" + ",".join(i["op"] for i in insts) + f"/cut{cut}"
                candidates.append((ids, Choice(len(ids), key, cost + penalty, [m])))
    # A consumer reducing the very BF16 rows just retired by another warp
    # can consume its live registers and keep full logits independently live.
    from llama.inst_dense import DenseSpec, instruction_lists

    sample_by_input = {
        c.macros[0]["inputs"][0]: (ids, c) for ids, c in candidates if c.key == "sample/cuda"
    }
    folded = []
    for ids, c in candidates:
        if len(c.macros) != 1:
            continue
        dense = c.macros[0]
        if dense["kind"] != "dense" or len(dense["outputs"]) != 1:
            continue
        out = dense["outputs"][0]
        if (
            out not in sample_by_input
            or dense["attrs"]["splits"] != 1
            or dense["attrs"]["residual"]
        ):
            continue
        sid, sample = sample_by_input[out]
        pairs = sample.macros[0]["outputs"][0]
        merged = sample.macros[-1]
        a = dict(dense["attrs"], argmax_pairs=True)
        rows = a["rows"]
        first = macro(
            "dense",
            instruction_lists(DenseSpec.from_attrs(a))["dense"],
            dense["inputs"],
            [out, pairs],
            **a,
        )
        second = macro(
            "argmax_merge",
            merged["insts"],
            [pairs],
            merged["outputs"],
            width=rows,
            chunk=16,
            batch=a["batch"],
        )
        folded.append(
            (
                ids + sid,
                Choice(
                    len(ids + sid),
                    c.key + "/local-pairs",
                    c.cost + 12,
                    [first, second],
                    {pairs: value([a["batch"], rows // 16], "i64")},
                    c.reads,
                    c.writes,
                ),
            )
        )
    candidates.extend(folded)
    clustered = []
    for ids, c in candidates:
        if graph.sm < 90 or len(c.macros) != 2 or c.macros[1]["kind"] != "dense_reduce":
            continue
        dense, collector = c.macros
        attrs = dict(dense["attrs"], cluster_reduce=True)
        price = graph.schedule.get("cluster_dense", {}).get(f"{attrs['rows']}x{attrs['cols']}")
        if price is None or not 2 <= attrs["splits"] <= 8:
            continue
        insts = instruction_lists(DenseSpec.from_attrs(attrs))["dense"]
        fused = macro(
            "dense", insts, dense["inputs"] + collector["inputs"][1:], collector["outputs"], **attrs
        )
        clustered.append(
            (
                ids,
                Choice(
                    c.end,
                    c.key + "/cluster",
                    max(0.01, c.cost - price),
                    [fused],
                    reads=c.reads,
                    writes=c.writes,
                ),
            )
        )
    candidates.extend(clustered)
    n_by_input = defaultdict(list)
    for ids, c in candidates:
        if (
            len(c.macros) == 1
            and c.macros[0]["kind"] == "norm"
            and not c.macros[0]["attrs"].get("embed")
        ):
            n_by_input[c.macros[0]["inputs"][0]].append((ids, c))
    # Compose normalization directly into the consumer of its rounded row.
    # All uses of that row must be inside the proposed instruction region.
    if graph.program["batch"] == 1 and graph.schedule.get("fuse_norm"):
        norms = {
            nc.macros[0]["outputs"][0]: (nids, nc)
            for choices in n_by_input.values()
            for nids, nc in choices
            if nc.macros[0]["attrs"]["out_layout"] == "row"
        }
        fused_choices = []
        for ids, c in candidates:
            m = c.macros[0]
            if (
                len(c.macros) != 1
                or m["kind"] != "dense"
                or m["inputs"][0] not in norms
            ):
                continue
            a = m["attrs"]
            rules = graph.schedule["fuse_norm"]
            rule = rules.get(f"{a['rows']}x{a['cols']}", rules.get("*"))
            row = m["inputs"][0]
            if (
                not rule
                or (a["splits"] != 1 and not (a.get("cluster_reduce") and rule["ranks"] == 1))
                or a["residual"]
                or a["in_layout"] != "row"
                or row in graph.exports
                or set(graph.users[row]) - set(ids)
            ):
                continue
            nids, nc = norms[row]
            norm = nc.macros[0]
            attrs = dict(
                a,
                norm_ranks=rule["ranks"],
                norm_delivery=rule.get("delivery", "shared"),
                norm_eps=graph.program["model"].get("eps", 1e-5),
                norm_reduction=rule.get("reduction", "leader"),
                norm_round=norm["attrs"].get("stage_norm", False),
            )
            if (
                attrs["rows"] // 16 % attrs["norm_ranks"]
                or attrs["cols"] > 8192
                or (attrs["norm_ranks"] > 1 and graph.sm < 90)
            ):
                continue
            spec = DenseSpec.from_attrs(attrs)
            insts = instruction_lists(spec)["dense"]
            joint = macro(
                "dense",
                insts,
                [norm["inputs"][0], *m["inputs"][1:], norm["inputs"][1]],
                m["outputs"],
                **attrs,
            )
            fused_choices.append(
                (
                    nids + ids,
                    Choice(
                        len(nids + ids),
                        c.key + f"/norm-ranks{spec.norm_ranks}",
                        max(0.01, c.cost + nc.cost - rule["credit_us"]),
                        [joint],
                        reads=nc.reads,
                        writes=c.writes,
                    ),
                )
            )
        candidates.extend(fused_choices)
    expanded = []
    for ids, c in candidates:
        if len(c.macros) != 2 or c.macros[1]["kind"] != "dense_reduce":
            continue
        prod, collect = c.macros
        if not collect["attrs"]["residual"]:
            continue
        hidden = collect["outputs"][0]
        for nids, nc in n_by_input[hidden]:
            n = nc.macros[0]
            a = dict(
                collect["attrs"],
                out_layout=n["attrs"]["out_layout"],
                trigger=False,
                dense_reduce_insts=collect["insts"],
                stage_norm=n["attrs"].get("stage_norm", False),
                padding_initialized=n["attrs"].get("padding_initialized", False),
            )
            joint = macro(
                "retire_norm",
                collect["insts"] + n["insts"],
                collect["inputs"] + [n["inputs"][1]],
                [hidden, n["outputs"][0]],
                **a,
            )
            key = c.key + "/retire_norm/" + a["out_layout"]
            # Row CTAs trade the parallel split collector's memory bandwidth
            # for one less full-grid launch. Measured costs may override either.
            expanded.append(
                (
                    ids + nids,
                    Choice(
                        len(ids + nids),
                        key,
                        c.cost + nc.cost + 1.2,
                        [prod, joint],
                        c.values,
                        c.reads,
                        {**c.writes, **nc.writes},
                    ),
                )
            )
    candidates.extend(expanded)


def compile_program(
    program, *, mapping=None, costs=None, strategy="auto", sm=90, allow_pdl=True, profiles=None, explain=False, schedule_profile=None
):
    validate(program)
    if strategy == "joint":
        from inst_joint import vector_schedule
        if mapping is not None or sm < 90:
            raise ValueError("Joint search needs an unplaced SM90+ lane program")
        mapping = vector_schedule(program, allow_pdl=allow_pdl)
        strategy = "auto"
    if mapping is not None:
        from inst_fragments import vector_plan
        if sm < 90 and any(mapping.get("ctas", ())):
            raise ValueError("Distributed placement requires SM90+")
        if strategy != "auto" and (strategy not in ("cuda", "pdl") or any(k != strategy for k in mapping["links"])):
            raise ValueError("Connection strategy conflicts with explicit mapping")
        if "pdl" in mapping["links"] and (not allow_pdl or sm < 90):
            raise ValueError("PDL unavailable for the requested target")
        return vector_plan(program, mapping)
    if strategy not in ("auto", "cuda", "atomic", "live_queue", "vdcores", "pdl"):
        raise ValueError(f"Unknown connection strategy {strategy}")
    costs = {} if costs is None else costs
    if any(not math.isfinite(v) or v < 0 for v in costs.values()):
        raise ValueError("Candidate costs must be finite nonnegative microseconds")
    from inst_costs import profiles as read_profiles

    from inst_feedback import select, place_dense, place_loads
    graph = Graph(program)
    graph.sm = sm
    graph.schedule = (
        select(program, schedule_profile, sm)
        if profiles is None or schedule_profile is not None
        else {}
    )
    costs = {**graph.schedule.get("costs",{}), **costs}
    if profiles is None and sm == 90:
        result = Path(__file__).resolve().parent / "results"
        profiles = sorted(result.glob("inst-dense-costs-*-h100.json.gz")) + sorted(
            result.glob("inst-dense-wide-*-h100.json.gz")
        )
    graph.calibration, profile_digests = read_profiles(profiles or [])
    insts = graph.ops
    from inst_partition import cover

    candidates = []
    for match, indices in graph.units():
        for c in patterns(graph, match, indices):
            candidates.append((tuple(indices[: c.end]), c))
    add_compound_choices(graph, candidates)
    chosen, total, search = cover(graph, candidates, costs, strategy, sm, allow_pdl, explain)
    values = copy.deepcopy(program["values"])
    macros = []
    writers = {}
    decisions = []
    programmatic = []
    for indices, c, pdl, charge, num_alternatives in chosen:
        values.update(c.values)
        body = copy.deepcopy(c.macros)
        if pdl:
            programmatic.append((len(macros) - 1, len(macros)))
        for n, layout in c.writes.items():
            values[n]["layout"] = layout
            if layout == "mma-B" and program["batch"] > 1:
                values[n]["physical_shape"] = [8, *values[n]["shape"][1:]]
        for mi, entry in enumerate(body):
            idx = len(macros)
            deps = sorted({writers[n] for n in entry["inputs"] if n in writers})
            # A chunk/merge cut can be internal to a single cover candidate.
            # A positive measured dispatch credit opts into a wait-only PDL
            # prologue here. No partial state may be read before acquire.
            if (allow_pdl and sm >= 90 and strategy in ("auto", "pdl")
                    and entry["kind"] == "attn_merge" and deps == [idx-1]
                    and macros[-1]["kind"] == "attn_chunk"
                    and graph.schedule.get("pdl_credit_us", {}).get("attn_merge", 0.) > 0
                    and not any(e["consumer"] in indices and e["mapping"] == "whole_grid"
                                for e in graph.explicit)):
                programmatic.append((idx-1, idx))
            entry.update(
                id=idx,
                incoming=[
                    dict(source=i, transport="pdl" if pdl and mi == 0 and i == idx - 1 else "cuda")
                    for i in deps
                ],
            )
            for n in entry["outputs"]:
                writers[n] = idx
            macros.append(entry)
        decisions.append(
            dict(
                instructions=sorted(indices),
                choice=c.key + ("/pdl" if pdl else ""),
                cost_us=charge,
                alternatives=num_alternatives,
            )
        )
    from inst_connections import bind_endpoints

    place_dense(macros,graph.schedule)
    bind_endpoints(macros, values, programmatic)
    place_loads(macros,graph.schedule)
    if graph.schedule.get("attention_order") is not None:
        from llama.inst_warp_order import WarpOrder, attention_site, mark
        order = WarpOrder.parse(graph.schedule["attention_order"])
        placed = False
        for m in macros:
            if m["kind"] not in ("attn_chunk", "attn_row", "attn_scores", "attn_values"):
                continue
            site = attention_site(m, order)
            if site:
                pos, desc = site
                m["insts"] = [dict(i) for i in m["insts"]]
                mark(m["insts"], pos, pos, desc)
                m["attrs"]["warp_order"] = graph.schedule["attention_order"]
                placed = True
        if not placed:
            raise ValueError("The chosen partition has no direct attention phase for this warp order")
    from inst_dependencies import realization

    transfers = realization(graph, chosen, macros)
    from inst_donors.tiles import bind_pointwise

    placement = graph.schedule.get("composition", {})
    for m in macros:
        if m["kind"] == "pointwise":
            bind_pointwise(m, program["batch"], placement)
    if set(placement) - {m["tile_site"]["key"] for m in macros if "tile_site" in m}:
        raise ValueError("A requested warp placement has no compatible tile loop in this cover")
    completion_values = {
        e["operand"]: value((), dtype="token", role="completion", producer=e["producer"])
        for e in graph.edges
        if e["payload"] == "completion"
    }
    from inst_component_sources import attach

    return dict(
        component_sources=attach(macros),
        **({"schedule":graph.schedule} if graph.schedule else {}),
        search=search,
        calibration=profile_digests,
        transfers=transfers,
        completion_values=completion_values,
        version=1,
        model=program.get("model", {}),
        batch=program["batch"],
        context=program["context"],
        values=values,
        outputs=program["outputs"],
        macros=macros,
        decisions=decisions,
        estimated_us=total,
        instruction_count=len(insts),
        candidate_count=len(candidates),
        program_sha256=hashlib.sha256(json.dumps(program, sort_keys=True).encode()).hexdigest(),
    )


def compile_llama(
    config, batch, context=256, *, tile_batches=None, placement_profile=None, **options
):
    from inst_batch import H100_PLACEMENTS, choose, measured_placement

    if placement_profile is not None and tile_batches is not None:
        raise ValueError("Supply either a placement profile or explicit physical tile sizes")
    if tile_batches is not None:
        return choose(config, batch, context, tile_batches, compile_program, options)
    standard = (
        options.get("sm", 90) == 90
        and options.get("strategy", "auto") == "auto"
        and options.get("allow_pdl", True)
        and not options.get("costs")
        and options.get("profiles") is None
    )
    if placement_profile is None and standard and H100_PLACEMENTS.is_file():
        placement_profile = H100_PLACEMENTS
    if placement_profile is not None:
        match = measured_placement(config, batch, context, placement_profile)
        if match is not None:
            tile, evidence = match
            plan = choose(config, batch, context, [tile], compile_program, options)
            plan["batch_placement"].update(evidence)
            return plan
    return compile_program(llama_program(config, batch, context), **options)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--config", type=Path)
    src.add_argument("--program", type=Path)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Record all candidate instruction sets, boundary costs and rejected cuts",
    )
    schedule = parser.add_mutually_exclusive_group()
    schedule.add_argument("--schedule-profile", type=Path)
    schedule.add_argument("--no-schedule-profile", dest="schedule_profile", action="store_const", const=False)
    parser.add_argument("--emit-ir", type=Path)
    parser.add_argument("--profiles", nargs="*", type=Path)
    parser.add_argument("--costs", type=Path)
    parser.add_argument(
        "--strategy",
        choices=("auto", "cuda", "atomic", "live_queue", "vdcores", "pdl", "joint"),
        default="auto",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ir = (
        json.loads(args.program.read_text())
        if args.program
        else llama_program(json.loads(args.config.read_text()), args.batch, args.context)
    )
    if args.emit_ir:
        args.emit_ir.write_text(json.dumps(ir, indent=2) + "\n")
    plan = compile_program(
        ir,
        costs=json.loads(args.costs.read_text()) if args.costs else None,
        strategy=args.strategy,
        profiles=args.profiles,
        schedule_profile=args.schedule_profile,
        explain=args.explain,
    )
    args.output.write_text(json.dumps(plan, indent=2) + "\n")
    print(f"{len(ir['instructions'])} warp instructions, {len(plan['macros'])} macro kernels")
