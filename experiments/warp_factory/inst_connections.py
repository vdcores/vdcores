"""Legal early-release connections from the available instruction implementations."""

PUBLISH = {
    "ready_group",
    "norm",
    "norm_apply",
    "retire_norm",
    "pointwise",
    "attn_chunk",
    "attn_merge",
    "attn_row",
    "attn_scores",
    "attn_values",
    "rope",
    "dense",
    "dense_reduce",
    "dense_epilogue",
}


def early_inputs(m, values):
    if m["kind"] == "dense" and any(i["op"] in ("load.weight.packet", "weight.prime.packet", "packet.copy.async", "preload.issue") for i in m["insts"]):
        return [j for j, n in enumerate(m["inputs"]) if values[n]["role"] == "weight"]
    if m["kind"] in ("attn_chunk", "attn_scores", "attn_row") and m["attrs"].get("fused_rope"):
        # The current position stays private until acquire. Prior cache positions are immutable.
        return [3, 4] if all(values[n]["role"] == "cache" for n in m["inputs"][3:5]) else []
    if m["attrs"].get("live_prefix"):
        if m["kind"] == "rope":
            return [1, 2]  # The cursor's rotary coefficients precede QKV.
        if m["kind"] == "attn_chunk" and all(
                values[values[n].get("alias_of", n)]["role"] == "cache" for n in m["inputs"][1:3]):
            return [1, 2]  # Only the prefix preceding the new row.
    if m["kind"] == "norm" and not m["attrs"].get("embed"):
        return [1] if values[m["inputs"][1]]["role"]=="weight" else []
    if m["kind"] == "pointwise":
        return [j for j, n in enumerate(m["inputs"]) if values[n]["role"] in ("weight", "input")]
    return []


def pdl_credit(first):
    # This prior concerns the duration of independent preloads. Shorter
    # prologues can lose to dispatch overhead. Profiles can replace it.
    ops = {i["op"] for i in first["insts"]}
    return 0.65 if {"load.weight.packet", "gate.multiply"} <= ops else -0.15


def bind_endpoints(macros, values, programmatic):
    """Attach each physical trigger/wait to the CUDA launch that implements it."""
    from llama.inst_dense import DenseSpec, instruction_lists

    family = {"dense": "", "dense_reduce": "reduce_", "dense_epilogue": "epilogue_"}
    roots = {}
    groups = {}
    for m in macros:
        kind = m["kind"]
        if kind not in family:
            continue
        root = m["id"] if kind == "dense" else roots[m["inputs"][0]]
        groups.setdefault(root, []).append(m)
        for n in m["outputs"]:
            roots[n] = root
    flags = {}
    for u, v in programmatic:
        for idx, flag in ((u, "trigger"), (v, "acquire")):
            m = macros[idx]
            k = m["kind"]
            if k in family:
                root = roots[m["outputs"][0]]
                flags.setdefault(root, {})[family[k] + flag] = True
            else:
                m["attrs"][flag] = True
                if flag == "acquire":
                    m["attrs"]["prefetch_args"] = early_inputs(m, values)
        target = macros[v]
        edge = next((e for e in target["incoming"] if e["source"] == u), None)
        if edge is None:
            target["incoming"].append(dict(source=u, transport="pdl"))
        else:
            edge["transport"] = "pdl"
    for root, group_flags in flags.items():
        for m in groups[root]:
            m["attrs"].update(group_flags)
            spec = DenseSpec.from_attrs(m["attrs"])
            m["insts"] = instruction_lists(spec)[m["kind"]]
