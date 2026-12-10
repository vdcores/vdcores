"""Tile availability and execution order in a finite warp-instruction DAG."""

from collections import defaultdict

MAPPINGS = {"same_tile", "broadcast", "gather", "reduction", "whole_grid"}


def dependencies(program):
    """Canonical edges: producers and consumers are zero-based instruction indices.

    Explicit execution edges can order side effects even with no SSA operand.
    A tile mapping without a compatible common owner can always use a full grid
    completion. An execute-after edge with whole_grid scope requires this ordering.
    """
    ops = program["instructions"]
    producers = {}
    edges = []

    def add(producer, consumer, mapping, operand, payload, explicit=False):
        if (
            producer == consumer
            or min(producer, consumer) < 0
            or max(producer, consumer) >= len(ops)
        ):
            raise ValueError("Invalid dependency endpoints")
        if mapping not in MAPPINGS or payload not in ("tensor", "completion"):
            raise ValueError("Unknown value type or tile mapping")
        edges.append(
            dict(
                producer=producer,
                consumer=consumer,
                kind="data",
                mapping=mapping,
                operand=operand,
                payload=payload,
                explicit=explicit,
            )
        )

    for i, op in enumerate(ops):
        for name in op["inputs"]:
            if name in producers:
                # Distinguish reduction and scattered readers from a lane's
                # own data. Backend-specific tile ownership refines these edges.
                mapping = "same_tile"
                if op["op"] in (
                    "norm_reduce",
                    "attn_merge",
                    "argmax.merge",
                    "partial.reduce.warps",
                ):
                    mapping = "reduction"
                elif op["op"] in ("load.activation.fragment", "attn_qk", "attn_pv"):
                    mapping = "gather"
                elif op["op"] == "norm_apply" and name == op["inputs"][-1]:
                    mapping = "broadcast"
                add(
                    producers[name],
                    i,
                    mapping,
                    name,
                    "completion" if program["values"][name]["dtype"] == "token" else "tensor",
                )
        for name in op["outputs"]:
            producers[name] = i
    tokens = {
        name: i for name, i in producers.items() if program["values"][name]["dtype"] == "token"
    }
    for edge in program.get("dependencies", ()):
        # A pure execution ordering is a zero-byte SSA result. The caller may
        # give it a stable name; otherwise one token is synthesized per producer.
        u, v = edge["producer"], edge["consumer"]
        if not all(isinstance(i, int) and 0 <= i < len(ops) for i in (u, v)):
            raise ValueError("Invalid explicit dependency endpoints")
        spelling = edge.get("kind", "data")
        if spelling not in ("data", "tile", "execute_after"):
            raise ValueError(f"Unknown dependency {spelling}")
        name = edge.get("value", edge.get("operand"))
        tensor = name in program["values"] and program["values"][name]["dtype"] != "token"
        if tensor and name not in ops[u]["outputs"]:
            raise ValueError(f"{name} is not produced by instruction {u}")
        if name is None:
            name = f"$completed.{u}"
        if not tensor and tokens.setdefault(name, u) != u:
            raise ValueError(f"Completion token {name} has multiple producers")
        add(
            u,
            v,
            edge.get("mapping", "whole_grid" if spelling == "execute_after" else "same_tile"),
            name,
            "tensor" if tensor else "completion",
            True,
        )
    children = defaultdict(set)
    parents = [set() for _ in ops]
    for e in edges:
        u, v = e["producer"], e["consumer"]
        children[u].add(v)
        parents[v].add(u)
    ready = [i for i, ps in enumerate(parents) if not ps]
    processed = 0
    while ready:
        u = ready.pop()
        processed += 1
        for v in children[u]:
            parents[v].remove(u)
            if not parents[v]:
                ready.append(v)
    if processed != len(ops):
        raise ValueError("Cyclic tile or execute-after dependency")
    return edges


def owners_for(ids, choice, graph, offset=0):
    ranks = {}
    for i in ids:
        op = graph.ops[i]
        matches = [k for k, m in enumerate(choice.macros) if op in m["insts"]]
        if not matches:
            matches = [
                k
                for k, m in enumerate(choice.macros)
                if any(a["op"] == op["op"] for a in m["insts"])
            ]
        if not matches:
            matches = [
                k
                for k, m in enumerate(choice.macros)
                if set(op["outputs"]).intersection(m["outputs"])
            ]
        ranks[i] = offset + (matches[-1] if matches else len(choice.macros) - 1)
    return ranks


def internal_ok(edge, ids, choice, graph):
    # A pointwise lowering traverses each tile in instruction order. An
    # independent grid-wide phase cannot be implemented by such a thread fence.
    m = choice.macros
    if len(m) > 1:
        owners = owners_for(ids, choice, graph)
        u, v = owners[edge["producer"]], owners[edge["consumer"]]
        if u != v:
            return u < v
    if edge["mapping"] == "whole_grid":
        return False
    if len(m) == 1 and m[0]["kind"] == "ready_group" and m[0]["stages"][0]["kind"] == "pointwise":
        sequence = [op for stage in m[0]["stages"] for op in stage["insts"]]
        return edge["mapping"] == "same_tile" and sequence.index(graph.ops[edge["producer"]]) < sequence.index(graph.ops[edge["consumer"]])
    if len(m) == 1 and m[0]["kind"] in ("pointwise", "lane"):
        return edge["mapping"] == "same_tile" and ids.index(edge["producer"]) < ids.index(
            edge["consumer"]
        )
    # For other compound lowerings demand an actual path in the value graph.
    return not edge["explicit"] or any(
        e["producer"] == edge["producer"]
        and e["consumer"] == edge["consumer"]
        and not e["explicit"]
        and e["mapping"] == edge["mapping"]
        for e in graph.edges
    )


def local_transport(macro, source_op, target_op):
    a = macro["attrs"]
    if (
        a.get("norm_ranks")
        and source_op == "norm_apply"
        and target_op == "load.activation.fragment"
    ):
        if a.get("norm_delivery") == "warp_registers":
            return "warp_shuffle"
        return "cluster_barrier" if a["norm_ranks"] > 1 else "cta_shared_barrier"
    if (
        macro["kind"] == "norm"
        and a.get("norm_cluster", 1) > 1
        and (
            (source_op, target_op)
            in (("norm_sumsq", "norm_reduce"), ("norm_reduce", "norm_apply"))
        )
    ):
        return "cluster_barrier"
    if (a.get("cluster_merge") and target_op == "attn_merge") or (
        a.get("cluster_reduce")
        and source_op == "partial.reduce.warps"
        and target_op == "bf16.round"
    ):
        return "cluster_barrier"
    if macro["kind"] == "argmax" and target_op == "argmax.merge":
        return a["internal_transport"]
    if macro["kind"] == "lane":
        return a["transport"]
    if target_op in (
        "norm_reduce",
        "cta.sync",
        "partial.reduce.warps",
        "argmax.cta_max",
        "attn_merge",
    ):
        return "cta_shared_barrier"
    return "register"


def realization(graph, chosen, macros):
    """Attach non-SSA dependencies to the emitted schedule and expose transfers."""
    owners = {}
    offset = 0
    for ids, c, pdl, cost, _ in chosen:
        owners.update(owners_for(ids, c, graph, offset))
        offset += len(c.macros)
    transfers = []
    for e in graph.edges:
        i, j = owners[e["producer"]], owners[e["consumer"]]
        if i == j:
            transport = local_transport(
                macros[i], graph.ops[e["producer"]]["op"], graph.ops[e["consumer"]]["op"]
            )
        else:
            if i > j:
                raise ValueError("Emitted macro order violates an instruction dependency")
            m = macros[j]
            existing = next((a for a in m["incoming"] if a["source"] == i), None)
            if existing is None:
                existing = dict(source=i, transport="cuda")
                m["incoming"].append(existing)
            transport = existing["transport"]
            if e["mapping"] == "whole_grid" and transport == "pdl":
                raise ValueError("Early launch cannot satisfy whole-grid execute-after")
        if e["payload"] == "completion" and e["explicit"]:
            src, dst = macros[i], macros[j]
            publisher = src
            if src["kind"] == "ready_group" and src["stages"][0]["kind"] == "pointwise":
                publisher = next(s for s in src["stages"] if graph.ops[e["producer"]] in s["insts"])
            if publisher["kind"] in ("lane", "pointwise"):
                pos = publisher["insts"].index(graph.ops[e["producer"]])
                tokens = publisher["attrs"].setdefault("publish_tokens", [])
                if pos not in tokens:
                    tokens.append(pos)
            if i == j and dst["kind"] in ("lane", "pointwise"):
                pos = dst["insts"].index(graph.ops[e["consumer"]])
                tokens = dst["attrs"].setdefault("await_tokens", [])
                if pos not in tokens:
                    tokens.append(pos)
                source = src["insts"].index(graph.ops[e["producer"]])
                senders = dst["attrs"].setdefault("await_sources", {}).setdefault(str(pos), [])
                if source not in senders:
                    senders.append(source)
                if dst["kind"] == "pointwise":
                    transport = "warp_sync"
        if i == j and macros[i]["kind"] == "lane":
            a = macros[i]["attrs"]
            src = macros[i]["insts"].index(graph.ops[e["producer"]])
            dst = macros[i]["insts"].index(graph.ops[e["consumer"]])
            if a["transport"] == "live_queue" or not src < a["cut"] <= dst:
                transport = "warp_sync" if e["payload"] == "completion" else "register"
        if i == j:
            storage = (
                "cta_shared"
                if (
                    transport in ("cta_shared_barrier", "vdcores")
                    or (e["payload"] == "completion" and macros[i]["kind"] in ("lane", "pointwise"))
                )
                else "register"
            )
            if transport == "cluster_barrier":
                storage = "cluster_shared"
            if transport in ("atomic", "live_queue") and macros[i]["kind"] == "argmax":
                # The work cursor distributes tiles. A separate acq_rel counter
                # publishes their partials to the last-arriving CTA.
                storage = "device_global"
                transport = "atomic"
        else:
            storage = "cuda_dependency" if e["payload"] == "completion" else "device_global"
        detail = {}
        if i == j and macros[i]["kind"] == "ready_group":
            stages = macros[i]["stages"]
            u, v = (
                next(k for k, m in enumerate(stages) if graph.ops[e[n]] in m["insts"])
                for n in ("producer", "consumer")
            )
            detail = dict(from_stage=u, to_stage=v)
            if u != v:
                transport, storage = "ready_queue", "device_global"
            if stages[u]["kind"] == "pointwise" and e["explicit"] and e["payload"] == "completion":
                stage = stages[u]
                pos = stage["insts"].index(graph.ops[e["producer"]])
                if u == v:
                    end = stage["insts"].index(graph.ops[e["consumer"]])
                    sources = (
                        stage["attrs"].setdefault("await_sources", {}).setdefault(str(end), [])
                    )
                    if pos not in sources:
                        sources.append(pos)
                    transport, storage = "warp_sync", "cta_shared"
        transfers.append(dict(**e, from_macro=i, to_macro=j, transport=transport, storage=storage,**detail))
    return transfers
