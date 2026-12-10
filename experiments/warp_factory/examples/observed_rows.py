#!/usr/bin/env python3
"""Propose linked normalization and MMA placements from observed SSA row fan-out."""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inst_graph import Graph, projection


def suggest(request):
    program = json.loads(Path(request["program"]).read_text())
    if program["batch"] != 1:
        return []
    graph = Graph(program)
    plan = json.loads(Path(request["plan"]).read_text())
    grids = {
        (m["attrs"]["rows"], m["attrs"]["cols"]): m["attrs"]
        for m in plan["macros"]
        if m["kind"] == "dense"
    }
    fusion, columns, preload, roles = {}, {}, {}, set()
    for kind, ids in graph.units():
        if kind != "dense":
            continue
        attrs, _, row, residual, _, _ = projection(graph, ids)
        producer = graph.defs.get(row)
        shape = (attrs["rows"], attrs["cols"])
        grid = grids.get(shape)
        if (
            producer is None
            or graph.ops[producer]["op"] != "norm_apply"
            or residual
            or row in graph.exports
            or set(graph.users[row]).difference(ids)
            or not grid
            or grid["splits"] != 1
            or grid["in_layout"] != "row"
        ):
            continue
        key = f"{shape[0]}x{shape[1]}"
        role = "dense/" + grid["role"]
        if request["observation"]["attributed_us"].get(role, 0) <= 0:
            continue
        roles.add(role)
        fusion[key] = {"ranks": 1, "credit_us": 8, "reduction": "each_warp"}
        if grid["warps"] >= 16:
            columns[key] = {"parallel_columns": True}
            overlaps = request["observation"]["overlap_by_connection"]
            if shape[1] // (grid["warps"] * 64) <= 8 and any(
                edge.endswith(" -> " + role) and stats["median_overlap_us"] > 0
                for edge, stats in overlaps.items()
            ):
                preload[key] = {"parallel_columns": True, "prefetch": "register_all"}
    if not fusion:
        return []
    variants = {"shared-row": {"fuse_norm": fusion, "dense": columns}}
    if preload:
        variants["preload"] = {"fuse_norm": fusion, "dense": {**columns, **preload}}
    if request["incumbent"].get("fuse_norm"):
        variants = dict(reversed(variants.items()))
    group = dict(
        roles=sorted(roles) + ["norm"],
        signal="A private normalized SSA value feeds multiple MMA tile instances.",
        approach="Compose the row producer with its consumer and repartition wide reductions among four lanes. Try register preload where PDL intervals overlap.",
        tradeoff="Eliding global publication saves a launch. Replicating rows uses SM resources, and preloaded weights extend register lifetimes.",
        variants=variants,
    )
    # New shapes or profiled variants create a new family. A replay retains the original suggestions.
    group["id"] = (
        "private-row-"
        + hashlib.sha256(json.dumps(group, sort_keys=True).encode()).hexdigest()[:10]
    )
    return [group]


if __name__ == "__main__":
    print(json.dumps(suggest(json.loads(Path(sys.argv[1]).read_text()))))
