"""Schedule immutable reads, launch edges and physical work over a recurrent decoder.

The index space of a decision is a repeated instruction footprint. Macro
IDs can change at each length boundary. Resolve them again after every cut.
"""

from dataclasses import replace

from inst_sm import prefetch


def footprint(m):
    a = m["attrs"]
    if m["kind"] == "dense":
        return f"{a['rows']}x{a['cols']}"
    if m["kind"] in ("attn_chunk", "attn_merge"):
        return "phase0" if m["kind"] == "attn_chunk" else "phase1"
    if m["kind"] == "fragment":
        return f"phase{a['phase']}"
    return m["kind"]


def sites(plan):
    """Index a circular schedule including the next iteration's seed."""
    ms = plan["macros"]
    sites = {}
    for i, m in enumerate(ms):
        key = footprint(m)
        a = m["attrs"]
        d = sites.setdefault(
            key,
            dict(
                ids=[],
                instructions=len(m["insts"]),
                kind=m["kind"],
                producer=footprint(ms[i - 1]),
                consumer=footprint(ms[(i + 1) % len(ms)]),
            ),
        )
        d["ids"].append(i)
        if m["kind"] == "dense":
            d.update(
                bytes=a["rows"] * a["cols"] * 3 // 2,
                warps=a["warps"],
                tiles=a["rows"] // 16,
                splits=a["splits"],
                packets=a["cols"] // (64 * a["warps"]),
                norm=bool(a.get("norm_ranks")),
                acquire=a.get("acquire", False),
                trigger=a.get("trigger", False),
            )
    return sites


def connect(plan, i, mode):
    ms = plan["macros"]
    first, second = ms[i - 1 : i + 1]
    if mode not in ("cuda", "pdl") or first["kind"] not in ("norm", "dense") or i <= 1:
        raise ValueError("Not a mutable launch edge")
    edge = next((e for e in second["incoming"] if e["source"] == first["id"]), None)
    if not edge:
        raise ValueError("Connection must follow a data edge")
    edge["transport"] = mode
    first["attrs"]["trigger"] = second["attrs"]["acquire"] = mode == "pdl"
    if mode == "cuda":
        first["attrs"]["release_at"] = "entry"
        second["attrs"]["prefetch"] = "l2"
    for e in plan["transfers"]:
        if e.get("from_macro") == first["id"] and e.get("to_macro") == second["id"]:
            e["transport"] = mode


def attach_hint(src, load, program, region):
    """Lower a weight read into an earlier issuer. Its value is never required."""
    a = src["attrs"]
    kind = src["kind"]
    size, chunk, workers, route, warp = (load[k] for k in ("bytes", "chunk", "workers", "route", "warp"))
    if "early_loads" in src:
        raise ValueError("Two packet requests compete for the same port")
    src["early_loads"] = [load]
    if kind == "dense":
        a.update(
            successor_bytes=size,
            successor_chunk=chunk,
            successor_workers=workers,
            hint_route=route,
            hint_warp=warp,
            hint_tail=load["tail"],
            hint_phase=load["phase"],
        )
    elif kind == "fragment":
        from inst_fragments import stages

        if region["mapping"].get("prefix"):
            raise ValueError("A mixed layer mapping requires its own packet port")
        if warp * 32 >= a["threads"] or a.get("fabric") or not program:
            raise ValueError("Packet issuer unavailable")
        name = ("weight_packets", load["consumer"])
        if len(src["ports"]) != len(program.ports):
            raise ValueError("Operand extension needs an unspilled array binding")
        hint = prefetch(
            f"p{len(program.ports)}",
            size,
            chunk,
            workers,
            route=route,
            warp=warp,
            tid="threadIdx.x+blockDim.x*(threadIdx.y+blockDim.y*threadIdx.z)",
        )
        binding = replace(program, ports=[*program.ports, "const char*"], entry=hint)
        phase = a["phase"]
        # Re-lower through the original binding. Preserve external PDL
        # endpoints even when the other half of the scan is replaced.
        groups, _, _ = stages(
            binding, region["mapping"], [], None, acquire=a["acquire"], trigger=a["trigger"]
        )
        src["code"] = groups[phase]["code"]
        src["ports"] = [*src["ports"], name]
    elif kind in ("attn_chunk", "attn_merge"):
        if route != "cta" or warp:
            raise ValueError("Unmapped tile uses a single CTA issuer")
    elif kind == "argmax":
        if warp >= 8 or a["internal_transport"] != "atomic":
            raise ValueError("Unsupported sampler warp")
    elif kind == "norm":
        if warp or route != "cta":
            raise ValueError("Normalization uses one issuer per CTA")
    else:
        raise ValueError("No immutable packet port on this binding")


def apply(plan, policy, graph, program=None, region=None):
    from inst_runtime import inst_dense

    allowed = {"token_link", "placement", "moves", "sampler"}
    if not isinstance(policy, dict) or set(policy) - allowed:
        raise ValueError("Unknown cycle decision")
    ms = plan["macros"]
    index = sites(plan)
    changed = set()
    for key, opts in policy.get("placement", {}).items():
        if key not in index or index[key]["kind"] != "dense":
            raise ValueError("Unknown projection footprint")
        opts = dict(opts)
        indices = index[key]["ids"]
        if "occurrence" in opts:
            occurrence = opts.pop("occurrence")
            if type(occurrence) is not int or not -len(indices) <= occurrence < len(indices):
                raise ValueError("No such placement in this iteration")
            indices = [indices[occurrence]]
        if "link" in opts and (opts["link"] not in ("cuda", "pdl") or max(indices) <= 1):
            raise ValueError("The first launch edge is controlled by token_link")
        if set(opts) - {
            "link",
            "residency",
            "worker_ctas",
            "compact_partials",
            "release_at",
            "tile_stripes",
            "prefetch",
            "order",
            "unroll_k",
            "norm_delivery",
            "depth",
            "parallel_columns",
            "preload_warps",
        }:
            raise ValueError("Placement must preserve operand layout")
        for i in indices:
            attrs = ms[i]["attrs"]
            if "link" in opts and i > 1:
                connect(plan, i, opts["link"])
                changed.add(i - 1)
            attrs.update({k: v for k, v in opts.items() if k != "link"})
            changed.add(i)
    if "sampler" in policy:
        chunk = policy["sampler"]
        if ms[-1]["kind"] != "argmax" or chunk not in (512, 1024, 2048, 4096, 8192):
            raise ValueError("Invalid final reduction")
        ms[-1]["attrs"]["chunk"] = chunk

    moves = []
    # Only issue an earlier read when its allocation can be followed
    # all the way back to an external immutable instruction operand.
    readers = graph["packet_readers"]
    eligible = sorted(i for i, pcs in readers.items() if pcs)
    for req in policy.get("moves", []):
        if set(req) - {
            "source",
            "occurrence",
            "distance",
            "bytes",
            "chunk",
            "workers",
            "warp",
            "route",
            "tail",
            "phase",
        }:
            raise ValueError("Unknown movement decision")
        dist = req.get("distance", 1)
        if type(dist) is not int or not 1 <= dist <= len(eligible):
            raise ValueError("Invalid read distance")
        if req.get("source") not in index:
            raise ValueError("Missing packet issuer")
        issuers = index[req["source"]]["ids"]
        if "occurrence" in req:
            occurrence = req["occurrence"]
            if type(occurrence) is not int or not -len(issuers) <= occurrence < len(issuers):
                raise ValueError("No such issuer in this iteration")
            issuers = [issuers[occurrence]]
        for i in issuers:
            # The destination is an immutable packet operand, never an activation.
            j = ([k for k in eligible if k > i] + [k for k in eligible if k <= i])[dist - 1]
            dest = ms[j]
            size = req.get("bytes")
            if type(size) is not int or not 0 < size <= index[footprint(dest)]["bytes"]:
                raise ValueError("Packet range exceeds target allocation")
            load = dict(
                consumer=dest["id"],
                bytes=size,
                chunk=req.get("chunk", 16384),
                workers=req.get("workers", 0),
                warp=req.get("warp", 0),
                route=req.get("route", "cta"),
                tail=req.get("tail", False),
                phase=req.get("phase", "entry"),
            )
            prefetch(
                "p",
                size,
                load["chunk"],
                load["workers"],
                route=load["route"],
                warp=load["warp"],
                late=load["tail"],
            )
            if ms[i]["kind"] != "dense" and (load["phase"] != "entry" or load["tail"]):
                raise ValueError("This issuer only supports entry")
            if ms[i]["attrs"].get("residency", "cuda") != "cuda" and load["phase"] == "before_reduce":
                # A persistent worker can retire many tiles. Issue once at
                # the end of its last tile, after its warps rejoin.
                load["phase"] = "worker_tail"
            attach_hint(ms[i], load, program, region)
            changed.add(i)
            moves.append(
                dict(
                    op="successor.prefetch.l2",
                    src=i,
                    dst=j,
                    iteration=int(j <= i),
                    inputs=packet_inputs(plan, dest),
                    reader_pcs=readers[j],
                    **load,
                )
            )
    for i in sorted(changed):
        m = ms[i]
        if m["kind"] == "dense":
            spec = inst_dense.DenseSpec.from_attrs(m["attrs"])
            if spec.global_partials or spec.materialize != "none":
                raise ValueError("The selected tile needs an external reduction binding")
            m["insts"] = inst_dense.instruction_lists(spec)["dense"]
    plan["generation"].update(cycle_schedule=policy, packet_moves=moves, feedback=graph["feedback"])


def cycle_ir(config, plan):
    """Close the finite instruction DAG with loop-carried state.

    Consumers of a previous iteration must never participate in same-iteration
    topological sorting. Keep their iteration distance in a separate edge set.
    The sampling epilogue advances the rotary view as it publishes the new ID.
    """
    from inst_dependencies import dependencies
    from inst_ir import llama_program

    ir = llama_program(config, 1, plan["generation"]["schedule_context"])
    ops = ir["instructions"]
    values = ir["values"]
    sources = {v: i for i, op in enumerate(ops) for v in op["outputs"]}
    sample = sources[ir["outputs"]["tokens"]]
    previous = {"ids": sample}
    previous.update({n: sample for n in values if "state_view" in plan["values"].get(n, {})})
    for v, spec in values.items():
        original = spec.get("alias_of")
        if original and values[original]["role"] == "cache":
            previous[original] = sources[v]
    feedback = []
    packets = {}
    for pc, op in enumerate(ops):
        for name in op["inputs"]:
            if name in previous:
                feedback.append(
                    dict(
                        producer=previous[name],
                        consumer=pc,
                        iteration=1,
                        operand=name,
                        storage="device_global",
                        payload="tensor",
                    )
                )
            if values[name]["role"] == "weight":
                packets.setdefault(name, []).append(pc)
    # Match through SSA operands. One packed tile may span several checkpoint
    # tensors. The reductions and gather are dependencies, never movable reads.
    readers = {}
    for i, m in enumerate(plan["macros"]):
        if m["kind"] != "dense":
            continue
        names = packet_inputs(plan, m)
        readers[i] = sorted({pc for name in names for pc in packets[name]})
    return dict(
        instructions=len(ops), dependencies=dependencies(ir), feedback=feedback, packet_readers=readers
    )


def packet_inputs(plan, macro):
    values = plan["values"]
    # The one-dimensional RMS scale is distinct from a packed operand.
    names = [n for n in macro["inputs"] if values[n]["role"] == "weight" and len(values[n]["shape"]) == 2]
    if not names or not any("weight" in op.get("inputs", ()) for op in macro["insts"]):
        raise ValueError("An early read requires an immutable packed operand")
    return names
