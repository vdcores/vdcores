"""Place repeated warp instructions by the lifetimes of shared tile values.

A donor declares its movable reads and its arithmetic collectives. The planner
has no kernel names, tensor names or length buckets. A placement changes the
owners of reads, never the width of a register-connected collective.
"""

from inst_dependencies import dependencies


def analyze(loop):
    ops, values = loop["instructions"], loop["values"]
    edges = dependencies(loop)
    moves, users = [], []
    defined = set()
    for i, inst in enumerate(ops):
        if any(v not in defined and not values[v].get("external") for v in inst["inputs"]):
            raise ValueError("Tile instructions need topologically defined operands")
        if any(v in defined or values[v].get("external") for v in inst["outputs"]):
            raise ValueError("Tile instructions need unique definitions")
        defined.update(inst["outputs"])
        if inst.get("effect") != "copy":
            continue
        src, = inst["inputs"]
        dst, = inst["outputs"]
        if (values[src]["space"] != "global" or not values[src].get("immutable")
                or values[dst]["space"] != "shared" or not values[src].get("external")):
            raise ValueError("Only immutable external reads into shared tiles can move ahead")
        size = values[dst]["bytes"]
        if type(size) is not int or size <= 0 or size % 16:
            raise ValueError("Shared copies require positive aligned vector extents")
        moves.append(i)
    if not moves or len(moves) == len(ops):
        raise ValueError("Expected a tile producer and a consumer")
    for e in edges:
        if e["producer"] >= e["consumer"]:
            raise ValueError("The tile instruction order violates a dependency")
        if e["consumer"] in moves or e["mapping"] == "whole_grid":
            raise ValueError("Cannot hoist through a dependency or a whole-grid ordering edge")
        if e["producer"] in moves:
            users.append(e["consumer"])
    if any(not any(e["producer"] == m and e["payload"] == "tensor" for e in edges) for m in moves):
        raise ValueError("Unused movement in repeated tile loop")
    if sum(values[ops[i]["outputs"][0]]["bytes"] for i in moves) > loop["slot_bytes"]:
        raise ValueError("Insufficient storage for independent copy destinations")
    return moves, edges, min(users), max(users)


def place(loop, choice):
    """Lower copy/read and read/overwrite edges for a bounded repeated SSA tile."""
    moves, edges, first, last = analyze(loop)
    if not isinstance(choice, dict) or set(choice) != {"slots", "producer_warps", "copy"}:
        raise ValueError("A placement specifies slots, producer_warps and copy")
    slots, producers, method = (choice[k] for k in ("slots", "producer_warps", "copy"))
    consumers = loop["compute_warps"]
    if (type(slots) is not int or type(producers) is not int or type(consumers) is not int
            or not 0 <= producers <= len(moves) or consumers < 1 or consumers+producers > 32
            or not 1 <= slots <= 8):
        raise ValueError("Invalid ring depth or warp assignment")
    if method not in ("sync", "async", "bulk") or (method == "bulk" and not producers):
        raise ValueError("Unsupported copy placement")
    if not producers and ((method == "sync") != (slots == 1)):
        raise ValueError("Cooperative async staging needs a future slot")
    shared = loop.get("fixed_bytes", 0) + slots * (loop["slot_bytes"] + (16 if producers else 0))
    if shared > loop.get("shared_limit", 48*1024):
        raise ValueError("Tile slots and their barriers exceed CTA shared memory")
    owners = list(range(consumers))
    insts = []
    for i, inst in enumerate(loop["instructions"]):
        warps = owners
        if i in moves:
            if method not in inst["implementations"]:
                raise ValueError("This read has no compatible copy primitive")
            if producers:
                warps = [consumers + moves.index(i) % producers]
        collective = inst.get("collective", 1)
        if (type(collective) is not int or collective < 1
                or len(warps) % collective or warps[0] % collective):
            raise ValueError("Placement would split a collective")
        insts.append(dict(inst, warps=warps, **({"primitive": method} if i in moves else {})))
    local_barriers = set()
    for e in edges:
        if e["producer"] in moves:
            e["transport"] = "mbarrier.ready" if producers else "cta.sync"
        elif loop["values"].get(e["operand"], {}).get("space") == "shared":
            # A local writer independent of the incoming reads can publish
            # with the same cooperative barrier, before their first use.
            if not producers and e["producer"] < first <= e["consumer"]:
                e["transport"] = "cta.sync"
            else:
                local_barriers.add(e["producer"])
                e["transport"] = "cta.named"
        else:
            e["transport"] = "order" if e["payload"] == "completion" else "register"
    # One frontier can publish several same-iteration values together. The
    # reverse edge is loop carried, after *all* uses and before the next write.
    reuse = [dict(producer=last, consumer=m, operand=insts[m]["outputs"][0], distance=slots,
                  transport="mbarrier.free" if producers else "cta.sync") for m in moves]
    return dict(choice=choice, insts=insts, moves=moves, first_read=first, last_read=last,
                local_barriers=sorted(local_barriers),
                transfers=edges, reuse=reuse, threads=32*(consumers+producers), shared_bytes=shared,
                compute_warps=consumers, barriers=2*slots if producers else 0)


def proposals(observed):
    """Generate candidates from measured exposed waits, subject to physical feasibility."""
    for site in observed.get("tile_loops", []):
        loop, evidence = site["loop"], site["profile"]
        trips = evidence["tiles_per_cta"]
        if trips < 2:
            continue
        if "wait_cycles" in evidence:
            stall = evidence["wait_cycles"] / max(evidence["loop_cycles"], 1)
            if stall < 0.05:
                continue
            signal = f"Consumer wait region occupies {stall:.1%} of the loop across {trips:.1f} tiles per CTA."
        else:
            # An interval trace cannot diagnose data stalls. A mostly
            # exclusive stream is a reason to probe, never to promote.
            fraction = evidence.get("exclusive_fraction", 0)
            if fraction < 0.8:
                continue
            signal = f"Exclusive role time accounts for {fraction:.1%} with {trips:.1f} tiles per CTA."
        moves, *_ = analyze(loop)
        variants = {}
        # Keep the cooperative control and change one resource at a time.
        # More slots allow a bigger lead but also lower resident block count.
        for slots in range(2, min(4, int(trips))+1):
            for count in range(len(moves)+1):
                for copy in ("async", "bulk"):
                    choice = dict(slots=slots, producer_warps=count, copy=copy)
                    if choice == site["current"]:
                        continue
                    try:
                        place(loop, choice)
                    except ValueError:
                        continue
                    variants[f"{copy}-{count}p-{slots}s"] = {"composition": {site["key"]: choice}}
        if variants:
            yield dict(id="tile-placement-" + site["key"], roles=[site["role"]], variants=variants,
                       signal=signal,
                       approach="Move independent reads across warps or iterations using the same tensor edges.",
                       tradeoff="Dedicated warps, ready/free barriers and extra slots consume CTA resources.")
