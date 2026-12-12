"""Place repeated warp instructions by the lifetimes of shared tile values.

A donor declares its movable reads and its arithmetic collectives. The planner
has no kernel names, tensor names or length buckets. A placement changes the
owners of reads, never the width of a register-connected collective.
"""

import itertools
import math
import random

from inst_dependencies import dependencies


# SM90 opt-in limit. A profile can lower either resource ceiling.
OPTIN = 227 * 1024
STATIC = 48 * 1024


def protocol(choice):
    return choice.get("barrier", "mbarrier" if choice["producer_warps"] else "cta")


def scratch_bytes(macro):
    """The ring can use dynamic shared memory. Barrier state remains static."""
    loops = macro.get("tile_loops", [])
    if not loops or max(p["plan"]["shared_bytes"] for p in loops) <= STATIC:
        return 0
    return max(p["loop"]["slot_bytes"] * p["plan"]["choice"]["slots"] for p in loops)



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
    required = {"slots", "producer_warps", "copy"}
    if (not isinstance(choice, dict) or not required <= choice.keys()
            or choice.keys() - required - {"barrier", "compute_warps", "issue", "cut"}):
        raise ValueError("Invalid placement fields")
    slots, producers, method = (choice[k] for k in ("slots", "producer_warps", "copy"))
    consumers = choice.get("compute_warps", loop["compute_warps"])
    barrier = protocol(choice)
    if (type(slots) is not int or type(producers) is not int or type(consumers) is not int
            or producers < 0 or consumers < 1 or (consumers+producers)*32 > loop.get("thread_limit", 1024)
            or consumers not in loop.get("widths", [loop["compute_warps"]]) or slots < 1):
        raise ValueError("Invalid ring depth or warp assignment")
    if (choice.get("issue", "early") not in ("early", "late", "after_setup")
            or choice.get("cut", "local") not in ("local", "publish")):
        raise ValueError("Unknown prefetch frontier or partition")
    if method not in ("sync", "async", "bulk"):
        raise ValueError("Unknown copy primitive")
    if producers:
        if barrier not in ("named", "mbarrier") or (barrier == "named" and 2*slots+2 > 16):
            raise ValueError("Named barrier IDs 0 and 1 are reserved for CTA and local writers")
        if method == "bulk" and (barrier != "mbarrier" or producers > len(moves)):
            raise ValueError("Bulk transfers require transaction barriers and an issuing warp per group")
    elif (barrier != "cta" or method == "bulk" or (method == "sync") != (slots == 1)
          or slots > 9):
        raise ValueError("Cooperative cp.async supports at most eight outstanding commit groups")
    shared = loop.get("fixed_bytes", 0) + slots * (loop["slot_bytes"] + (16 if barrier == "mbarrier" else 0))
    if shared > loop.get("shared_limit", OPTIN):
        raise ValueError("Tile slots and their barriers exceed CTA shared memory")
    owners = list(range(consumers))
    insts = []
    for i, inst in enumerate(loop["instructions"]):
        warps = owners
        if i in moves:
            if method not in inst["implementations"]:
                raise ValueError("This read has no compatible copy primitive")
            if producers:
                j = moves.index(i)
                if producers <= len(moves):
                    warps = [consumers + j % producers]
                else:
                    # Stripe a read over a contiguous group of whole warps.
                    lo, hi = j*producers//len(moves), (j+1)*producers//len(moves)
                    if (hi-lo-1)*512 >= loop["values"][inst["outputs"][0]]["bytes"]:
                        raise ValueError("A producer would receive no vector on a full tile")
                    warps = list(range(consumers+lo, consumers+hi))
        collective = inst.get("collective", 1)
        if (type(collective) is not int or collective < 1
                or len(warps) % collective or warps[0] % collective):
            raise ValueError("Placement would split a collective")
        insts.append(dict(inst, warps=warps, **({"primitive": method} if i in moves else {})))
    local_barriers = set()
    for e in edges:
        if e["producer"] in moves:
            e["transport"] = barrier+".ready" if producers else "cta.sync"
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
                  transport=barrier+".free" if producers else "cta.sync") for m in moves]
    return dict(choice=choice, insts=insts, moves=moves, first_read=first, last_read=last,
                local_barriers=sorted(local_barriers),
                transfers=edges, reuse=reuse, threads=32*(consumers+producers), shared_bytes=shared,
                compute_warps=consumers, barriers=2*slots if producers else 0)


def domain(site):
    """Yield the legal product without making the search budget a legality constraint."""
    loop, evidence = site["loop"], site["profile"]
    moves, *_ = analyze(loop)
    sizes = [loop["values"][loop["instructions"][m]["outputs"][0]]["bytes"] for m in moves]
    threads = loop.get("thread_limit", 1024)
    depth = min(math.ceil(evidence["tiles_per_cta"]),
                (loop.get("shared_limit", OPTIN)-loop.get("fixed_bytes", 0))//loop["slot_bytes"])
    # Factor the independent axes. Validate each owner/primitive combination
    # once before combining it with the legal ring depths and frontiers.
    for width in loop.get("widths", [loop["compute_warps"]]):
        limit = min(threads//32-width, sum(math.ceil(s/512) for s in sizes))
        for count in range(limit+1):
            for primitive in ("async", "bulk", "sync"):
                for barrier in (("named", "mbarrier") if count else ("cta",)):
                    start = 2 if not count and primitive == "async" else 1
                    choice = dict(slots=start, producer_warps=count, copy=primitive, barrier=barrier,
                                  compute_warps=width)
                    try:
                        place(loop, choice)
                    except ValueError:
                        continue
                    stop = depth
                    if barrier == "named":
                        stop = min(7, stop)
                    elif barrier == "cta":
                        stop = min(9 if primitive == "async" else 1, stop)
                    else:
                        stop = min(stop, (loop.get("shared_limit", OPTIN)-loop.get("fixed_bytes", 0))
                                   // (loop["slot_bytes"]+16))
                    for slots, cut, issue in itertools.product(range(start, stop+1),
                            site.get("cuts", ["local"]), site.get("issues", ["early"])):
                        yield dict(choice, slots=slots, cut=cut, issue=issue)


def sample(site, budget, seed=0):
    """Stratify across frontiers and resource extremes, then sample joint decisions."""
    pool = list(domain(site))
    if not pool:
        return
    rng = random.Random(seed)
    rng.shuffle(pool)
    cur = site["current"] or dict(slots=1, producer_warps=0, copy="sync")
    base = dict(compute_warps=site["loop"]["compute_warps"], issue="early", cut="local",
                barrier=protocol(cur))
    base.update(cur)
    if site.get("pair_cuts"):
        pool = [c for c in pool if c["issue"] == base["issue"]]

    def distance(c):
        return sum(c[k] != base[k] for k in c)
    pool = [c for c in pool if c != base]
    # Matched comparisons of prefetch timing within each legal cut.
    priority = [c for c in pool if all(c[k] == base[k] for k in c if k not in ("issue", "cut"))]
    # Cover each new resource axis even under a small compilation budget.
    for key in ("barrier", "copy", "compute_warps", "producer_warps", "slots"):
        levels = sorted({c[key] for c in pool} - {base[key]})
        if len(levels) > 3:
            levels = [levels[0], levels[-1], rng.choice(levels[1:-1])]
        for level in levels:
            alternatives = (c for c in pool if c[key] == level)
            priority.append(min(alternatives, key=distance))
    seen = set()
    for candidate in itertools.chain(priority, pool):
        cuts = site["cuts"] if site.get("pair_cuts") else [candidate["cut"]]
        group = []
        for cut in cuts:
            c = dict(candidate, cut=cut)
            key = tuple(sorted(c.items()))
            if c != base and key not in seen:
                group.append(c)
                seen.add(key)
        if len(seen) > budget:
            break
        yield from group
        if len(seen) == budget:
            break


def proposals(observed, budget=32, seed=0):
    """Generate candidates from observed wait regions and legal dataflow cuts."""
    for site in observed.get("tile_loops", []):
        evidence = site["profile"]
        trips = evidence["tiles_per_cta"]
        explore = observed.get("explore", False)
        if trips < 2 and len(site.get("cuts", ())) < 2 and not explore:
            continue
        if "wait_cycles" in evidence:
            stall = evidence["wait_cycles"] / max(evidence["loop_cycles"], 1)
            if stall < 0.05 and not explore:
                continue
            signal = f"Consumer wait region occupies {stall:.1%} of the loop across {trips:.1f} tiles per CTA."
        else:
            fraction = evidence.get("exclusive_fraction", 0)
            if fraction < 0.8 and not explore:
                continue
            signal = f"Exclusive role time accounts for {fraction:.1%} with {trips:.1f} tiles per CTA."
        variants = {}
        for c in sample(site, budget, observed.get("placement_seed", seed)):
            name = ("{cut}-{issue}-{copy}-{barrier}-{compute_warps}c-"
                    "{producer_warps}p-{slots}s").format(**c)
            variants[name] = {"composition": {site["key"]: c}}
        if variants:
            yield dict(id="tile-placement-" + site["key"], roles=[site["role"]], variants=variants,
                       signal=signal, approach="Vary the cut, copy frontier, owners, barriers and ring together.",
                       tradeoff="Earlier immutable reads can overlap a predecessor. Extra warps and storage limit residency.")
