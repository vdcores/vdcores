"""Compile live KV length decisions into shared attention producer/consumer layouts."""

import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CATALOG = json.loads((HERE / "inst-length-approaches.json").read_text())
LAYOUTS = {name: layout for group in CATALOG for name, layout in group["variants"].items()}


def load_policy(path, model, *, auto=False):
    path = Path(path)
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as stream:
        result = json.load(stream)
    if "selection" not in result:
        raise ValueError("KV profile needs a completed holdout comparison")
    policy = result["selection"]["policy"]
    saved = {name: spec for group in result.get("catalog", []) for name, spec in group["variants"].items()}
    regions = policy["regions"] if isinstance(policy, dict) else policy
    names = [regions] if isinstance(regions, str) else [name for _, name in regions]
    # Adding a search arm must not invalidate measurements of unchanged arms.
    if result.get("model") != model or any(n not in LAYOUTS or saved.get(n) != LAYOUTS[n] for n in names):
        if auto:
            return "uniform"
        raise ValueError("KV profile has a different model or layout catalog")
    return policy


def qualified(row, name):
    """Check first-layer attention and final logits on identical KV and token inputs."""
    return row["relative_mae"][name] < 0.025 and row["attention_mae"][name] < 0.001


def layout(name, dim):
    spec = LAYOUTS[name]
    x, stages = spec.get("x", 16), spec.get("stages", 1)
    y, z, t, splits, warps = (spec[k] for k in ("y", "z", "t", "splits", "merge_warps"))
    if any(type(v) is not int or v <= 0 for v in (x, y, z, t, splits, warps, stages)):
        raise ValueError("KV layout dimensions must be positive integers")
    if x not in (8, 16) or dim//x > 8 or stages not in (1, 2, 3, 4):
        raise ValueError("Unsupported KV vector width or pipeline depth")
    if 4 % y or x*y*z % 32 or x*y*z > 1024 or warps > 32 or splits % warps:
        raise ValueError("Invalid head grouping, CTA size or merge fan-in")
    if stages * max(4*z*t*dim, 4*z*y*(dim+2)) > 48*1024:
        raise ValueError(f"{name} exceeds the static shared memory budget for head dimension {dim}")
    return {"name": name, "x": x, **spec}


def block_shape(spec):
    return spec.get("x", 16), spec["y"] * spec["z"]


def resolve_policy(model, capacity, policy, *, worker_owned=False, use_range=True):
    """Resolve a measured policy before compiling its attention connections."""
    if policy == "auto":
        if (model["heads"], model["kv_heads"]) != (32, 8) or capacity <= 256:
            return "auto"
        size = {(64, 16): "1b", (128, 32): "8b"}.get((model["head_dim"], model["layers"]))
        filename = f"inst-length-{size}-h100.json.gz"
        if size == "1b":
            # Queue workers require the cooperative control for the same geometry.
            filename = "inst-long-1b-h100.json.gz" if worker_owned else "inst-frontiers-1b-h100.json.gz"
        # These mappings own the internal launch edge and the split reduction
        # extent. A smaller allocation can change the number of stripes.
        if size and capacity == 131072 and use_range and not worker_owned:
            filename = f"inst-cycle-{size}-h100.json.gz"
        path = HERE / "results" / filename
        return load_policy(path, model, auto=True) if size and path.exists() else "uniform"
    if isinstance(policy, Path) or (isinstance(policy, str) and policy.endswith((".json", ".json.gz"))):
        return load_policy(policy, model)
    return policy


def compile_regions(model, capacity, policy):
    """Regions start at an inclusive, one-based active length (including the append)."""
    policy = resolve_policy(model, capacity, policy)
    if policy == "auto":
        return "kernel", []
    dispatch, placement, mappings, by_start = "graph", {}, {}, {}
    if isinstance(policy, dict):
        placement = policy.get("composition", {})
        mappings = policy.get("mappings", {})
        if not isinstance(placement, dict) or set(placement)-LAYOUTS.keys():
            raise ValueError("Unknown placement target")
        if not isinstance(mappings, dict) or set(mappings)-LAYOUTS.keys() or set(mappings).intersection(placement):
            raise ValueError("A physical layout needs one unambiguous mapping")
        by_start = policy.get("region_mappings", {})
        if not isinstance(by_start, dict) or (by_start and policy.get("dispatch") != "graph"):
            raise ValueError("Per-region mappings need graph dispatch")
        dispatch, policy = policy.get("dispatch"), policy.get("regions")
    if dispatch not in ("graph", "kernel"):
        raise ValueError("Expected graph or kernel KV dispatch")
    if (model["heads"], model["kv_heads"]) != (32, 8):
        raise ValueError("The KV layout catalog needs 32 query heads and 8 KV heads")
    if isinstance(policy, str):
        policy = [[1, policy]]
    if not isinstance(policy, (list, tuple)) or not all(
        isinstance(item, (list, tuple)) and len(item) == 2 for item in policy
    ):
        raise ValueError("Expected a list of KV start positions and layout names")
    if not policy or policy[0][0] != 1:
        raise ValueError("KV regions must cover the first position")
    if set(by_start) - {str(start) for start, _ in policy}:
        raise ValueError("Mapping refers to an unknown region")
    regions = []
    previous = 0
    for start, name in policy:
        if type(start) is not int or start <= previous or not isinstance(name, str) or name not in LAYOUTS:
            raise ValueError(f"Invalid KV region {(start, name)}")
        previous = start
        if start > capacity:
            continue
        r = layout(name, model["head_dim"])
        if str(start) in by_start:
            r["mapping"] = by_start[str(start)]
        elif name in mappings:
            r["mapping"] = mappings[name]
        elif name in placement:
            if not isinstance(placement[name], dict):
                raise ValueError("Expected a map of placement choices")
            r["placement"] = placement[name]
            # Group fewer/more independent query heads without changing
            # lane or position reductions. Each row keeps its operand order.
            warps = placement[name].get("compute_warps", r["x"]*r["y"]*r["z"]//32)
            if type(warps) is not int or warps < 1:
                raise ValueError("Expected a positive integer consumer warp count")
            y, rem = divmod(warps*32, r["x"]*r["z"])
            if rem or y < 1 or (model["heads"]//model["kv_heads"]) % y:
                raise ValueError("Consumer warps must own whole head groups")
            r["y"] = y
        mapping = r.get("mapping", {})
        if "reduction" in mapping:
            from inst_reduction import Reduction
            if dispatch != "graph" or "execution" not in mapping:
                raise ValueError("A rewritten reduction needs its own vectorized graph body")
            r = Reduction(**mapping["reduction"]).bind(r, model["head_dim"], capacity)
        if regions:
            p = regions[-1]
            if dispatch == "kernel" and block_shape(p) != block_shape(r):
                raise ValueError("A shared block needs equal lane widths and thread counts across KV regions")
            if p["name"] == name and p.get("mapping") == r.get("mapping"):
                continue
        regions.append(dict(start=start, **r))
    if len(regions) == 1:
        dispatch = "kernel"
    for i, r in enumerate(regions):
        end = regions[i+1]["start"]-1 if dispatch == "kernel" and i+1 < len(regions) else capacity
        tile = r["z"] * r["t"]
        r["splits"] = min(r["splits"], (end+tile-1)//tile)
        if r["splits"] % r["merge_warps"]:
            r["merge_warps"] = 1
    return dispatch, regions


def propose(screen, weights, max_regions, dispatch, guard=None):
    """Minimize weighted relative latency over compatible contiguous length ranges.

    Each DP state ends in a particular layout with a given count of regions.
    Each boundary starts at the first measured active length on the right.
    The predicted score is only a proposal. Joint lowering changes occupancy.
    """
    lengths = sorted(screen)
    names = list(screen[lengths[0]]["median_ms"])
    threads = {n: block_shape(LAYOUTS[n]) for n in names}
    states = {}
    for length in lengths:
        row = screen[length]["median_ms"]
        updated = {}
        for name in names:
            if not qualified(screen[length], name) or (guard and not qualified(guard[length], name)):
                continue
            cost = weights[length] * row[name] / row["uniform"]
            if not states:
                updated[1, name] = cost, [[1, name]]
                continue
            for (count, prev), (subtotal, path) in states.items():
                if dispatch == "kernel" and threads[name] != threads[prev]:
                    continue
                key = count + int(prev != name), name
                if key[0] > max_regions or (key in updated and updated[key][0] <= subtotal+cost):
                    continue
                updated[key] = subtotal+cost, path if prev == name else path + [[length+1, name]]
        states = updated
        if not states:
            return {}
    single = min((v for (n, _), v in states.items() if n == 1), default=None)
    best = min(states.values(), key=lambda v: (v[0], len(v[1])))
    return dict(flexible=single[1], regional=best[1]) if single else dict(regional=best[1])
