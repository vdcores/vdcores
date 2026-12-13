"""Place optional reads of immutable operands and retile the final writes independently."""

from collections import defaultdict
from itertools import product

from . import replica

MIB = 1024 * 1024


def insert(src, hp, size, threads, link):
    """Emit bounded L2 requests. No reader relies on CTA order or hint completion."""
    slot = hp["at"]
    chunk = hp["packet"]
    start = hp.get("warp", 0)
    width = hp.get("streams", threads // 32)
    if (
        any(type(n) is not int for n in (slot, chunk, start, width, size))
        or slot not in (range(5) if link == "replica" else (0, 4))
        or chunk % 16
        or not 16 <= chunk <= size
        or not 1 <= width <= threads // 32
        or start < 0
        or start + width > threads // 32
        or "ENTRY(Args a0" not in src
    ):
        raise ValueError("Invalid transfer placement")
    # Warp-major order permits one issuing warp per CTA or several stripes.
    # The final incomplete stripe is left to mandatory loads.
    opening = f"""
    auto move=[&](int at){{
        if(at=={slot} && !lane && warp>={start} && warp<{start + width}){{
            for(int j=(warp-{start})*int(gridDim.x)+blockIdx.x;
                j<{size // chunk};j+={width}*int(gridDim.x))
                asm volatile("cp.async.bulk.prefetch.L2.global [%0],{chunk};"
                  ::"l"(a0.get(11)+j*{chunk // 2}):"memory");
        }}
    }};
    move(0);
    """
    # A CTA leaving along an early return can omit its optional tail hint.
    head, body = src.split("{", 1)
    return head + "{" + opening + body.rstrip()[:-1] + "move(4);}"


def readers(m, calls):
    """An immutable input is a candidate irrespective of its kernel of origin."""
    for c in calls:
        keys = m.actions["instructions"][c.first]["inputs"]
        if not c.operands or len(keys) != 1:
            continue
        w = getattr(m, "weights", {}).get(keys[0])
        if w is not None and c.operands[0].data_ptr() == w.data_ptr():
            yield c


def gaps(m, calls, flow, reach=6):
    """Collect placements by producer resources and consumer geometry across cuts."""
    immutable = {c.first for c in readers(m, calls)}
    # The same construction works for an entirely split import.
    for i, c in enumerate(calls):
        k = str(c.first)
        cfg = flow.get(k, {})
        if not cfg and replica.private(m, calls[i : i + 2]):
            cfg = dict(
                link="replica", length=2, warps=32, rows=1, offset=0, advance=True, early=bool(c.flags & 1)
            )
        if not cfg:
            continue
        link = cfg.get("link", "none")
        if link not in ("replica", "none", "contract", "joint", "carry", "retain", "reuse"):
            continue
        slots = (3, 1, 2, 0, 4) if link == "replica" else (0, 4)
        first = i + cfg.get("length", 1)
        for distance in range(reach):
            j = (first + distance) % len(calls)
            target = calls[j]
            if target.first not in immutable or target.first == c.first:
                continue
            yield k, cfg, slots, distance, target


def issue(sites, at=3, amount=4 * MIB, chunk=8192, warp=0, streams=None, physical=True):
    result = {}
    for pc, cfg, target in sites:
        hint = dict(at=at, pc=target, packet=chunk, bytes=amount, warp=warp, physical=physical)
        if streams is not None:
            hint["streams"] = streams
        result[pc] = dict(cfg, hint=hint)
    return result


def writers(calls, flow, warps=16, group=16, mapping=2, stage=3):
    """Partition four independent streams after a two-way ordered sum."""
    result = {}
    for c in calls:
        pc = str(c.first)
        cfg = flow.get(pc, {})
        if cfg.get("packet") and c.s == 2 and len(c.operands) >= 5 and c.n == 2048:
            result[pc] = dict(cfg, warps=warps, writers=group, mapping=mapping, residual=stage)
    return result


def clusters(m, calls, flow):
    groups = defaultdict(list)
    for pc, cfg, slots, distance, target in gaps(m, calls, flow):
        shape = (target.n, target.s, tuple(target.operands[0].shape))
        key = (slots, distance, shape, bool(flow.get(str(target.first), {}).get("packet")))
        groups[key].append((pc, cfg, target.first))
    return groups


def proposals(m, calls, flow, costs):
    # Spend the first trials on high cost pairs with the most internal issue
    # choices, then keep other source placements and distances in the pool.
    groups = clusters(m, calls, flow)

    def priority(key):
        slots, distance, _, _ = key
        work = sum(costs.get(k, 0) + costs.get(str(dst), 0) for k, _, dst in groups[key])
        return work * len(slots) / (1 + distance)

    for key in sorted(groups, key=priority, reverse=True):
        slots = key[0]
        sites = groups[key]
        for at, mb, chunk in product(slots, (4, 2, 5), (8192, 16384)):
            yield issue(sites, at, mb * MIB, chunk)
    for w in (16, 8, 4, 32):
        for group in (w, 2):
            for mapping in (2, 0, 1):
                plan = writers(calls, flow, w, group, mapping)
                if plan:
                    yield plan
