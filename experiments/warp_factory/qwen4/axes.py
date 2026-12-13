"""Factor independent output positions and ordered FP32 subtrees onto lanes, warps and CTAs."""

from itertools import product
from math import ceil

from . import span


def collective(m, c):
    if len(c.operands) != 3:
        return None
    if c.s == 0 and span.matches(m, c, "norm") and c.grid == 4:
        return "vector"
    if (
        c.s == 1
        and c.n in (256, 260)
        and c.operands[0].shape == (c.n, 8192)
        and span.matches(m, c, "mv", "activate")
    ):
        return "tree"
    return None


def joint(m, calls):
    """The first result remains visible to later readers. Only the local edge is private."""
    if len(calls) != 2:
        return False
    a, d = calls
    return (
        len(a.operands) == 3
        and not a.s
        and span.matches(m, a, "norm")
        and collective(m, d) == "tree"
        and a.operands[2].data_ptr() == d.operands[1].data_ptr()
        and all(x.numel() == 8192 for x in a.operands)
        and all(x in m.weights for x in m.actions["instructions"][d.first]["inputs"])
    )


def layouts(kind):
    if kind == "vector":
        for pack, split, advance in product((2, 1, 4, 8), (1, 2, 4, 8), (True, False)):
            yield dict(link=kind, pack=pack, split=split, advance=advance)
    elif kind == "tree":
        for g, rows, order, keep, gather in product(
            (2, 1, 4), (1, 2, 4), (3, 0, 1, 2), (False, True), (False, True)
        ):
            if g * rows <= 4 and (g > 1 or not (order or keep)):
                yield dict(link=kind, parts=g, warps=g * 8 * rows, order=order, keep=keep, gather=gather)
    elif kind == "pair":
        for publish, width, flip, late, when in product(
            (False, True), (16, 8, 4, 2, 32), (True, False), (True, False), (0, 1, 2)
        ):
            yield dict(
                pair=True,
                publish=publish,
                width=width,
                flip=flip,
                late=late,
                moment=when,
                ahead=7 if publish else 5,
                rank=0 if publish else 2,
                repeat=True,
                rows=0,
            )
    elif kind == "signal":
        for w, mask, early in product((8, 4, 16, 2, 32), range(3, -1, -1), (True, False)):
            yield dict(packet=True, warps=w, residual=mask, early=early)


def emit_axes(model, calls, conf):
    link = conf["link"]
    a = calls[0]
    args = "Args a0,unsigned *sync"
    if link == "pair_rows":
        # Internal only. rank_partition proved exclusive use and derived the port slices.
        w = conf["width"]
        if len(calls) != 3 or w not in (2, 4, 8, 16, 32):
            raise ValueError("Paired rows need complete two-warp teams")
        args = "Args a0,Args act,Args side,unsigned *sync"
        flip, late, publish = (int(bool(conf[k])) for k in ("flip", "late", "publish"))
        encoded = int(bool(conf.get("encoding")))
        body = f"pair_rows<{w},{flip},{late},{publish},{encoded}>(a0,act,side,sync);"
        threads, blocks = 32 * w, ceil(273 / w) + 1024 // w
    elif link == "joint":
        if not joint(model, calls):
            raise ValueError("Missing local reduction edge")
        pack = conf["pack"]
        parts = conf["parts"]
        sync = conf["sync"]
        fold = conf["fold"]
        order = conf["order"]
        interleave = int(bool(conf["interleave"]))
        if (
            pack not in (1, 2, 4)
            or parts not in (1, 2, 4)
            or pack * parts > 4
            or sync not in range(4)
            or fold not in range(3)
            or order not in range(4)
            or any(t.data_ptr() % (2 * pack) for t in a.operands)
            or (sync & 2 and ((pack * parts < 4 and not interleave) or (parts > 1 and order & 1)))
        ):
            raise ValueError("Local readers cross a reduction team or incomplete tiles")
        args = "Args a0,Args a1,unsigned *sync"
        w = 32 // pack
        gather, keep, advance = (int(bool(conf[k])) for k in ("gather", "keep", "advance"))
        step = f",{conf['announce']}" if conf.get("announce") else ""
        body = f"split_dot<{parts},{w},{gather},{order},{keep},{pack},{advance},{sync},{fold},{interleave}{step}>(a1,a0);"
        threads, blocks = 32 * w, calls[1].n // (4 // (pack * parts))
    elif len(calls) != 1 or link != collective(model, a):
        raise ValueError("Invalid reduction ports")
    elif link == "vector":
        p, s = conf["pack"], conf["split"]
        if p not in (1, 2, 4, 8) or s not in (1, 2, 4, 8) or any(t.data_ptr() % (2 * p) for t in a.operands):
            raise ValueError("Invalid aligned vector tile")
        body = f"rms_stripe<{p},{s},{int(bool(conf['advance']))}>(a0);"
        threads, blocks = 256 // p, 4 * s
    else:
        g, w, order = conf["parts"], conf["warps"], conf["order"]
        if (
            g not in (1, 2, 4)
            or w not in range(g * 8, 33, g * 8)
            or a.n % (w // (g * 8))
            or order not in range(4)
        ):
            raise ValueError("Incomplete dot subtree")
        body = f"split_dot<{g},{w},{int(bool(conf['gather']))},{order},{int(bool(conf['keep']))}>(a0);"
        threads, blocks = 32 * w, a.n // (w // (g * 8))
    return f"__global__ void ENTRY({args}){{{body}}}", threads, blocks


def sites(model, calls, existing, sms):
    """Extract tunable cuts from the split program, including cuts under a fused owner."""
    from . import stripe

    found = {k: {} for k in ("tree", "vector", "pair", "signal")}
    for i, c in enumerate(calls):
        pc = str(c.first)
        kind = collective(model, c)
        if kind:
            found[kind][pc] = {}
        if stripe.rank_cut(model, calls[i : i + 6]):
            base = existing.get(pc, {})
            if base.get("link") != "ranks":
                base = next(stripe.placements(True, sms))
            found["pair"][pc] = base
        if existing.get(pc, {}).get("link") == "carry" and i + 1 < len(calls):
            other = str(calls[i + 1].first)
            if existing.get(other, {}).get("packet") and len(calls[i + 1].operands) == 5:
                found["signal"][pc] = (existing[pc], other, existing[other])
    return {k: v for k, v in found.items() if v}


def assign(sites, kind, config):
    if kind == "signal":
        return {
            pc: cfg
            for a, (c, b, p) in sites[kind].items()
            for pc, cfg in ((a, dict(c, signal=True)), (b, {**p, **config}))
        }
    return {pc: {**c, **config} for pc, c in sites[kind].items()}


def combinations(sites):
    """All nonempty subsets of mutually disjoint transforms, largest first."""
    from itertools import combinations

    heads = {k: assign(sites, k, next(layouts(k))) for k in sites}
    for size in range(len(sites), 0, -1):
        for keys in combinations(sites, size):
            yield keys, {pc: v for k in keys for pc, v in heads[k].items()}


def proposals(model, calls, existing, sms):
    from .stripe import dispatch

    domains = sites(model, calls, existing, sms)
    for _, plan in combinations(domains):
        yield "axes", plan
    for kind in domains:
        for cfg in layouts(kind):
            yield kind, assign(domains, kind, cfg)
        if kind == "pair":
            # Hold the reduction layout fixed and vary the ownership of
            # the following grid. Reuse the same queue space as every stripe.
            for publish in (False, True):
                plan = assign(
                    domains,
                    kind,
                    dict(
                        next(layouts(kind)),
                        publish=publish,
                        rank=0 if publish else 2,
                        ahead=7 if publish else 5,
                    ),
                )
                for move in dispatch({}, sms):
                    if move["workers"] <= 512:
                        yield "tickets", {k: dict(v, **move) for k, v in plan.items()}
