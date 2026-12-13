"""Explore replicated local edges, packet ownership and issue order across cuts."""

from itertools import product

from . import axes, stripe


def teams():
    """Map a reduction to four subgroups. Prove warp-to-port locality before narrowing a barrier."""
    for pack, parts in product((2, 4, 1), (1, 2, 4)):
        if parts * pack > 4:
            continue
        rows = 4 // (pack * parts)
        for interleave, order in product(
            (True, False) if rows > 1 else (True,), (0, 2, 1, 3) if parts > 1 else (0,)
        ):
            # Each producer owns two consecutive 1024-wide ports.
            consumers = []
            for warp in range(32 // pack):
                slot = warp // rows if interleave else warp % (8 * parts)
                port = slot % 8 if order & 1 else slot // parts
                consumers.append(port // 2)
            local = all(src == w // (8 // pack) for w, src in enumerate(consumers))
            for sync, fold, gather, advance in product(
                range(3 if local else 1, -1, -1), (1, 2, 0), (True, False), (True, False)
            ):
                yield dict(
                    link="joint",
                    length=2,
                    pack=pack,
                    parts=parts,
                    order=order,
                    interleave=interleave,
                    keep=False,
                    sync=sync,
                    fold=fold,
                    gather=gather,
                    advance=advance,
                )


def columns(sms):
    """The same FP8 fragment can consume a lane packet or a replicated vector."""
    seed = dict(next(stripe.placements(True, sms)), **next(axes.layouts("pair")))
    seed.update(columns=1, distribution=0, shuffle=True, handoff=True, width=8, encoding=2, prefetch=16384)
    yield seed
    for n, dist, shuffle in product((2, 4, 1), range(3), (True, False)):
        for adjacent, gate in (
            [(False, False)] + ([(True, False)] if n > 1 else []) + ([(False, True)] if n == 2 else [])
        ):
            yield dict(seed, columns=n, distribution=dist, shuffle=shuffle, consecutive=adjacent, gated=gate)
    # One arrival per published group, one CTA-local broadcast, or private recomputation.
    for rank, encoding, trigger, hint in product(
        (0, 1, 2), (0, 1, 2), (True, False), (0, 4096, 8192, 16384)
    ):
        yield dict(seed, rank=rank, publish=not rank, encoding=encoding, handoff=trigger, prefetch=hint)
    for dispatch in stripe.dispatch({}, sms):
        if dispatch["workers"] <= 512:
            yield dict(seed, **dispatch)


def sites(m, calls):
    return {
        "joint": [str(c.first) for i, c in enumerate(calls) if axes.joint(m, calls[i : i + 2])],
        "columns": [str(c.first) for i, c in enumerate(calls) if stripe.rank_cut(m, calls[i : i + 6])],
    }


def bind(sites, **layouts):
    return {pc: cfg for kind, cfg in layouts.items() for pc in sites[kind]}


def proposals(m, calls, sms, live):
    found = sites(m, calls)
    head = next(teams())
    stream = next(columns(sms))
    # Reserve the first screen for both isolated and interacting changes.
    # Spread ballot reads over the widest legal team at this live length.
    masks = next((n for n in (1, 2, 4, 8, 16) if live <= n * 65536), 16)
    patch = dict(mask_columns=masks) if live > 2051 else {}
    seeds = [
        dict(joint=head, columns=stream),
        dict(columns=stream),
        dict(joint=head),
        dict(columns=dict(stream, handoff=False, prefetch=0)),
        dict(joint=dict(head, sync=0), columns=stream),
        dict(joint=head, columns=dict(stream, distribution=1, prefetch=0)),
        dict(columns=dict(stream, columns=2, gated=True)),
        dict(columns=dict(stream, rank=0, publish=True)),
    ]
    for seed in seeds:
        if plan := bind(found, **seed):
            yield "tile-search", plan, patch
    for kind, space in (("joint", teams()), ("columns", columns(sms))):
        if found[kind]:
            for cfg in space:
                yield kind, dict.fromkeys(found[kind], cfg), {}


def followers(m, calls):
    """Find an adjacent immutable input irrespective of the target launch's ownership."""
    from .replica import contract

    for src, dst in zip(calls, calls[1:], strict=False):
        if not contract(m, src) or not dst.operands:
            continue
        inputs = m.actions["instructions"][dst.first]["inputs"]
        if len(inputs) != 1 or inputs[0] not in getattr(m, "weights", {}):
            continue
        if dst.operands[0].data_ptr() == m.weights[inputs[0]].data_ptr():
            yield str(src.first), dst.first


def issue(
    sites,
    sms,
    *,
    warps=16,
    scope=2,
    transpose=True,
    route="odd",
    chunk=16384,
    late=True,
    warp=0,
    physical=True,
    stage=True,
):
    """Place a hint per CTA, per issuing SM, or on only one parity of SMs."""
    layout = dict(link="contract", fold=2, warps=warps, stage=stage, scope=scope, transpose=transpose)
    if not chunk:
        return dict.fromkeys((pc for pc, _ in sites), layout)
    issuers = sms if route == "sm" else 4096 // warps
    return {
        pc: dict(
            layout,
            hint=dict(
                pc=target,
                packet=chunk,
                issuers=issuers,
                bytes=chunk * issuers,
                warp=warp,
                route=route,
                late=late,
                physical=physical,
            ),
        )
        for pc, target in sites
    }


def issuer_plans(m, calls, sms):
    sites = list(followers(m, calls))
    if not sites:
        return
    for route, chunk in (
        ("odd", 16384),
        ("even", 16384),
        ("sm", 16384),
        ("cta", 8192),
        ("odd", 8192),
        ("cta", 0),
    ):
        yield issue(sites, sms, route=route, chunk=chunk)
    for w in (8, 16, 32):
        for scope in (0, 2, 4, 8):
            for transpose, stage in product((False, True), repeat=2):
                yield issue(sites, sms, warps=w, scope=scope, transpose=transpose, stage=stage)
    for route, chunk, late, warp in product(
        ("odd", "even", "sm", "cta"), (2048, 4096, 8192, 16384, 32768), (False, True), (0, 15)
    ):
        yield issue(sites, sms, route=route, chunk=chunk, late=late, warp=warp)
