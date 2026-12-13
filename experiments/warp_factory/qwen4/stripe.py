"""Tile an independent axis across launches, register files and shared work queues."""

from dataclasses import replace
from itertools import product
from math import ceil

from . import span


def form(model, c):
    """Match an SSA subgraph and its packed ports, independent of its launch geometry."""
    if len(c.operands) != 8 or c.flags & 1:
        return None
    ops = tuple(model.actions["instructions"][p]["op"] for p in c.instructions())
    if ops == ("kv.load", "dot.qk") and not c.s and not c.flags:
        return "reuse"
    if ops == ("softmax.online",) and c.s in (32, 64, 128):
        return "retain"
    return None


def cut(model, calls):
    if (
        len(calls) != 4
        or span.form(model, calls[:2]) != "interleave"
        or span.form(model, calls[2:]) != "local"
    ):
        return False
    a, q, d, out = calls
    if len(a.extra) != 1 or model.readers.get(a.extra[0][1] - 1) != {out.first}:
        return False

    # Issue before the acquire only for independent ports. The source
    # launch itself has a stream fence (checked by span.form).
    def ptr(x):
        return x.data_ptr()

    early = {ptr(t) for t in (*a.operands[6:8], d.operands[0], d.operands[1], d.operands[4])}
    writes = {ptr(t) for t in (a.operands[5], a.operands[8], *q.operands[1:])}
    return (
        not early & writes
        and ptr(a.operands[8]) == ptr(out.operands[2])
        and all(ptr(x) == ptr(y) for x, y in zip(q.operands[1:], d.operands[2:4], strict=True))
    )


def layouts(link, sms, resident=0, width=8):
    if link == "stripe":
        # Place as many rows as will fit in the last partial wave. The
        # compiled occupancy is a ranking hint, never a legality condition.
        room = (-512) % (resident * sms) if resident else 128
        goal = min(16, room * width // 256 * 2)
        rows = sorted(range(17), key=lambda n: (abs(goal - n), n))
        for g, w, m, n in product((8, 4, 16), (2, 1, 4), (0, 1, 2), rows):
            yield dict(link=link, length=4, front=g, warps=w, rows=n, moment=m)
    elif link == "reuse":
        # Horizontal and vertical reuse are independent of the CTA width
        # and of the issue order of the disjoint transpose stream.
        for w, rev, h, t in product((4, 8, 2, 1, 16), (True, False), (2, 4, 8, 1), (2, 1, 4, 8)):
            yield dict(link=link, warps=w, heads=h, rows=t, reverse=rev)
    elif link == "retain":
        for copies, atomic in product((1, 2, 4, 8), (False, True)):
            yield dict(link=link, copies=copies, atomic=atomic)


def dispatch(conf, sms):
    """Reassign the same tiles to persistent grids. Include a static control."""
    base = {k: v for k, v in conf.items() if k not in ("workers", "lanes", "chunk", "prefix")}
    for waves in (3, 2, 1):
        count = waves * sms
        yield dict(base, workers=count)
        for lanes, prefix, chunk in product((8, 1, 16, 4), (1, 0), (1, 2, 4)):
            yield dict(base, workers=count, lanes=lanes, prefix=prefix, chunk=chunk)


def workers(conf, jobs, body):
    """Assign the identical logical jobs directly, cyclically or via last-ticket reset queues."""
    count = conf.get("workers", jobs)
    queues = conf.get("lanes", 0)
    chunk = conf.get("chunk", 1)
    waves = conf.get("prefix", 0)
    if (
        not 1 <= count <= jobs
        or not 0 <= queues <= min(count, 32)
        or chunk not in (1, 2, 4, 8, 16)
        or not 0 <= waves <= 16
    ):
        raise ValueError("Invalid tile dispatch")
    if not queues:
        if chunk != 1 or waves:
            raise ValueError("Missing work queue")
        if count == jobs:
            return "int job=blockIdx.x;" + body, count
        return f"for(int job=blockIdx.x;job<{jobs};job+=gridDim.x){{{body}__syncthreads();}}", count

    pre = min(count * waves, jobs)
    groups = ceil((jobs - pre) / chunk)
    src = f"""
    for(int job=blockIdx.x;job<{pre};job+=gridDim.x){{{body}__syncthreads();}}
    int q=blockIdx.x%{queues}, consumers=({count + queues - 1}-q)/{queues};
    int chunks=({groups + queues - 1}-q)/{queues};
    while(true){{
        int t=claim(sync+q,chunks,consumers);
        if(t>=chunks)break;
        int begin={pre}+(t*{queues}+q)*{chunk};
        for(int job=begin;job<min(begin+{chunk},{jobs});job++){{{body}__syncthreads();}}
    }}
    """
    return src, count


def check_reuse(model, calls, conf, route):
    """Inputs carried across the cut must have finished all their writers."""
    a, q, d, out = calls
    if conf.get("repeat") and not model.readers[q.end - 1] <= set(d.instructions()):
        raise ValueError("Recomputed packets have outside readers")
    stage = conf.get("ahead", 0)
    if stage not in range(8) or (stage & 4 and not conf.get("repeat")):
        raise ValueError("Unavailable scale or residual")
    early = list(out.operands[4:6]) if stage & 1 else []
    if stage & 2:
        early.append(out.operands[1])
    writers = [a.operands[5], a.operands[8], *q.operands[1:]]
    if conf.get("pair") and conf["moment"] < 2:
        early.extend(a.operands[6:8])
    if route:
        if (
            conf["rows"]
            or stage & 2
            or (not conf.get("pair") and conf["moment"] != 2)
            or conf.get("load", -1) < 0
        ):
            raise ValueError("Replicated ranks must wait for side data and probabilities")
        writers.extend(route.operands[1:3])
        if not conf.get("pair"):
            writers.extend(route.operands[6:])
        early.append(route.operands[0])
    for x, y in product(early, writers):
        if x.data_ptr() < y.data_ptr() + y.nbytes and y.data_ptr() < x.data_ptr() + x.nbytes:
            raise ValueError("Read crosses an unfinished writer")


def rank_cut(m, group):
    """The rank lookup is pure. Probability and activation stores still need one owner."""
    if len(group) != 6:
        return False
    p, r, a, q, d, out = group
    if (
        len(p.operands) != 3
        or p.n != 1281
        or len(r.operands) != 7
        or not span.matches(m, p, "mv")
        or not span.matches(m, r, "route", "quant", "shared_act")
        or not cut(m, group[2:])
    ):
        return False
    return all(
        x.data_ptr() == y.data_ptr()
        for x, y in (
            (p.operands[2], r.operands[0]),
            (p.operands[1], r.operands[3]),
            (r.operands[1], a.operands[4]),
            (r.operands[1], d.operands[4]),
            (r.operands[2], out.operands[1]),
            (r.operands[4], a.operands[2]),
            (r.operands[5], a.operands[3]),
            (r.operands[6], a.operands[7]),
        )
    )


def rank_partition(model, group, conf, prepare):
    from . import ready
    from .flow import lower

    publish = conf.get("publish", False)
    if (
        not rank_cut(model, group)
        or conf.get("rank") not in ((0,) if publish else (1, 2))
        or (publish and not conf.get("pair"))
    ):
        raise ValueError("Incompatible rank inputs")
    # Recover the range writing the scores and independent activation
    # packets. Move the other jobs into the next independent tile grid.
    p, r = group[:2]
    parts = list(ready.plan(model, [p, r], dict(warps=conf["width"])))
    first, spec = parts[0]
    if len(parts) != 2 or {c.first for c in first} != {p.first, r.extra[0][0]}:
        raise ValueError("Missing independent packets")
    if conf.get("pair"):
        if conf["rows"] or not model.readers.get(p.end - 1, set()) <= set(r.instructions()):
            raise ValueError("Elided projection rows have other readers")
        convert = next(c for c in first if c.first == r.extra[0][0])
        # The consumer acquires this trigger before forwarding its own.
        edge = 2 if conf.get("handoff") else 0
        if edge:
            p = replace(p, flags=p.flags | edge)
        if conf.get("encoding") and (p.operands[2].nbytes < 2048 or p.operands[2].data_ptr() % 16):
            raise ValueError("No aligned private slot for rank keys")
        side = replace(r, flags=edge, extra=())
        head = lower(model, [p, convert, side], dict(conf, link="pair_rows"), prepare)
        head = replace(head, extra=r.extra + (((r.first, r.end),) if publish else ()))
        return [head, *partition(model, group[2:], conf, prepare, None if publish else side)]
    head = lower(model, first, spec, prepare)
    # One logical output can have several grid slices. Publish each SSA port once.
    head = replace(head, extra=r.extra[:1])
    route = replace(r, extra=r.extra[1:])
    return [head, *partition(model, group[2:], conf, prepare, route)]


def emit_grid(conf):
    from . import traffic

    g, w, n, t = conf["front"], conf["warps"], conf["rows"], conf["moment"]
    if g not in (4, 8, 16) or w not in (1, 2, 4) or n not in range(17) or t not in (0, 1, 2):
        raise ValueError("Invalid cut geometry")
    load, cache, order = (conf.get(k, v) for k, v in (("load", -1), ("cache", 0), ("order", 0)))
    if (
        load not in range(-1, 4)
        or cache not in range(3)
        or order not in range(3)
        or (load < 0 and (cache or order))
    ):
        raise ValueError("Invalid packet issue schedule")
    rank = conf.get("rank", 0)
    copy = int(bool(conf.get("repeat")))
    columns = conf.get("columns", 0)
    encoding = conf.get("encoding", 0)
    gated = int(bool(conf.get("gated")))
    dist = conf.get("distribution", 0)
    consecutive = int(bool(conf.get("consecutive")))
    shuffle = int(bool(conf.get("shuffle")))
    hint = conf.get("prefetch", 0)
    if columns:
        if (
            not conf.get("pair")
            or not copy
            or g != 16
            or n
            or columns not in (1, 2, 4)
            or encoding not in range(3)
            or dist not in range(3)
            or hint not in (0, 4096, 8192, 16384)
            or (gated and (columns != 2 or consecutive))
        ):
            raise ValueError("Incomplete column or rank layout")
    elif encoding or gated or dist or consecutive or shuffle or hint or conf.get("handoff"):
        raise ValueError("Missing column layout")
    args = "Args a0,Args a1,unsigned *sync"
    if conf["link"] == "stripe_back":
        tail = f"{int(conf.get('direct', True))},{n},{t},{copy},{conf.get('ahead', 0)},{int(bool(rank))}"
        tail += f",{encoding},{gated}"
        read = traffic.operand(conf, "back_read")
        if "sharing" in conf:
            from .teams import options

            tail += f",{read},{conf.get('announce', 0)},{options(conf)}"
        elif conf.get("announce"):
            tail += f",{read},{conf['announce']}"
        elif read:
            tail += f",{read}"
        return args, f"reduce_experts<{w},2,1,{tail}>(a0,a1);", 256 * w, 128
    count = 512 + 128 * n // g
    job = f"issue_stripe<{g},{n},{copy},{load},{cache},{order},{rank}>(a0,a1,sync,job);"
    pre = ""
    if columns:
        count = 512 // columns
        read = traffic.operand(conf, "front_read")
        tail = f",{read}" if read else ""
        job = f"column_tiles<{columns},{dist},{gated},{shuffle},{encoding},{consecutive},{rank}{tail}>(a0,job);"
        if hint:
            # Distribute L2 issues independently of ticket ownership.
            blocks = 2097152 // hint
            pre += f'if(!tid) for(int i=blockIdx.x;i<{blocks};i+=gridDim.x) asm volatile("cp.async.bulk.prefetch.L2.global [%0],{hint};"::"l"(a0.get(6)+i*{hint // 2}):"memory");'
        if conf.get("handoff"):
            pre += "wait_in(a0);"
    pre += "start(a1);"
    if rank:
        args = "Args a0,Args a1,Args side,unsigned *sync"
        pre += "a0.p[9]=side.p[0];"
        job = f"""if(job<{count}){{{job}}}
            else if(job=={count}){{if(!warp)run_ordered<{int(bool(encoding))}>(side);}}"""
        count += 1
        if not conf.get("pair"):
            job += f"""else {{
               int i=(job-{count})*blockDim.x+tid;
               side.get(6)[i]=B(b(silu(float(side.get(0)[i+257])))*float(side.get(0)[i+257+512]));
            }}"""
            count += 16 // g
    body, blocks = workers(conf, count, job)
    return args, pre + body, 32 * g, blocks


def emit(model, calls, conf, hint):
    link = conf["link"]
    args = "Args a0,unsigned *sync"
    if link in ("stripe_front", "stripe_back"):
        args, body, threads, blocks = emit_grid(conf)
    elif len(calls) != 1 or link != form(model, calls[0]):
        raise ValueError("Expected one packed stripe")
    elif link == "retain":
        d = conf["copies"]
        if d not in (1, 2, 4, 8):
            raise ValueError("Invalid reduction replication")
        threads, blocks = 256, 16 * d
        body = f"register_norm<{int(bool(conf['atomic']))},{d},{calls[0].s}>(a0);"
    else:
        h, t, w = conf["heads"], conf["rows"], conf["warps"]
        if h not in (1, 2, 4, 8) or t not in (1, 2, 4, 8) or w not in range(1, 33):
            raise ValueError("Invalid Cartesian tile")
        threads = 32 * w
        jobs = ceil((ceil(2051 / t) * (16 // h) + 4112) / w)
        body, blocks = workers(conf, jobs, f"key_tiles<{h},{t},{w},{int(bool(conf['reverse']))}>(a0,job);")
    return f"__global__ void ENTRY({args}){{{hint}{body}}}", threads, blocks


def partition(model, calls, conf, prepare, route=None):
    from .flow import lower

    if not cut(model, calls) or "hint" in conf or (conf.get("pair") and conf["link"] != "ranks"):
        raise ValueError("Live or incompatible cross-cut rows")
    a, q, d, out = calls
    if bool(conf.get("rank")) != bool(route):
        raise ValueError("Incomplete rank assignment")
    check_reuse(model, calls, conf, route)
    ports = d.operands + a.operands[6:8] + (a.operands[5],)
    if conf.get("prefetch"):
        inputs = model.actions["instructions"][a.extra[0][0]]["inputs"]
        if (
            len(inputs) != 1
            or inputs[0] not in model.weights
            or model.weights[inputs[0]].data_ptr() != a.operands[6].data_ptr()
            or a.operands[6].nbytes != 2097152
            or a.operands[6].data_ptr() % 16
        ):
            raise ValueError("Cannot prefetch a mutable or incomplete side operand")
    early = [replace(a, flags=a.flags | 1) if conf.get("handoff") else a, q]
    if route:
        ports += (route.operands[0],)
        early.append(route)
        # The token for the following PDL acquire is still sent by q.
        early[-1] = replace(route, flags=q.flags)
    late = replace(d, operands=ports)
    first = lower(model, early, dict(conf, link="stripe_front"), prepare)
    last = lower(model, [late, out], dict(conf, link="stripe_back"), prepare)
    if prepare is None and conf.get("repeat"):
        # q supplies the trigger argument but its actions now execute at use.
        first = replace(first, extra=tuple(x for x in first.extra if x != (q.first, q.end)))
        last = replace(last, extra=last.extra + ((q.first, q.end),))
    if prepare is None and conf["rows"] < 16:
        # Record the owner of the final SSA publication. Earlier stripes
        # are private to this pair and reach the last CTA through the cut.
        first = replace(first, extra=tuple(r for r in first.extra if r not in a.extra))
        last = replace(last, extra=last.extra + a.extra)
    return [first, last]


def placements(rank, sms):
    """Rank alternatives by per-warp serial work, then the load and lifetime tradeoff.

    Start with a wave that loads each K group once and a fully deferred
    side branch. Also expose smaller groups and changes to one dimension
    at a time, so a combined proposal need not win to seed a neighbor.
    """
    link = "ranks" if rank else "stripe"
    base = dict(
        link=link,
        length=6 if rank else 4,
        front=16,
        warps=4,
        rows=0,
        moment=2 if rank else 0,
        ahead=5 if rank else 7,
        load=3,
        cache=0,
        order=0,
        direct=True,
        repeat=True,
    )
    if rank:
        base.update(rank=2, width=2)
    yield base
    domain = dict(front=(8, 4), warps=(2, 1), order=(2, 1), cache=(2, 1), direct=(False,), load=(0, 1, 2))
    if rank:
        domain.update(rank=(1,), width=(1, 4, 8, 16))
    else:
        domain["moment"] = (1, 2)
    domain["ahead"] = tuple(i for i in range(8) if not rank or not i & 2)
    capacity = max(0, 4 * sms - 512)
    guess = min(16, capacity * 16 // 128)
    if not rank:
        domain["rows"] = sorted(range(1, 17), key=lambda n: abs(guess - n))
    for field, values in domain.items():
        for value in values:
            if value != base[field]:
                yield dict(base, **{field: value})
    # Rotate ownership, gather order and branch size jointly. Keep both
    # direct and staged reductions, plus producer-side materialization.
    for g, w, order, rows, repeat in product(
        (16, 8, 4), (4, 2, 1), (0, 1, 2), (0,) if rank else (0, 4, 8, 16), (True, False)
    ):
        yield dict(
            base,
            front=g,
            warps=w,
            order=order,
            rows=rows,
            repeat=repeat,
            ahead=base["ahead"] if repeat else base["ahead"] & 3,
        )
