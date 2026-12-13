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


def emit(model, calls, conf, hint):
    link = conf["link"]
    args = "Args a0,unsigned *sync"
    if link in ("stripe_front", "stripe_back"):
        args = "Args a0,Args a1,unsigned *sync"
        g, w, n, t = conf["front"], conf["warps"], conf["rows"], conf["moment"]
        if g not in (4, 8, 16) or w not in (1, 2, 4) or n not in range(17) or t not in (0, 1, 2):
            raise ValueError("Invalid cut geometry")
        if link == "stripe_front":
            body, blocks = workers(conf, 512 + 128 * n // g, f"issue_stripe<{g},{n}>(a0,a1,sync,job);")
            body = "start(a1);" + body
            threads = 32 * g
        else:
            threads, blocks = 256 * w, 128
            body = f"reduce_experts<{w},2,1,true,{n},{t}>(a0,a1);"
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


def partition(model, calls, conf, prepare):
    from .flow import lower

    if not cut(model, calls) or "hint" in conf:
        raise ValueError("Live or incompatible cross-cut rows")
    a, q, d, out = calls
    late = replace(d, operands=d.operands + a.operands[6:8])
    first = lower(model, [a, q], dict(conf, link="stripe_front"), prepare)
    last = lower(model, [late, out], dict(conf, link="stripe_back"), prepare)
    if prepare is None and conf["rows"] < 16:
        # Record the owner of the final SSA publication. Earlier stripes
        # are private to this pair and reach the last CTA through the cut.
        first = replace(first, extra=tuple(r for r in first.extra if r not in a.extra))
        last = replace(last, extra=last.extra + a.extra)
    return [first, last]
