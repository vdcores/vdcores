"""Map independent tiles, ordered fold axes and issue frontiers to warp teams.

The adapters recognize the instruction and operand ABI. Legal placements
depend on axis extents and liveness, independently of the imported CTA map.
"""

from dataclasses import replace
from itertools import product
from math import ceil

from .program import STAGES


def matches(m, call, *stages):
    expected = tuple(op for k in stages for op in STAGES[k].split())
    return tuple(m.actions["instructions"][p]["op"] for p in call.instructions()) == expected


def form(m, calls):
    """Recognize supported register/SMEM edges, including a noncontiguous branch."""
    a = calls[0]
    if len(calls) == 1:
        if len(a.operands) == 8 and matches(m, a, "conv"):
            return "history"
        return None
    if len(calls) != 2:
        return None
    b = calls[1]
    if len(a.operands) not in (6, 9) or not b.operands or b.flags & 1:
        return None
    if a.operands[5].data_ptr() != b.operands[0].data_ptr():
        return None
    if (
        len(a.operands) == 6
        and len(b.operands) == 6
        and b.s == 1
        and matches(m, a, "fp8")
        and matches(m, b, "combine", "inject")
    ):
        # Eliding a global intermediate requires exclusive use. The primary
        # output of the first fold is the second fold's input.
        pc = a.end - 1
        if not hasattr(m, "readers"):
            m.readers = {}
            for edge in m.actions["edges"]:
                m.readers.setdefault(edge["producer"], set()).add(edge["consumer"])
        if m.readers.get(pc) == {b.first}:
            return "local"
    if (
        len(a.operands) == 9
        and len(b.operands) == 3
        and not a.flags & 1
        and b.n == 32
        and b.s == 1
        and matches(m, a, "fp8", "mv")
        and matches(m, b, "requant")
    ):
        return "interleave"
    return None


def fold_layouts(terms, contributors, tiles, sms):
    """Factor a nested reduction into ordered lane work, warps and CTA-private tiles."""
    legal = []
    for w in range(1, min(32 // contributors, terms) + 1):
        if terms % w:
            continue
        for j in range(1, 32 // (contributors * w) + 1):
            if tiles % j == 0:
                legal.append((w, j))
    # Rank parallel coverage before balancing accumulation depth and width.
    return sorted(legal, key=lambda p: (-min(sms, tiles // p[1]), max(p[0], terms // p[0]), p))


def layouts(link, sms):
    if link == "local":
        for stage, direct, (w, tiles) in product((2, 1, 0), (True, False), fold_layouts(4, 8, 128, sms)):
            yield dict(link=link, length=2, warps=w, tiles=tiles, stage=stage, direct=direct)
    elif link == "interleave":
        # For each placement, try independent tile order and the narrowest
        # legal publication scope as well as a whole-CTA publication.
        for early, order, w, side in product((False, True), (2, 0, 1), (16, 8, 4), (2, 4, 1, 0, -1)):
            for cta in (False, True) if side <= 0 else (False,):
                yield dict(link=link, length=2, warps=w, side=side, order=order, cta=cta, early=early)
    elif link == "history":
        for early, w, advance, reverse in product(
            (True, False), (8, 4, 2, 16, 1), (True, False), (False, True)
        ):
            if early or not advance:
                yield dict(link=link, warps=w, early=early, advance=advance, reverse=reverse)


def signal(calls, flow):
    """Let the next packet issue during the serial fold.

    Set the requested edges before flow.protect checks all outstanding
    writers, including forwarded triggers from earlier launches.
    """
    for i, c in enumerate(calls):
        layout = flow.get(str(c.first), {})
        if layout.get("link") != "carry" or not layout.get("signal"):
            continue
        if i + 1 == len(calls) or not flow.get(str(calls[i + 1].first), {}).get("packet"):
            raise ValueError("Missing packet consumer")
        nxt = calls[i + 1]
        if (
            len(c.operands) < 5
            or len(nxt.operands) < 2
            or nxt.flags & 1
            or c.flags & 2
            or c.operands[4].data_ptr() != nxt.operands[1].data_ptr()
        ):
            raise ValueError("Mismatched fold to packet edge")
        calls[i] = replace(c, flags=c.flags | 2)
        calls[i + 1] = replace(nxt, flags=nxt.flags | 1)


def connect(m, calls, flow):
    """Insert an issue edge only for an adjacent writer with a trigger.

    protect() already checked the original boundary. The new reader waits
    before forwarding the trigger, preserving that transitive acquire.
    """
    for i, c in enumerate(calls):
        conf = flow.get(str(c.first), {})
        if conf.get("link") not in ("history", "replica") or not conf.get("early"):
            continue
        prev = calls[i - 1]
        if (
            i == 0
            or not flow.get(str(prev.first), {}).get("packet")
            or not matches(m, prev, "mv")
            or prev.n != 12352
            or len(prev.operands) < 3
            or not c.operands
            or prev.operands[2].data_ptr() != c.operands[0].data_ptr()
            or c.flags & 1
        ):
            raise ValueError("Missing independent issue edge")
        calls[i - 1] = replace(prev, flags=prev.flags | 2)
        calls[i] = replace(c, flags=c.flags | 1)


def emit(model, calls, conf, hint):
    link = conf["link"]
    if link != form(model, calls):
        raise ValueError("Incompatible warp operands or live intermediate")
    w = conf["warps"]
    early = int(bool(conf.get("early")))
    args = "Args a0,Args a1,unsigned *sync"
    if link == "local":
        j, stage = conf["tiles"], conf["stage"]
        if (w, j) not in fold_layouts(4, 8, 128, 1) or stage not in (0, 1, 2):
            raise ValueError("Invalid fold geometry")
        body = f"reduce_experts<{w},{stage},{j},{int(bool(conf['direct']))}>(a0,a1);"
        blocks, warps = 128 // j, 8 * j * w
    elif link == "interleave":
        side, order, cta = conf["side"], conf["order"], int(bool(conf["cta"]))
        if (
            w not in (4, 8, 16)
            or side not in (-1, 0, 1, 2, 4)
            or order not in (0, 1, 2)
            or (side > 0 and cta)
        ):
            raise ValueError("Invalid side-stream placement")
        body = f"interleave_tiles<{w},{side},{order},{cta},{early}>(a0,a1,sync);"
        blocks, warps = 512 + (2048 // w if side == -1 else 0), w + max(0, side)
    else:
        if not 1 <= w <= 32 or early != calls[0].flags & 1:
            raise ValueError("Invalid history placement")
        advance, reverse = int(bool(conf["advance"])), int(bool(conf["reverse"]))
        args = "Args a0,unsigned *sync"
        body = f"conv_packets<{w},{early},{advance},{reverse}>(a0);"
        blocks, warps = ceil(65 / w), w
    return f"__global__ void ENTRY({args}){{{hint}{body}}}", warps * 32, blocks
