"""Lower Qwen4 warp instructions into one stateful CUDA graph."""

import json
from dataclasses import dataclass
from math import ceil

import torch

from . import traffic
from .cuda import Library
from .program import program, tile_dataflow

MAX_CONTEXT = 1 << 20

# Candidate dimensions are independent. A missing field is the split control.
DOMAIN = {
    "index_lanes": (0, 4, 8, 16, 32),
    "index_tiles": (132, 264, 396, 528, 660, 792, 924, 1056, 2112, 4224, 8448),
    "index_rows": (1, 2, 4),
    "index_read": traffic.INDEX,
    "index_threads": tuple(range(64, 513, 64)),
    "mask_pairs": (False, True),
    "mask_vote": (False, True),
    "rank_prefix": (False, True),
    "rank_warp": (False, True),
    "rank_reuse": (False, True),
    "mask_columns": (0, 1, 2, 4, 8, 16),
    "mask_tiles": (0, 1, 2, 4, 8, 16),
    "direct_groups": (0, 1024, 2048, 4096, 8192),
    # Zero uses direct global updates. A positive grid reads completed
    # scores. The CTA variant publishes private counts from the score grid.
    "hist_tiles": (0, 32, 64, 132, 264, 512, "cta"),
    "pv_window": (0, 32, 64, 128),
    "pv_pdl": (False, True),
    "select_cta": (False, True),
    "early_dn": (False, True),
    "early_gate": (False, True),
    "gamma_from_out": (False, True),
    "gamma_from_mix": (False, True),
    "inject_rms": (False, True),
    "mix_local": (False, True),
    "down_warps": (4, 8, 16, 32),
    "up_warps": (4, 8, 16, 32),
    "down_split": (1, 4, 8),
    "out_split": (1, 2),
    "out_warps": (2, 4, 8, 16),
    "projection": (2, 4, 8, 16, 32),
    "vocab": (2, 4, 8, 16, 32),
    "gu": (2, 4, 8, 16),
    "dn": (1, 2, 4),
    "state": (2, 4, 8, 16, 32),
    "scan": (128, 256),
    "splits": (1, 2, 4, 8, 16, 32),
    "preload_state": (False, True),
    "preload_up": (False, True),
    "preload_dn": (False, True),
    "fold_out": (False, True),
    "fold_combine": (False, True),
    "preload_next": (False, True),
    "pack_values": (False, True),
    "dense_values": (False, True),
    "interleave": (False, True),
    "stage_gamma": (False, True),
    "preload_low": (False, True),
    "stage_in": (False, True),
    "stage_out": (False, True),
    "next_route": ("off", "cta", "sm"),
    "shared_first": (False, True),
    "fold_low": (False, True),
    "dispatch": (False, True),
    "score_ctas": (0, 16, 32, 64),
}
DEFAULT = dict(
    next_route="off",
    down_warps=8,
    up_warps=8,
    down_split=1,
    out_split=1,
    out_warps=8,
    projection=8,
    vocab=8,
    gu=4,
    dn=4,
    state=4,
    scan=256,
    splits=1,
)


@dataclass
class Call:
    name: str
    invoke: object
    grid: int
    threads: int
    first: int
    end: int
    flags: int = 0
    extra: tuple = ()
    operands: tuple = ()
    n: int = 0
    s: int = 0
    sparse: bool = False

    def instructions(self):
        for lo, hi in ((self.first, self.end), *self.extra):
            yield from range(lo, hi)


def key_stage(call):
    return call.name.startswith(
        (
            "index4",
            "index8",
            "index16",
            "index32",
        )
    )


def index_stage(call):
    return call.sparse or key_stage(call) or call.name.startswith("select_live") or call.name == "histogram"


def schedule_edges(ir, calls):
    """Check every emitted action and distinguish issue from value readiness."""
    owner = [-1] * len(ir["instructions"])
    for i, c in enumerate(calls):
        if c.flags & 1 and (not i or not calls[i - 1].flags & 2):
            raise ValueError(f"Missing programmatic trigger for {c.name}")
        for pc in c.instructions():
            if owner[pc] >= 0:
                raise ValueError(f"Double placement at {pc}")
            owner[pc] = i
    if -1 in owner:
        raise ValueError(f"Unplaced action {owner.index(-1)}")
    edges = set()
    for edge in ir["edges"]:
        a, b = owner[edge["producer"]], owner[edge["consumer"]]
        if a > b:
            raise ValueError(f"Operand {edge['operand']} is unavailable")
        if a != b:
            edges.add((a, b, "pdl" if a == b - 1 and calls[b].flags & 1 else "cuda"))
    for edge in ir["feedback"]:
        edges.add((owner[edge["producer"]], owner[edge["consumer"]], "replay"))
    return edges


def compile_graph(model, options):
    if "flow" in options:
        from .flow import compose

        return compose(model, {k: v for k, v in options.items() if k != "flow"}, options["flow"])
    overrides = options.get("tile_warps", {})
    options = {k: v for k, v in options.items() if k != "tile_warps"}
    if any(type(n) is not int or not 1 <= n <= 32 for n in overrides.values()):
        raise ValueError("Invalid CTA width")
    used = set()
    if any(key not in DOMAIN or value not in DOMAIN[key] for key, value in options.items()):
        raise ValueError("Unknown schedule option")
    o = DEFAULT | options
    if o["down_warps"] % o["down_split"]:
        raise ValueError("A reduction needs a whole warp team")
    b = model.buf
    result = []
    regions = model.regions

    def add(name, grid, threads, ports, *, flags=0, n=0, s=0, lib=None):
        tensors = [b[p] if isinstance(p, str) else p for p in ports]
        run = (lib or model.lib).bind(name, grid, threads, *tensors, n=n, s=s, flags=flags)
        result.append(
            Call(
                name,
                run,
                grid,
                threads,
                r.first,
                regions[last].end,
                flags,
                operands=tuple(tensors),
                n=n,
                s=s,
            )
        )

    consumed = set()

    def next_gamma(last):
        return o.get("stage_gamma") and regions[last + 1].kind == "norm"

    def rms(ports, inject=0):
        preload = o.get("preload_low") and ports[2] == "normed"
        add(
            "rms_stage" if o.get("stage_gamma") else "rms",
            4,
            256,
            ports,
            s=inject,
            flags=(2 if preload else 0) | int(bool(result and result[-1].flags & 2)),
        )

    def trigger(mix):
        j = mix + 1
        return (
            2
            if (
                o.get("stage_in")
                and j < len(regions)
                and regions[j].kind == "mv"
                and regions[j].writes[0] != "logits"
            )
            else 0
        )

    interleave = o.get("interleave") and o.get("dispatch") and not o.get("shared_first") and o["gu"] >= 4
    i = 0
    while i < len(regions):
        if i in consumed:
            i += 1
            continue
        r = regions[i]
        last = i
        t = r.kind
        nxt = regions[i + 1] if i + 1 < len(regions) else None
        x = r.reads
        y = r.writes
        if t == "embed":
            add(
                t,
                32,
                256,
                ["history", "position", "embedding", "h", "meta", "table", "table_scale", "ngram"],
            )
        elif t == "inject" and o.get("inject_rms") and nxt.kind == "norm" and nxt.reads[0] == y[0]:
            last = i + 1
            rms(["h", nxt.reads[1], nxt.writes[0], "update", "coeff"], 1)
        elif t == "norm":
            rms(x + y)
        elif t == "inject":
            add(t, 32, 256, x)
        elif t == "mv":
            rows, k = b[x[0]].shape
            split = 1
            warps = o["projection"]
            if rows == 248320:
                warps = o["vocab"]
            if k == 2048:
                tile = f"{rows}x{k}"
                used.add(tile)
                warps = overrides.get(tile, warps)
            folded = k == 8192 and nxt.kind == "activate" and o.get("fold_low", False)
            if folded:
                last = i + 1
            if k == 8192:
                split, warps = o["down_split"], o["down_warps"]
            if k == 4096:
                split, warps = o["out_split"], o["out_warps"]
            if k == 256:
                warps = o["up_warps"]
            pdl = k == 256 and o.get("preload_up", False)
            stage_out = (
                k == 4096 and split == 2 and regions[i - 1].kind == "gated_norm" and o.get("stage_out")
            )
            if k == 2048 and o.get("stage_in") and regions[i - 1].kind == "mix" and rows != 248320:
                add("mv2048_stage", ceil(rows / warps), warps * 32, x + y, n=rows, flags=1)
            elif stage_out:
                fused = bool(o.get("fold_out") and nxt.kind == "inject" and nxt.reads[1] == y[0])
                if fused:
                    last = i + 1
                add(
                    "mv4096_stage",
                    rows * 2 // warps,
                    warps * 32,
                    x + y + (["h", "coeff"] if fused else []),
                    n=rows,
                    s=2 if fused else 0,
                    flags=3 if fused and o.get("gamma_from_out") and next_gamma(last) else 1,
                )
            elif k == 4096 and o.get("fold_out") and nxt.kind == "inject" and nxt.reads[1] == y[0]:
                last = i + 1
                add(
                    "mv4096" + ("x2" if split == 2 else ""),
                    ceil(rows * split / warps),
                    warps * 32,
                    x + y + ["h", "coeff"],
                    n=rows,
                    s=2,
                    flags=2 if o.get("gamma_from_out") and next_gamma(last) else 0,
                )
            elif rows == 248320 and (o.get("preload_next") or o["next_route"] != "off"):
                add(
                    "mv2048",
                    ceil(rows / warps),
                    warps * 32,
                    x + y + ["0.attn.down"],
                    n=rows,
                    flags={"off": 8, "cta": 16, "sm": 32}[o["next_route"]],
                )
            elif o.get("mix_local") and nxt.kind == "mix" and nxt.reads[1] == y[0]:
                last = i + 1
                add(
                    "up_mix",
                    rows // warps,
                    32 * warps,
                    x + [nxt.reads[0]] + nxt.writes,
                    flags=int(pdl) | trigger(last),
                )
            else:
                flags = 5 if pdl else (2 if folded and o.get("preload_up") else 0)
                if k == 8192 and o.get("preload_low"):
                    flags |= 5
                add(
                    f"mv{k}" + (f"x{split}" if split > 1 else ""),
                    ceil(rows * split / warps),
                    warps * 32,
                    x + y,
                    n=rows,
                    s=int(folded),
                    flags=flags,
                )
        elif t == "activate":
            rows = b[regions[i - 1].reads[0]].size(0)
            add(t, ceil(rows / 256), 256, ["low"], n=rows, flags=2 if o.get("preload_up") else 0)
        elif t == "mix":
            add(t, 8, 256, x + y, flags=trigger(i))
        elif t == "ple_gate":
            add(t, 4, 256, [x[0], x[1], b["ple_kv"][8192:]] + y)
        elif t == "ple_add":
            add(t, 32, 256, x)
        elif t == "conv":
            add(t, 17, 128, x[:4] + y[:2] + x[4:], flags=2 if o.get("preload_state") else 0)
        elif t == "delta":
            add(
                t,
                4096 // o["state"],
                32 * o["state"],
                x + y[:1],
                flags=int(bool(o.get("preload_state"))) | (2 if o.get("early_gate") else 0),
            )
        elif t == "gated_norm":
            add(
                "gate_stage" if o.get("early_gate") else t,
                8,
                128,
                x + y,
                flags=int(bool(o.get("early_gate")))
                | (2 if o.get("stage_out") and o["out_split"] == 2 else 0),
            )
        elif t == "rope":
            add(t, 18, 256, x[:3] + y[:1] + x[3:])
        elif t == "pool":
            add(t, 5, 128, x + y[:1], n=int(getattr(model, "reverse_index", False)))
        elif t == "group_scores" and o.get("index_lanes"):
            if not hasattr(model, "index_lib"):
                model.index_lib = Library(index=True)
                model.index_lib.resources = model.lib.resources
                # Graphs share this address. Reserve one private record per
                # possible key, rounded up to a complete publication tile.
                size = 1536 + 1024 * ceil(model.capacity / 2048)
                b["index_work"] = torch.zeros(max(9216, size), device="cuda", dtype=torch.int)
            hist = o.get("hist_tiles", 132)
            rows = o.get("index_rows", 1)
            if rows > 1 and not getattr(model, "reverse_index", False):
                raise ValueError("Batched keys require reversed columns")
            suffix = f"x{rows}" if rows > 1 else ""
            if hist == "cta":
                suffix += "local"
            if o.get("index_read", "default") != "default":
                suffix += o["index_read"]
            add(
                f"index{o['index_lanes']}{suffix}",
                o.get("index_tiles", 4224),
                o.get("index_threads", 128),
                x + y + ["index_work"],
                flags=4 if hist else 0,
                n=int(getattr(model, "reverse_index", False)),
                s=o.get("direct_groups", 0),
                lib=model.index_lib,
            )
            if hist and hist != "cta":
                result[-1].end = r.first + 1
                add(
                    "histogram",
                    hist,
                    512,
                    y + ["position", "index_work"],
                    s=o.get("direct_groups", 0),
                    lib=model.index_lib,
                )
                result[-1].first = r.first + 1
        elif t == "select" and o.get("index_lanes"):
            tiles = o.get("mask_tiles", 0)
            pairs = o.get("mask_pairs", False)
            vote = o.get("mask_vote", False)
            if pairs and not tiles:
                raise ValueError("Pair publication needs a positive tile count")
            suffix = ("votes" if pairs else "scan") if vote else ("pairs" if pairs else "")
            add(
                f"select_live{tiles or ''}{suffix}",
                512 // (tiles or 1),
                512,
                x + ["position"] + y + ["index_work"],
                n=o.get("mask_columns", 0),
                flags=(4 if o.get("rank_prefix") else 0)
                | (8 if o.get("rank_warp") else 0)
                | (16 if o.get("rank_reuse") else 0),
                s=o.get("direct_groups", 0),
                lib=model.index_lib,
            )
        elif t == "group_scores":
            groups = b[y[0]].numel()
            add(t, ceil(groups / 4), 128, x + y, n=groups, s=int(getattr(model, "reverse_index", False)))
        elif t == "select" and o.get("select_cta") and model.capacity // 4 <= 8192:
            items = next(w for w in (2, 4, 8, 16) if w * 512 >= model.capacity // 4)
            add(f"compact{items}", 1, 512, x + ["position"] + y)
        elif t == "select":

            def select(stream):
                torch.topk(b["group_scores"], 512, sorted=False, out=(b["top_score"], b["top_id"]))
                b["selected"].copy_(b["top_id"])

            result.append(Call(t, select, 0, 0, r.first, r.end))
        elif t == "scan":
            operands = x[:4] + y + ["partial"] + x[4:]
            count = o["splits"]
            if o.get("score_ctas"):
                grid = 16 * o["score_ctas"]
                if o.get("pack_values"):
                    operands = operands[:6] + [x[4] if len(x) > 4 else "position", "packed_values"]
                    add("scores_pack", grid + 4 * ceil(min(model.capacity, 2051) / 8), 128, operands, n=grid)
                    pv = "packed_values"
                else:
                    add("scores", grid, 128, operands, n=grid)
                    pv = (
                        ("dense_values" if model.capacity <= 2051 else "index_values")
                        if o.get("dense_values")
                        else "values"
                    )
                result[-1].end = r.first + 2
                window = o.get("pv_window", 0) if o.get("pack_values") else 0
                pdl = bool(window and o.get("pv_pdl"))
                if window:
                    pv = f"window{window}"
                add("softmax", 16, 256, operands, s=window, flags=2 if pdl else 0)
                result[-1].first, result[-1].end = r.first + 2, r.first + 3
                add(pv, 128, 32, operands, flags=int(pdl))
                result[-1].first = r.first + 3
            else:
                add(t, count * 16, o["scan"], operands, s=count)
                if count > 1:
                    # dot.pv spans the tile and its final reduction. Attribute
                    # completion to the latter for all outbound edges.
                    result[-1].end -= 1
                    add("fold", 16, 256, ["partial", "raw", "context"], s=count)
                    result[-1].first = r.end - 1
        elif t == "route":
            # Locate the independent shared branch by its input value.
            u = next(
                j
                for j in range(i + 1, len(regions))
                if regions[j].kind == "shared_act" and regions[j].reads == x
            )
            v = next(j for j in range(u + 1, len(regions)) if regions[u].writes[0] in regions[j].reads)
            if o.get("dispatch"):
                if nxt.kind != "quant":
                    raise ValueError("No live quantization input")
                add("dispatch", 9, 128, x + y + nxt.reads + nxt.writes + regions[u].writes)
                result[-1].extra = tuple((regions[j].first, regions[j].end) for j in (i + 1, u))
                consumed.update((i + 1, u))
            else:
                add(t, 1, 32, x + y)
            if o.get("shared_first"):
                for j in (u, v):
                    if j in consumed:
                        continue
                    branch = regions[j]
                    if branch.kind == "shared_act":
                        add("shared_act", 2, 256, branch.reads + branch.writes)
                    else:
                        add(
                            "mv512",
                            2048 // o["projection"],
                            32 * o["projection"],
                            branch.reads + branch.writes,
                            n=2048,
                        )
                    result[-1].first, result[-1].end = branch.first, branch.end
                    consumed.add(j)
        elif t in ("quant", "requant"):
            mid = t == "requant"
            add(
                "quant",
                8 if mid else 4,
                128,
                x + y,
                n=32 if mid else 16,
                s=int(mid),
                flags=2 if mid and (o.get("preload_dn") or o.get("early_dn")) else 0,
            )
        elif t == "fp8":
            role = y[0] if y[0] == "gu" else "dn"
            w = o[role]
            if role == "gu" and interleave:
                add(
                    role + str(w),
                    512 + 2048 // w,
                    32 * w,
                    x + y + regions[v].reads + regions[v].writes,
                    flags=8,
                )
                result[-1].extra = ((regions[v].first, regions[v].end),)
                consumed.add(v)
            elif role == "dn" and o.get("early_dn"):
                add("early_dn" + str(w), 1024, 32 * w, x + y, flags=1)
            else:
                add(
                    role + str(w),
                    512 if role == "gu" else 1024,
                    32 * w,
                    x + y,
                    flags=5 if role == "dn" and o.get("preload_dn") else 0,
                )
        elif t == "shared_act":
            add(t, 2, 256, x + y)
        elif t == "combine":
            if o.get("fold_combine") and nxt.kind == "inject" and nxt.reads[1] == y[0]:
                last = i + 1
                add(
                    t,
                    8,
                    256,
                    x + y + ["h", "coeff"],
                    s=1,
                    flags=2 if o.get("gamma_from_mix") and next_gamma(last) else 0,
                )
            else:
                add(t, 8, 256, x + y)
        elif t == "sample":

            def sample(stream):
                torch.argmax(b["logits"], dim=0, out=b["token"])

            result.append(Call(t, sample, 0, 0, r.first, r.end))
        elif t == "advance":
            add(t, 1, 1, x)
        else:
            raise ValueError(t)
        i = max(last, i) + 1
    if set(overrides) - used - {"640x2048"}:
        raise ValueError("Unknown projection footprint")
    schedule_edges(model.actions, result)
    return result


def buffers(capacity):
    b = {}
    for n, size in dict(
        h=8192,
        normed=8192,
        ngram=2048,
        low=260,
        high=8192,
        x=2048,
        raw=12352,
        query=4096,
        core=4096,
        context=4096,
        update=2048,
        scores=1281,
        prob=9,
        shared_x=512,
        shared_y=2048,
        gu=8192,
        down=16384,
        logits=248320,
        ple_kv=10240,
        ple_k=8192,
        ple_q=8192,
        ple_g=8192,
        ple_n=8192,
    ).items():
        b[n] = torch.empty(size, device="cuda", dtype=torch.bfloat16)
    b["packed_values"] = torch.empty(257, 512, 8, dtype=torch.bfloat16, device="cuda")
    b["coeff"] = b["low"]
    for n, size in dict(qkv=8192, ab=64, input_scale=16, mid_scale=32, partial=32 * 16 * 258).items():
        b[n] = torch.empty(size, device="cuda")
    for n, size in dict(input8=2048, mid8=4096).items():
        b[n] = torch.empty(size, device="cuda", dtype=torch.float8_e4m3fn)
    b["ids"] = torch.empty(8, device="cuda", dtype=torch.int32)
    b["token"] = torch.empty((), device="cuda", dtype=torch.long)
    theta = torch.arange(capacity, device="cuda")[:, None] * (
        10000000.0 ** (-torch.arange(32, device="cuda") / 32)
    )
    b["trig"] = torch.cat((theta.cos(), theta.sin()), 1).bfloat16()
    state = dict(
        position=torch.zeros(2, dtype=torch.int, device="cuda"),
        history=torch.full((capacity + 3,), 248044, dtype=torch.int, device="cuda"),
        ple_ring=torch.zeros(12, 8192, dtype=torch.bfloat16, device="cuda"),
    )
    if capacity > 2051:
        for name, size in dict(raw_index=640, index_q=512).items():
            b[name] = torch.empty(size, dtype=torch.bfloat16, device="cuda")
        b["group_scores"] = torch.empty(capacity // 4, device="cuda")
        b["top_id"] = torch.empty(512, dtype=torch.long, device="cuda")
        b["top_score"] = torch.empty(512, device="cuda")
        b["selected"] = torch.empty(512, dtype=torch.int, device="cuda")
    for i in range(40):
        if i % 4 == 3:
            state[f"{i}.kv"] = torch.zeros(capacity, 1024, dtype=torch.bfloat16, device="cuda")
            if capacity > 2051:
                state[f"{i}.index_cache"] = torch.zeros(
                    4 + capacity // 4, 128, dtype=torch.bfloat16, device="cuda"
                )
        else:
            state[f"{i}.ring"] = torch.zeros(4, 8192, dtype=torch.bfloat16, device="cuda")
            state[f"{i}.state"] = torch.zeros(32, 128, 128, device="cuda")
    return b | state, state


class Decoder:
    def __init__(self, w, capacity=2048, *, reverse_index=True):
        self.reverse_index = reverse_index
        if not 1 <= capacity <= MAX_CONTEXT:
            raise ValueError("Expected 1 to 1048576 text positions")
        self.ir, self.regions = program(capacity > 2051)
        self.actions = tile_dataflow(self.ir, self.regions)
        self.regions_by_pc = {r.first: r for r in self.regions}
        self.lib = Library()
        self.capacity = capacity
        self.buf, self.state = buffers(capacity)
        self.weights = w
        self.buf.update(w)
        self.graph = None
        self.schedule = ()
        self.stream = torch.cuda.Stream()

    def reset(self, ids):
        if not 0 < len(ids) <= self.capacity or not all(0 <= i < 248320 for i in ids):
            raise ValueError("Invalid text prefix")
        for k, t in self.state.items():
            if k.endswith(".kv"):
                continue
            # Completed index rows, like KV rows, are append-only. The
            # four raw keys in the ring are the only mutable prefix.
            if k.endswith(".index_cache"):
                t[:4].zero_()
                continue
            if k == "history":
                t.fill_(248044)
            else:
                t.zero_()
        self.state["history"][2 : 2 + len(ids)] = torch.tensor(ids, device="cuda", dtype=torch.int)
        self.state["position"][1] = len(ids)
        self.pos = 0

    def capture(self, options, *, _dense=False):
        calls = compile_graph(self, options)
        if _dense:
            # key_at uses identity indices through length 2051. Maintain
            # pool and KV writes for later runs but remove dead selection.
            calls = [c for c in calls if not index_stage(c)]
        self.reset([42])
        stream = self.stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for c in calls:
                c.invoke(stream.cuda_stream)
        stream.synchronize()
        self.reset([42])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for c in calls:
                c.invoke(stream.cuda_stream)
        self.graph = graph
        self.schedule = ()
        return graph

    def install(self, policy):
        """Capture once per unique body. The cursor stays on the device."""
        graphs = {}
        installed = []
        if any(options.get("flow") for _, options in policy):
            from .flow import build, compose

            programs = set()
            for _, options in policy:
                if options.get("flow"):
                    compose(
                        self, {k: v for k, v in options.items() if k != "flow"}, options["flow"], programs
                    )
            build(programs)
        for i, (cut, options) in enumerate(policy):
            if cut < 0 or (installed and installed[-1][0] >= cut):
                raise ValueError("Unordered cuts")
            upper = policy[i + 1][0] if i + 1 < len(policy) else self.capacity
            dense = bool(options.get("index_lanes") and upper <= 2051)
            key = json.dumps((options, dense), sort_keys=True)
            if key not in graphs:
                graphs[key] = self.capture(options, _dense=dense)
            installed.append((cut, graphs[key]))
        if not installed or installed[0][0] != 0:
            raise ValueError("Policy must start at zero")
        self.schedule = tuple(reversed(installed))
        return self.schedule

    def run(self, steps):
        if self.graph is None or steps < 0 or self.pos + steps > self.capacity:
            raise ValueError("Invalid replay")
        p = self.pos
        for pos in range(p, p + steps):
            if self.schedule:
                for cut, graph in self.schedule:
                    if pos >= cut:
                        self.graph = graph
                        break
            self.graph.replay()
        self.pos += steps
        return self.buf["history"][3 + p : 3 + self.pos]
