"""Measured choices for the tile grid, producer cuts and dependent loads."""

from collections import Counter
import json
import math
from pathlib import Path

from llama.inst_dense import DenseSpec, instruction_lists


DEFAULT = Path(__file__).parent / "results/inst-schedule-h100.json"


def signature(program):
    return dict(
        model=program.get("model", {}),
        batch=program["batch"],
        context=program["context"],
        opcodes=dict(Counter(i["op"] for i in program["instructions"])),
    )


def select(program, profile, sm):
    if profile is False:
        return {}
    if profile is None:
        if sm != 90 or not DEFAULT.is_file():
            return {}
        profile = json.loads(DEFAULT.read_text())
    if isinstance(profile, (str, Path)):
        profile = json.loads(Path(profile).read_text())
    matches = [
        r for r in profile["workloads"] if r["signature"] == signature(program) and r["sm"] == sm
    ]
    if len(matches) > 1:
        raise ValueError("Multiple scheduling profiles match the same workload")
    if not matches:
        return {}
    schedule = matches[0]["schedule"]
    supported = {
        "composition",
        "costs",
        "pdl_credit_us",
        "attention",
        "attention_order",
        "projection",
        "dense",
        "lookahead",
        "cluster_dense",
        "fuse_norm",
        "cluster_attention",
        "cluster_attention_us",
        "ready_queue",
        "lane_queue",
        "normalization",
    }
    if unknown := set(schedule) - supported:
        raise ValueError(f"Unknown schedule fields {sorted(unknown)}")
    for key in ("ready_queue", "lane_queue"):
        if key not in schedule:
            continue
        rule = schedule[key]
        residues = rule.get("producer_sm_residues", 0)
        if (
            rule.get("home_bank", "cta") not in ("cta", "sm")
            or not isinstance(residues, int)
            or not 0 <= residues <= rule["banks"]
        ):
            raise ValueError("Invalid SM home bank or producer preference")
        if (
            rule["banks"] not in (1, 2, 4, 8)
            or not isinstance(rule["workers"], int)
            or rule["workers"] < 1
            or not math.isfinite(rule["cost_us"])
            or rule["cost_us"] < 0
        ):
            raise ValueError(f"Invalid {key} bank count, worker grid or cost")
    if "ready_queue" in schedule and schedule["ready_queue"]["cut"] not in ("chunk", "scores"):
        raise ValueError("Unknown attention queue cut")
    for key in ("pdl_credit_us", "costs", "cluster_dense"):
        if any(
            not math.isfinite(v) or (key != "pdl_credit_us" and v < 0)
            for v in schedule.get(key, {}).values()
        ):
            raise ValueError(f"Invalid {key} estimate")
    for rule in schedule.get("fuse_norm", {}).values():
        if (
            not isinstance(rule, dict)
            or set(rule) - {"ranks", "credit_us", "reduction", "delivery"}
            or rule.get("delivery", "shared") not in ("shared", "warp_registers")
            or rule.get("ranks") not in (1, 2, 4, 8, 16)
            or rule.get("reduction", "leader") not in ("leader", "each_warp")
            or not isinstance(rule.get("credit_us"), (int, float))
            or not math.isfinite(rule["credit_us"])
            or rule["credit_us"] < 0
        ):
            raise ValueError(
                "Invalid inline RMS reduction, cluster rank count or fusion credit"
            )
    return schedule


def geometry(m):
    a = m["attrs"]
    return f"{a['rows']}x{a['cols']}" if m["kind"] == "dense" else m["kind"]


def place_dense(macros, schedule):
    """Map independent output tiles and K substeps onto the thread block."""
    settings = schedule.get("dense", {})
    for m in macros:
        if m["kind"] not in ("dense", "dense_reduce", "dense_epilogue"):
            continue
        a = m["attrs"]
        options = {**settings.get("*", {}), **settings.get(f"{a['rows']}x{a['cols']}", {})}
        if not options:
            continue
        if set(options) - {
            "tiles_per_cta",
            "compact_partials",
            "parallel_columns",
            "unroll_k",
            "prefetch",
            "worker_ctas",
            "packet_delivery",
            "release_at",
            "atom",
            "a_stages",
            "a_prefill",
            "a_prefill_at",
            "compute_groups",
            "warp_order",
            "packet_order",
            "preload_warps",
            "preload_issuer",
            "issue_group",
            "b_producer",
            "tile_stripes",
        }:
            raise ValueError("Unknown dense scheduling parameter")
        # A group never exceeds the CTA thread limit or crosses the end of the row grid.
        requested = options.get("tiles_per_cta", 1)
        if requested not in (1, 2, 4, 8):
            raise ValueError("Expected 1, 2, 4 or 8 output tiles per CTA")
        if "tiles_per_cta" in options:
            options["tiles_per_cta"] = max(
                n
                for n in (1, 2, 4, 8)
                if n <= requested and n * a["warps"] <= 32 and a["rows"] % (16 * n) == 0
            )
        if options.get("packet_delivery") == "loader_warp":
            # The archived loader spelling now expands into inspectable producer and consumer actions.
            options.update(packet_delivery="register", a_stages=2)
        a.update(options)
        m["insts"] = instruction_lists(DenseSpec.from_attrs(a))[m["kind"]]


def place_loads(macros, schedule):
    """Move a read-only weight hint onto CTAs upstream of the consuming MMA."""
    rules = schedule.get("lookahead", {})
    writers = {}
    for m in macros:
        if m["kind"] == "dense" and geometry(m) in rules:
            rule = rules[geometry(m)]
            depth, requested, workers = (
                rule.get("distance", 1),
                rule["bytes"],
                rule.get("workers", 0),
            )
            chunk = rule.get("chunk", 16384)
            if min(depth, requested, chunk) < 1 or workers < 0 or chunk % 16 or requested % 16:
                raise ValueError("Invalid prefetch distance, aligned byte extent or worker count")
            prev = m
            for _ in range(depth):
                prev = writers.get(prev["inputs"][0])
                if prev is None:
                    break
            if prev and prev["kind"] == "dense" and rule.get("dense_source", False):
                a = prev["attrs"]
                size = min(requested, m["attrs"]["rows"] * m["attrs"]["cols"] * 3 // 2)
                if a.get("successor_bytes"):
                    raise ValueError("A dense producer currently prefetches one successor operand")
                a.update(successor_bytes=size, successor_chunk=chunk, successor_workers=workers)
                prev["early_loads"] = [dict(op="successor.prefetch.l2", consumer=m["id"],
                                            bytes=size, chunk=chunk, workers=workers)]
                prev["insts"] = instruction_lists(DenseSpec.from_attrs(a))["dense"]
            elif prev and prev["kind"] in ("norm", "attn_chunk", "attn_row", "attn_merge"):
                a = m["attrs"]
                size = min(requested, a["rows"] * a["cols"] * 3 // 2)
                prev.setdefault("early_loads", []).append(
                    dict(
                        op="load.weight.prefetch",
                        consumer=m["id"],
                        bytes=size,
                        chunk=chunk,
                        workers=workers,
                    )
                )
        writers.update((n, m) for n in m["outputs"])
