"""Lower validated lane-register instructions into a shape-specialized CUDA projection."""

import ctypes
import fcntl
import hashlib
import json
import os
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

if __package__:
    from . import inst_bulk_ring as bulk_ring, inst_warpgroup as warpgroup
    from . import inst_warp_order as ordering, inst_progress as progress
else:
    import inst_bulk_ring as bulk_ring
    import inst_warpgroup as warpgroup
    import inst_warp_order as ordering
    import inst_progress as progress

HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class DenseSpec:
    rows: int
    cols: int
    batch: int
    role: str = "projection"
    warps: int = 8
    depth: int = 8
    splits: int = 1
    input_fragments: bool = False
    output_fragments: bool = False
    residual: bool = False
    acquire: bool = False
    defer_collect: bool = False
    order: str = "preload"
    weight_layout: str = "row"
    materialize: str = "none"
    argmax_pairs: bool = False
    argmax_width: int = 0
    trigger: bool = False
    release_at: str = field(default="entry", kw_only=True)
    reduce_trigger: bool = False
    reduce_acquire: bool = False
    epilogue_trigger: bool = False
    epilogue_acquire: bool = False
    tiles_per_cta: int = 1
    compact_partials: bool = False
    parallel_columns: bool = False
    norm_ranks: int = 0
    norm_delivery: str = field(default="shared", kw_only=True)
    norm_eps: float = 1e-5
    norm_round: bool = False
    norm_reduction: str = "leader"
    unroll_k: bool = False
    prefetch: str = "l2"
    cluster_reduce: bool = False
    worker_ctas: int = 0
    packet_delivery: str = "register"
    tile_stripes: int = 1
    atom: str = "mma"
    a_stages: int = 0
    a_prefill: int = 0
    preload_warps: int = 0
    preload_issuer: int = 0
    b_producer: str = "cooperative"
    warp_order: ordering.WarpOrder | None = field(default=None, kw_only=True, repr=False)
    packet_order: str | None = field(default=None, kw_only=True, repr=False)
    compute_groups: int | None = field(default=None, kw_only=True)
    a_prefill_at: str = field(default="entry", kw_only=True)
    issue_group: int = 4
    successor_bytes: int = 0
    successor_chunk: int = 16384
    successor_workers: int = 0
    residency: str = field(default="cuda", kw_only=True)
    hint_route: str = field(default="cta", kw_only=True)
    hint_warp: int = field(default=0, kw_only=True)
    hint_phase: str = field(default="entry", kw_only=True)
    hint_tail: bool = field(default=False, kw_only=True)

    def __post_init__(self):
        if self.residency not in (
            "cuda",
            "resident",
            "ranked",
            "resident_shared",
            "ranked_shared",
            "claim",
            "claim_id",
        ):
            raise ValueError("Unknown SM placement")
        if self.residency != "cuda" and (
            self.splits != 1
            or self.tiles_per_cta != 1
            or self.atom != "mma"
            or self.packet_delivery != "register"
            or self.norm_ranks > 1
            or self.worker_ctas <= 0
            or self.a_stages
            or self.preload_warps
            or self.argmax_pairs
            or self.prefetch not in ("l2", "none")
            or self.release_at != "entry"
        ):
            raise ValueError("SM workers require independent complete MMA tiles")
        retirement = "before_reduce" if self.residency == "cuda" else "worker_tail"
        if self.hint_phase not in ("entry", retirement) or not 0 <= self.hint_warp < self.warps:
            raise ValueError("Invalid prefetch placement")
        if (
            self.successor_bytes < 0
            or self.successor_bytes % 16
            or not 0 < self.successor_chunk <= 0x7FFFFFF0
            or self.successor_chunk % 16
            or self.successor_workers < 0
            or self.successor_bytes
            and self.worker_ctas
            and self.residency == "cuda"
        ):
            raise ValueError(
                "Successor packet prefetch needs aligned bytes and a static grid"
            )
        if self.warps not in (2, 4, 8, 16, 32) or self.depth not in (4, 8, 12, 16):
            raise ValueError("Invalid warp count or packet lookahead")
        if self.compute_groups is not None and (
            self.atom != "wgmma_rs" or type(self.compute_groups) is not int
            or self.compute_groups not in (1, 2, 4, 8) or self.warps % self.compute_groups
        ):
            raise ValueError("WGMMA compute groups must evenly divide the packed K stripes")
        if self.a_prefill_at not in ("entry", "after_acquire", "input_ready"):
            raise ValueError("Unknown weight preload issue point")
        if self.a_prefill_at != "entry" and not (self.a_prefill or self.preload_warps):
            if (self.atom != "mma" or self.a_stages or self.packet_delivery != "register"
                    or self.prefetch not in ("l2", "l2_full", "bulk_cta", "bulk_warp")):
                raise ValueError("This weight delivery cannot move across activation readiness")
        if self.splits < 1:
            raise ValueError("Need at least one K partition")
        if self.release_at not in (
            "entry",
            "input_ready",
            "first_packet",
            "before_reduce",
        ):
            raise ValueError("Unknown outgoing PDL release point")
        if self.a_prefill and not 0 < self.a_prefill <= min(
            self.a_stages, self.work_packets // self.splits
        ):
            raise ValueError(
                "The TMA prologue must fit available full packets and empty ring slots"
            )
        if self.preload_issuer and (
            not self.preload_warps or not 0 <= self.preload_issuer < self.warps
        ):
            raise ValueError("TMA issuer must belong to the compute CTA")
        order_scratch = (4 if self.atom == "wgmma_rs" else 1) * self.k_groups * 128 if self.warp_order else 0
        if self.preload_warps:
            used = (
                self.preload_warps * 1536
                + self.warps * 512
                + (self.cols * 2 + 128 if self.norm_ranks else 0)
                + (512 if self.cluster_reduce else 0)
            )
            if (
                not 0 < self.preload_warps <= self.warps
                or used + order_scratch + 256 > 49152
                or self.atom != "mma"
                or self.a_stages
                or self.worker_ctas
                or self.norm_ranks > 1
                or self.tiles_per_cta != 1
                or self.packet_delivery != "register"
                or self.prefetch != "l2"
            ):
                raise ValueError(
                    "Cooperative TMA preload requires a first-packet slice that fits local shared memory"
                )
        if self.packet_order is not None and (
            self.packet_order not in progress.ADMISSION_POLICIES
            or self.a_stages != 2 or self.a_prefill or self.atom != "mma"
            or self.work_packets // self.splits < 2
        ):
            raise ValueError("Packet admission requires a two-slot MMA ring with at least two loop packets")
        if self.a_stages:
            tiles = 4 if self.atom == "wgmma_rs" else 1
            shared_bytes = (
                tiles * self.a_stages * (self.k_groups * 1536 + 16)
                + tiles * self.k_groups * 32 * 16
                + (self.cols * 2 + 128 if self.norm_ranks else 0)
            )
            if tiles == 4:
                shared_bytes += (
                    self.cols * 2 + 112 if self.batch == 1 else self.cols * 16
                )
            if (
                self.a_stages not in (1, 2)
                or shared_bytes + order_scratch + 256 > 49152
                or self.depth != 4
                or self.k_groups * tiles >= 32
                or self.tiles_per_cta != 1
                or self.worker_ctas
                or self.norm_ranks > 1
                or self.cluster_reduce
                or self.packet_delivery != "register"
                or self.b_producer != "cooperative"
                or self.prefetch != "l2"
            ):
                raise ValueError(
                    "Bulk packet ring requires full four-step stages, an independent load warp and sufficient CTA shared memory"
                )
        if self.atom not in ("mma", "wgmma_rs"):
            raise ValueError("Unknown contraction atom")
        if self.b_producer not in ("cooperative", "loader_warp", "loader_pair"):
            raise ValueError("Unknown activation producer")
        if self.atom == "wgmma_rs":
            if (
                self.rows % 64
                or self.k_groups * 4 + self.loader_warps > 32
                or self.issue_group not in (1, 2, 4, 8)
                or self.depth % self.issue_group
                or self.work_packets % (self.splits * (self.depth // 4))
                or (self.cluster_reduce and self.loader_warps)
                or self.norm_ranks > 1
                or self.worker_ctas
                or self.tiles_per_cta != 1
                or self.packet_delivery != "register"
                or self.prefetch != "l2"
                or (self.batch > 1 and self.cols > 2048)
            ):
                raise ValueError(
                    "GMMA needs full 64-row tiles, complete issue groups, and a legal producer/consumer CTA"
                )
        elif self.b_producer != "cooperative" or self.issue_group != 4:
            raise ValueError(
                "Activation producer placement and GMMA issue grouping require a warpgroup atom"
            )
        if self.norm_delivery not in ("shared", "warp_registers"):
            raise ValueError("Unknown normalized row placement")
        if self.norm_delivery == "warp_registers" and (
            self.norm_ranks != 1
            or self.atom != "mma"
            or self.norm_reduction != "each_warp"
            or self.packet_delivery != "register"
            or self.a_stages
        ):
            raise ValueError("Register normalization requires local MMA and a per-warp scale")
        if self.norm_reduction not in ("leader", "each_warp"):
            raise ValueError("Unknown inline normalization reduction")
        if self.norm_ranks and (
            self.norm_ranks not in (1, 2, 4, 8, 16)
            or self.batch != 1
            or (self.splits != 1 and not (self.cluster_reduce and self.norm_ranks == 1))
            or self.input_fragments
            or self.residual
            or self.cols > 8192
            or self.rows // 16 % self.norm_ranks
            or (self.worker_ctas and self.residency == "cuda")
            or (self.tiles_per_cta != 1 and (self.norm_ranks > 1 or self.norm_delivery != "shared"))
            or self.packet_delivery != "register"
        ):
            raise ValueError(
                "Inline normalization needs complete unsplit row tiles and a private producer"
            )
        if self.packet_delivery not in ("register", "loader_warp"):
            raise ValueError("Unknown weight packet transport")
        if self.packet_delivery == "loader_warp" and (
            self.warps > 8
            or self.depth != 4
            or self.worker_ctas
            or self.tiles_per_cta != 1
            or self.cluster_reduce
            or self.prefetch != "l2"
        ):
            raise ValueError(
                "The two-slot loader supports one tile and up to eight compute warps per CTA with four K steps"
            )
        if self.worker_ctas < 0 or self.worker_ctas and self.cluster_reduce:
            raise ValueError("Persistent CTA workers require independent tile groups")
        if self.cluster_reduce and (
            not 2 <= self.splits <= 8
            or self.defer_collect
            or self.reduce_acquire
            or self.reduce_trigger
            or self.materialize != "none"
        ):
            raise ValueError(
                "Cluster retirement requires two through eight local K splits"
            )
        if (
            self.tiles_per_cta not in (1, 2, 4, 8)
            or self.tiles_per_cta * self.warps > 32
            or self.rows % (16 * self.tiles_per_cta)
        ):
            raise ValueError("Output tiles must fit the CTA and evenly cover the grid")
        if (self.compact_partials or self.parallel_columns) and self.batch != 1:
            raise ValueError("Compact partials require a single live MMA column")
        if self.prefetch not in (
            "l2",
            "l2_full",
            "register",
            "register_all",
            "decoded_all",
            "none",
            "bulk_cta",
            "bulk_warp",
        ):
            raise ValueError("Unknown weight delivery schedule")
        if self.role not in (
            "projection",
            "gate_up",
            "qkv",
            "out",
            "gateup",
            "down",
            "head",
        ):
            raise ValueError(f"Unsupported dense role {self.role}")
        if (
            self.rows <= 0
            or self.rows % 16
            or self.cols <= 0
            or self.cols % (64 * self.warps)
        ):
            raise ValueError("Matrix shape does not cover complete packet tiles")
        if self.gated and self.output_fragments and self.rows % 32:
            raise ValueError(
                "Packed Gate output requires complete 16-feature activation fragments"
            )
        if not 1 <= self.batch <= 8 or not 1 <= self.splits <= self.work_packets:
            raise ValueError("Invalid active batch or K partition count")
        if self.tile_stripes not in (1, 2, 4, 8, 16, 32):
            raise ValueError("Output tile stripes must be a power of two up to 32")
        if self.prefetch in ("register_all", "decoded_all") and (
            self.packets % self.splits or self.packets // self.splits > 8
        ):
            raise ValueError("Full register preload requires at most eight equal-sized packets per warp")
        if self.gated and self.residual or self.defer_collect and self.splits == 1:
            raise ValueError("Invalid gated residual or deferred unsplit collector")
        if (self.reduce_trigger or self.reduce_acquire) and self.splits == 1:
            raise ValueError("PDL collector flag requires global K partials")
        if (
            self.epilogue_trigger or self.epilogue_acquire
        ) and self.materialize != "rounded":
            raise ValueError(
                "PDL epilogue flag requires materialized rounded registers"
            )
        if self.argmax_pairs and (
            self.gated or self.splits != 1 or self.materialize != "none"
        ):
            raise ValueError("Register argmax requires retiring projection rows")
        if (
            not 0 <= self.argmax_width <= self.rows
            or self.argmax_width
            and not self.argmax_pairs
        ):
            raise ValueError("Invalid logical argmax width")
        if self.materialize not in ("none", "rounded"):
            raise ValueError("Unknown dense materialization")
        if self.weight_layout not in ("row", "k-major", "tile8", "tile16"):
            raise ValueError("Unknown packet weight layout")
        if self.rows // 16 % self.tile_group:
            raise ValueError("Output tile group does not divide the matrix")
        if self.order not in ("preload", "packet_first", "stream"):
            raise ValueError("Unknown instruction order")

    @property
    def k_groups(self):
        return self.warps if self.compute_groups is None else self.compute_groups

    @property
    def work_packets(self):
        return self.packets * (self.warps // self.k_groups)

    @property
    def norm_warps(self):
        available = min(self.warps, 4 * self.k_groups) if self.atom == "wgmma_rs" else self.warps
        return min(available, (self.cols + 255) // 256)

    @property
    def loader_warps(self):
        return {"cooperative": 0, "loader_warp": 1, "loader_pair": 2}[self.b_producer]

    @property
    def global_partials(self):
        return self.splits > 1 and not self.cluster_reduce

    @property
    def tile_group(self):
        return {"row": 1, "k-major": self.rows // 16, "tile8": 8, "tile16": 16}[
            self.weight_layout
        ]

    @property
    def gated(self):
        return self.role in ("gate_up", "gateup")

    @property
    def packets(self):
        return self.cols // (64 * self.warps)

    @classmethod
    def from_attrs(cls, a):
        def fragments(key):
            value = a.get(key, "row")
            if value not in ("row", "mma-B"):
                raise ValueError(f"Unknown {key}: {value}")
            return value == "mma-B"

        return cls(
            rows=a["rows"],
            cols=a["cols"],
            batch=a["batch"],
            role=a["role"],
            warps=a.get("warps", 8),
            depth=a.get("depth", a.get("stages", 8)),
            splits=a.get("splits", 1),
            input_fragments=fragments("in_layout"),
            output_fragments=fragments("out_layout"),
            residual=a.get("residual", False),
            acquire=a.get("acquire", False),
            defer_collect=a.get("defer_collect", False),
            order=a.get("order", "preload"),
            weight_layout=a.get("weight_layout", "row"),
            materialize=a.get("materialize", "none"),
            argmax_pairs=a.get("argmax_pairs", False),
            argmax_width=a.get("argmax_width", 0),
            trigger=a.get("trigger", False),
            release_at=a.get("release_at", "entry"),
            reduce_trigger=a.get("reduce_trigger", False),
            reduce_acquire=a.get("reduce_acquire", False),
            epilogue_trigger=a.get("epilogue_trigger", False),
            epilogue_acquire=a.get("epilogue_acquire", False),
            tiles_per_cta=a.get("tiles_per_cta", 1),
            norm_reduction=a.get("norm_reduction", "leader"),
            norm_delivery=a.get("norm_delivery", "shared"),
            norm_ranks=a.get("norm_ranks", 0),
            norm_eps=a.get("norm_eps", 1e-5),
            norm_round=a.get("norm_round", False),
            parallel_columns=a.get("parallel_columns", False),
            compact_partials=a.get("compact_partials", False),
            unroll_k=a.get("unroll_k", False),
            prefetch=a.get("prefetch", "l2"),
            cluster_reduce=a.get("cluster_reduce", False),
            worker_ctas=a.get("worker_ctas", 0),
            residency=a.get("residency", "cuda"),
            hint_route=a.get("hint_route", "cta"),
            hint_warp=a.get("hint_warp", 0),
            hint_phase=a.get("hint_phase", "entry"),
            hint_tail=a.get("hint_tail", False),
            packet_delivery=a.get("packet_delivery", "register"),
            successor_bytes=a.get("successor_bytes", 0),
            successor_chunk=a.get("successor_chunk", 16384),
            successor_workers=a.get("successor_workers", 0),
            preload_issuer=a.get("preload_issuer", 0),
            preload_warps=a.get("preload_warps", 0),
            a_prefill=a.get("a_prefill", 0),
            a_stages=a.get("a_stages", 0),
            atom=a.get("atom", "mma"),
            b_producer=a.get("b_producer", "cooperative"),
            packet_order=a.get("packet_order"),
            warp_order=ordering.WarpOrder.parse(a.get("warp_order")),
            compute_groups=a.get("compute_groups"),
            a_prefill_at=a.get("a_prefill_at", "entry"),
            issue_group=a.get("issue_group", 4),
            tile_stripes=a.get("tile_stripes", 1),
        )


def prepare_weight(weight, spec):
    """Permute complete lossless packets offline; sparse repairs keep their original lane IDs."""
    if getattr(weight, "inst_layout", "row") != "row":
        raise ValueError("Expected output-tile-major source packet")
    from packed_packet import PacketWeight

    if weight.kw != spec.warps:
        # A wider CTA consumes different K substeps. Copy complete low-byte/tag
        # pairs; sparse raw addresses remain attached to the original MMA lane.
        if spec.warps % weight.kw or spec.warps < weight.kw:
            raise ValueError("Source K warp count does not divide destination")
        import torch

        scale = spec.warps // weight.kw
        shape = spec.rows // 16, spec.packets, spec.warps, 3, 32, 4
        dest = torch.empty(
            shape, dtype=weight.packets.dtype, device=weight.packets.device
        )
        for j in range(4):
            for rank in range(scale):
                seq = j * scale + rank
                group, source_step = divmod(seq, 4)
                src = weight.packets[:, group::scale]
                sub = dest[:, :, rank * weight.kw : (rank + 1) * weight.kw]
                sub[:, :, :, j // 2, :, 2 * (j % 2) : 2 * (j % 2) + 2] = src[
                    :,
                    :,
                    :,
                    source_step // 2,
                    :,
                    2 * (source_step % 2) : 2 * (source_step % 2) + 2,
                ]
                sub[:, :, :, 2, :, j] = src[:, :, :, 2, :, source_step]
        weight = PacketWeight(dest, weight.fallback, spec.warps)
    if spec.weight_layout == "row":
        return weight

    width = spec.tile_group
    data = weight.packets.view(
        spec.rows // (16 * width), width, spec.packets, spec.warps, 3, 32, 4
    )
    physical = data.transpose(1, 2).contiguous()
    result = PacketWeight(physical, weight.fallback, weight.kw)
    result.inst_layout = spec.weight_layout
    return result


def instruction(op, inputs=(), outputs=(), **attrs):
    return {"op": op, "inputs": list(inputs), "outputs": list(outputs), "attrs": attrs}


def _epilogue(spec, acc):
    seq = [instruction("bf16.round", [acc], ["rounded"])]
    value = "rounded"
    if spec.gated:
        seq += [
            instruction("silu", [value], ["activated"]),
            instruction("gate.multiply", ["activated", value], ["gated"]),
        ]
        value = "gated"
    elif spec.residual:
        seq.append(instruction("residual.add", [value, "residual"], ["summed"]))
        value = "summed"
    seq.append(instruction("output.store", [value], ["output"]))
    if spec.argmax_pairs:
        seq.extend(
            [
                instruction("argmax.load_pair", [value], ["local_pairs"]),
                instruction("argmax.warp_max", ["local_pairs"], ["row_pairs"]),
                instruction("argmax.cta_max", ["row_pairs"], ["pairs"]),
            ]
        )
    return seq


def instruction_lists(spec_or_attrs):
    """Return reusable local-SSA schedules. Their external operands are bound by the graph."""
    s = (
        spec_or_attrs
        if isinstance(spec_or_attrs, DenseSpec)
        else DenseSpec.from_attrs(spec_or_attrs)
    )
    seq = [instruction("accumulator.zero", outputs=["initial"])]
    ready = "activation"
    if s.acquire:
        seq += [
            instruction("load.weight.prefetch", ["weight"], ["prefetched"]),
            instruction("pdl.acquire", ["activation", "prefetched"], ["ready"]),
        ]
        ready = "ready"
    if s.norm_ranks:
        seq.extend(
            [
                instruction("norm_load", [ready], ["xv"]),
                instruction("norm_sumsq", ["xv"], ["ss"]),
                instruction("norm_reduce", ["ss"], ["inv"]),
                instruction("norm_apply", ["xv", "gamma", "inv"], ["smrow"]),
                instruction(
                    "cluster.broadcast" if s.norm_ranks > 1 else "cta.broadcast",
                    ["smrow"],
                    ["normalized"],
                ),
            ]
        )
        ready = "normalized"
    seq.append(instruction("loop.k.begin", ["initial"], ["iter", "acc0"]))
    loads, decodes, acts, mmas = [], [], [], []
    for j in range(s.depth):
        packet = j // 4
        if j % 4 == 0:
            loads.append(
                instruction(
                    "load.weight.packet",
                    ["weight", "iter"],
                    [f"p{packet}"],
                    packet=packet,
                )
            )
        decodes.append(
            instruction(
                "decode.weight.fragment", [f"p{packet}", "weight"], [f"a{j}"], step=j
            )
        )
        acts.append(
            instruction("load.activation.fragment", [ready, "iter"], [f"b{j}"], step=j)
        )
        mmas.append(
            instruction(
                "mma.m16n8k16", [f"acc{j}", f"a{j}", f"b{j}"], [f"acc{j + 1}"], step=j
            )
        )
    if s.order == "packet_first":
        seq += loads + acts
        for j in range(s.depth):
            seq += [decodes[j], mmas[j]]
    else:
        for j in range(s.depth):
            if j % 4 == 0:
                seq.append(loads[j // 4])
            seq += [decodes[j], acts[j]]
            if s.order == "stream":
                seq.append(mmas[j])
        if s.order == "preload":
            seq += mmas
    seq += [
        instruction("loop.k.end", [f"acc{s.depth}"], ["loop_sum"]),
        instruction("partial.publish", ["loop_sum"], ["shared"]),
        instruction("cta.sync", ["shared"], ["joined"]),
        instruction("partial.reduce.warps", ["loop_sum", "joined"], ["reduced"]),
    ]
    if s.splits == 1:
        seq += _epilogue(s, "reduced")
        collect = []
    else:
        seq.append(instruction("partial.store", ["reduced"], ["partials"]))
        collect = [
            instruction("partial.load", ["partials"], [f"part{i}"], split=i)
            for i in range(s.splits)
        ]
        acc = "part0"
        for i in range(1, s.splits):
            collect.append(instruction("partial.sum", [acc, f"part{i}"], [f"sum{i}"]))
            acc = f"sum{i}"
        collect += _epilogue(s, acc)
    if s.cluster_reduce:
        seq[-1:] = [
            instruction("cluster.publish", ["reduced"], ["local_partial"]),
            instruction("cluster.arrive", ["local_partial"], ["all_partials"]),
        ]
        for op in collect:
            if op["op"] == "partial.load":
                seq.append(
                    instruction(
                        "cluster.read", ["all_partials"], op["outputs"], **op["attrs"]
                    )
                )
            elif op["op"] == "bf16.round":
                seq.append(
                    instruction("cluster.release", op["inputs"], ["retired_sum"])
                )
                seq.append(instruction("bf16.round", ["retired_sum"], op["outputs"]))
            else:
                seq.append(op)
        collect=[]
    lists = {"dense": seq, "dense_reduce": collect}
    if s.materialize == "rounded":
        producer = collect if s.splits > 1 else seq
        boundary = next(
            j + 1 for j, i in enumerate(producer) if i["op"] == "bf16.round"
        )
        post = producer[boundary:]
        producer[boundary:] = [
            instruction("rounded.store", ["rounded"], ["rounded_tiles"])
        ]
        lists["dense_epilogue"] = [
            instruction("rounded.load", ["rounded_tiles"], ["rounded"]),
            *post,
        ]
    for name, early, wait, incoming in (
        ("dense", s.trigger, False, ""),
        ("dense_reduce", s.reduce_trigger, s.reduce_acquire, "partials"),
        ("dense_epilogue", s.epilogue_trigger, s.epilogue_acquire, "rounded_tiles"),
    ):
        if not (early or wait):
            continue
        ops = lists[name]
        if wait:
            for op in ops:
                op["inputs"] = [
                    "ready_input" if n == incoming else n for n in op["inputs"]
                ]
            ops.insert(0, instruction("pdl.acquire", [incoming], ["ready_input"]))
        if early:
            ops.insert(0, instruction("pdl.trigger", outputs=["grid_release"]))
    if s.norm_delivery == "warp_registers":
        # The input and affine weight share the MMA-B owner. Gamma may arrive
        # before the incoming PDL dependency on the activation.
        start = int(seq[0]["op"] == "pdl.trigger")
        seq.insert(start, instruction("norm.gamma.register", ["gamma"], ["reg_gamma"]))
        seq[:] = [i for i in seq if i["op"] != "cta.broadcast"]
        for op in seq:
            if op["op"] == "norm_apply":
                op.update(
                    op="norm.apply.register",
                    inputs=["xv", "reg_gamma", "inv"],
                    outputs=["normalized"],
                )
            elif op["op"] == "load.activation.fragment":
                op["op"] = "activation.shuffle.b"
    if s.prefetch == "decoded_all":
        prefix = []
        for k in range(s.packets // s.splits):
            packet = f"early_packet{k}"
            prefix.append(
                instruction("weight.prime.packet", ["weight"], [packet], packet=k)
            )
            for sub in range(4):
                prefix.append(
                    instruction(
                        "weight.prime.fragment",
                        [packet, "weight"],
                        [f"reg_a{k * 4 + sub}"],
                        step=k * 4 + sub,
                    )
                )
        regs = [
            op["outputs"][0] for op in prefix if op["op"] == "weight.prime.fragment"
        ]
        prefix.append(instruction("weight.bank.register", regs, ["resident_a"]))
        for op in seq:
            if op["op"] == "load.weight.packet":
                op.update(op="weight.select.register", inputs=["resident_a", "iter"])
            elif op["op"] == "decode.weight.fragment":
                op.update(
                    op="weight.fragment.register",
                    inputs=[op["inputs"][0], "resident_a"],
                )
            elif op["op"] == "pdl.acquire":
                op["inputs"] = ["activation", "resident_a"]
        seq[:] = [op for op in seq if op["op"] != "load.weight.prefetch"]
        start = int(seq[0]["op"] == "pdl.trigger")
        seq[start:start] = prefix
    if s.atom == "wgmma_rs":
        lists["dense"] = warpgroup.specialize(s, lists["dense"], instruction)
    if s.preload_warps:
        lists["dense"] = bulk_ring.preload(s, lists["dense"], instruction)
    if s.a_stages:
        lists["dense"] = bulk_ring.specialize(s, lists["dense"], instruction)
    elif not s.preload_warps and s.a_prefill_at != "entry":
        lists["dense"] = bulk_ring.place_hint(s, lists["dense"], instruction)
    if s.successor_bytes:
        seq = lists["dense"]
        start = int(seq[0]["op"] == "pdl.trigger")
        if s.hint_phase == "worker_tail":
            start = len(seq)
        if s.hint_phase == "before_reduce":
            start = next(i for i, op in enumerate(seq) if op["op"] == "loop.k.end") + 1
        seq.insert(
            start,
            dict(
                instruction("successor.prefetch.l2", ["successor_weight"], ["hint"]),
                execution=dict(first_warp=s.hint_warp, warp_count=1, collective_threads=32),
            ),
        )
    if s.trigger and s.release_at != "entry":
        seq = lists["dense"]
        index = next(k for k, i in enumerate(seq) if i["op"] == "pdl.trigger")
        trigger = seq.pop(index)
        if s.release_at == "input_ready":
            index = next(k for k, i in enumerate(seq) if i["op"] == "loop.k.begin")
            inputs = [seq[index - 1]["outputs"][-1]]
        else:
            anchors = (
                {
                    "load.weight.packet",
                    "weight.select.register",
                    "packet.release",
                    "preload.select",
                }
                if s.release_at == "first_packet"
                else {"loop.k.end"}
            )
            index = 1 + next(k for k, i in enumerate(seq) if i["op"] in anchors)
            inputs = [seq[index - 1]["outputs"][-1]]
        if s.release_at == "first_packet":
            trigger["op"] = "pdl.trigger.first"
        if s.atom == "wgmma_rs" and s.release_at != "input_ready":
            trigger["execution"] = dict(
                first_warp=0, warp_count=4 * s.k_groups, collective_threads=32
            )
        trigger["inputs"] = inputs
        seq.insert(index, trigger)
    for name, ops in lists.items():
        for op in ops:
            if (
                name == "dense"
                and s.norm_ranks
                and op["op"] in ("norm_load", "norm_sumsq", "norm_apply")
            ):
                warps = (
                    s.warps
                    if s.norm_delivery == "warp_registers"
                    else s.norm_warps
                )
                op["execution"] = dict(
                    first_warp=0, warp_count=warps, collective_threads=32
                )
            if (
                name == "dense"
                and s.a_stages
                and op["op"] in ("pdl.acquire", "norm_reduce", "cta.broadcast")
            ):
                total = (4 if s.atom == "wgmma_rs" else 1) * s.k_groups + 1
                op["execution"] = dict(
                    first_warp=0, warp_count=total, collective_threads=32
                )
            if "execution" in op:
                continue
            retired = op["op"] in {
                "partial.reduce.warps",
                "partial.store",
                "bf16.round",
                "rounded.store",
                "silu",
                "gate.multiply",
                "residual.add",
                "output.store",
            } or op["op"].startswith("argmax.")
            warps = 8 if name != "dense" else s.warps * s.tiles_per_cta
            if retired and name == "dense":
                op["execution"] = dict(
                    first_warp=0,
                    warp_count=s.tiles_per_cta,
                    warp_stride=s.warps,
                    collective_threads=32,
                )
            else:
                op["execution"] = dict(first_warp=0, warp_count=warps, collective_threads=32)
    if s.packet_order:
        progress.annotate(s, lists["dense"])
    if s.warp_order:
        ordering.place_dense(s, lists["dense"])
    return lists


def _validate(incoming, reference, kind, allow_legacy=False):
    # Equivalent legal topological orders may place an independent instruction earlier.
    canon = lambda i: json.dumps(i, sort_keys=True, separators=(",", ":"))
    # Version-one archived programs predate explicit warp assignments. Only
    # accept absent placement metadata for matching legacy instructions.
    if allow_legacy and incoming and all("execution" not in inst for inst in incoming):
        old = [
            {k: v for k, v in inst.items() if k != "execution"} for inst in reference
        ]
        if Counter(map(canon, incoming)) == Counter(map(canon, old)):
            reference = old
    if Counter(map(canon, incoming)) != Counter(map(canon, reference)):
        raise ValueError(
            f"{kind} differs from this specialization's typed instructions"
        )
    defined = (
        {"activation", "weight", "residual", "partials", "gamma", "successor_weight"}
        if kind == "dense"
        else {"partials", "residual", "rounded_tiles"}
    )
    for inst in incoming:
        if missing := set(inst["inputs"]) - defined:
            raise ValueError(
                f"{inst['op']} reads undefined registers {sorted(missing)}"
            )
        defined.update(inst["outputs"])
    # Instructions inside the K loop must stay inside its lexical scope.
    if kind == "dense":
        names = [i["op"] for i in incoming]
        begin, end = names.index("loop.k.begin"), names.index("loop.k.end")
        ops = {
            "load.weight.packet",
            "load.activation.fragment",
            "activation.shuffle.b",
            "weight.select.register",
            "weight.fragment.register",
            "decode.weight.fragment",
            "mma.m16n8k16",
        }
        if "packet.producer.begin" in names:
            offset = names.index("packet.producer.begin")
            if (
                offset + len(bulk_ring.PRODUCER) > begin
                or tuple(names[offset : offset + len(bulk_ring.PRODUCER)])
                != bulk_ring.PRODUCER
            ):
                raise ValueError(
                    "Packet producer instructions crossed their warp loop scope"
                )
        ops.update(("preload.select", "pdl.trigger.first"))
        ops |= warpgroup.LOOP_OPS | set(bulk_ring.CONSUMER)
        if any((i["op"] in ops) != (begin < k < end) for k, i in enumerate(incoming)):
            raise ValueError("K-loop instructions crossed a scope boundary")


def _emit_inst(s, i):
    kind = i["op"]
    if s.preload_warps:
        emitted = bulk_ring.lower_preload(s, i)
        if emitted is not None:
            return emitted
    if s.a_stages:
        emitted = bulk_ring.lower(s, i)
        if emitted is not None:
            return emitted
    if s.atom == "wgmma_rs":
        emitted = warpgroup.lower(s, i)
        if emitted is not None:
            return emitted
    a, v, attrs = i["inputs"], i["outputs"], i["attrs"]
    r, b, w, d = s.rows, s.batch, s.k_groups, s.depth
    layout = str(s.output_fragments).lower()
    guarded = s.packets % s.splits != 0 or s.packets // s.splits % (d // 4) != 0
    if s.norm_delivery == "warp_registers":
        if kind == "norm.gamma.register":
            return "row.load(row.gamma,gamma,warp,lane);"
        if kind == "norm_load":
            return "__shared__ float scratch["+str(w)+"]; row.load(row.x,activation,warp,lane);"
        if kind == "norm_sumsq":
            return "float ss=row.sumsq();"
        if kind == "norm_reduce":
            return (f"if(!lane) scratch[warp]=ss; __syncthreads(); float total=lane<{w}?scratch[lane]:0.f; "
                    f"for(int k=16;k;k/=2)total+=flashinfer::math::shfl_xor_sync(total,k); "
                    f"float inv=flashinfer::math::rsqrt(total/{s.cols}.f+{s.norm_eps:.16e}f);")
        if kind == "norm.apply.register":
            return f"row.apply<{str(s.norm_round).lower()}>(inv);"
        if kind == "activation.shuffle.b":
            j = attrs["step"]
            # All lanes in a warp share the loop trip count.
            if guarded and j >= 4:
                return f"auto {v[0]}=(iter+{j//4}<end)?row.fragment(iter*4+{j},lane):uint2{{}};"
            return f"auto {v[0]}=row.fragment(iter*4+{j},lane);"
    if s.norm_ranks and kind.startswith("norm_"):
        n = 32 * s.norm_warps
        if kind == "norm_load":
            rank = (
                "cooperative_groups::this_cluster().block_rank()"
                if s.norm_ranks > 1
                else "0"
            )
            return f"__shared__ __align__(16) BF smrow[{s.cols}]; __shared__ float scratch[{n // 32}]; int rank={rank}; Norm<{s.cols},{n}> normal; if(!rank && threadIdx.x<{n}) normal.load(activation);"
        if kind == "norm_sumsq":
            return f"float ss=0; if(!rank && threadIdx.x<{n}) ss=normal.sumsq();"
        if kind == "norm_reduce":
            if s.norm_reduction == "each_warp":
                return (
                    f"float inv=0; if(!rank) {{ if(threadIdx.x<{n} && !lane) scratch[threadIdx.x/32]=ss; "
                    f"__syncthreads(); float t=lane<{n // 32}?scratch[lane]:0.f; "
                    f"for(int i=16;i;i/=2)t+=__shfl_xor_sync(0xffffffff,t,i); "
                    f"inv=flashinfer::math::rsqrt(t/{s.cols}.f+{s.norm_eps:.16e}f);}}"
                )
            # Every thread in the leader CTA participates in CTA barriers.
            # Extra warps have no row vectors, so use a separate warp/CTA reduction.
            return (
                f"if(!rank) {{ if(threadIdx.x<{n} && !lane) scratch[threadIdx.x/32]=ss; __syncthreads(); "
                f"if(threadIdx.x<32) {{float t=lane<{n // 32}?scratch[lane]:0.f; "
                f"for(int i=16;i;i/=2)t+=__shfl_xor_sync(0xffffffff,t,i); "
                f"if(!lane)scratch[0]=flashinfer::math::rsqrt(t/{s.cols}.f+{s.norm_eps:.16e}f);}} __syncthreads();}}"
            )
        inverse = "inv" if s.norm_reduction == "each_warp" else "scratch[0]"
        return f"if(!rank && threadIdx.x<{n}) normal.apply<1,false,{str(s.norm_round).lower()}>(gamma,{inverse},smrow,0);"
    if kind == "cta.broadcast":
        return "__syncthreads(); activation=smrow;"
    if kind == "cluster.broadcast":
        return (
            f"auto group_cluster=cooperative_groups::this_cluster(); group_cluster.sync(); "
            f"if(rank) {{auto source=group_cluster.map_shared_rank((uint4*)smrow,0); "
            f"for(int i=threadIdx.x;i<{s.cols // 8};i+=blockDim.x) ((uint4*)smrow)[i]=source[i];}} "
            "group_cluster.sync(); activation=smrow;"
        )
    if kind == "accumulator.zero":
        return "float4 initial{};"
    if kind == "load.weight.prefetch":
        if s.packet_delivery == "loader_warp":
            return "// The loader warp independently fetches this packet."
        address = (
            f"(packet_address<{s.tile_group},{s.packets}>(tile,first)*{w}+warp)*96+lane"
        )
        if s.prefetch == "none":
            return "// This schedule releases the dependent grid without a packet hint."
        if s.prefetch in ("bulk_cta", "bulk_warp"):
            whole = s.prefetch == "bulk_cta"
            condition = "!warp && !lane" if whole else "!lane"
            count = (w if whole else 1) * 96 * 16
            return f'if({condition}) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(weight + {address}),"n"({count}) : "memory");'
        if s.prefetch == "l2_full":
            return "\n".join(
                f'asm volatile("prefetch.global.L2 [%0];" :: "l"(weight + {address} + {offset}) : "memory");'
                for offset in (0, 32, 64)
            )
        if s.prefetch.startswith("register"):
            count = s.packets // s.splits if s.prefetch == "register_all" else 1
            return f"packed_packet::Quartet resident[{count}];\n#pragma unroll\nfor(int k=0;k<{count};++k) resident[k]=early_packet<{w},{s.tile_group},{s.packets}>(weight,tile,first+k,warp,lane);"
        return f'asm volatile("prefetch.global.L2 [%0];" :: "l"(weight + (packet_address<{s.tile_group},{s.packets}>(tile,first)*{w}+warp)*96+lane));'
    if kind == "successor.prefetch.l2":
        from inst_sm import prefetch

        return prefetch(
            "successor_weight",
            s.successor_bytes,
            s.successor_chunk,
            s.successor_workers,
            route=s.hint_route,
            warp=s.hint_warp,
            late=s.hint_tail,
        )
    if kind == "weight.prime.packet":
        return f"auto {v[0]}=early_packet<{w},{s.tile_group},{s.packets}>(weight,tile,first+{attrs['packet']},warp,lane);"
    if kind == "weight.prime.fragment":
        return f"auto {v[0]}=packed_packet::fragment({a[0]},fallback,{attrs['step'] % 4},lane);"
    if kind == "weight.bank.register":
        return f"uint4 resident_a[]={{ {', '.join(a)} }};"
    if kind == "weight.select.register":
        return f"int {v[0]}=4*(iter-first+{attrs['packet']});"
    if kind == "weight.fragment.register":
        step = attrs["step"]
        operand = f"resident_a[{a[0]}+{step%4}]"
        if guarded and step >= 4:
            operand = f"iter+{step//4}<end ? {operand} : uint4{{}}"
        return f"auto {v[0]}={operand};"
    if kind == "pdl.trigger.first":
        operand = a[0]
        args = (
            [operand]
            if s.prefetch == "decoded_all"
            else [f"{operand}.{part}.x" for part in ("low01", "low23", "codes")]
        )
        regs = ",".join(f'"r"({arg})' for arg in args)
        return f'if(iter==first){{asm volatile("" :: {regs} : "memory"); cudaTriggerProgrammaticLaunchCompletion();}}'
    if kind == "pdl.trigger":
        if a == ["loop_sum"]:
            return 'asm volatile("" :: "f"(loop_sum.x),"f"(loop_sum.y),"f"(loop_sum.z),"f"(loop_sum.w) : "memory"); cudaTriggerProgrammaticLaunchCompletion();'
        return "cudaTriggerProgrammaticLaunchCompletion();"
    if kind == "pdl.acquire":
        return "cudaGridDependencySynchronize();"
    if kind == "loop.k.begin":
        unroll = (
            "" if s.unroll_k or s.prefetch == "decoded_all" or s.acquire and s.prefetch == "register_all" else " 1"
        )
        return f"float4 loop_sum = initial;\n#pragma unroll{unroll}\nfor (int iter=first; iter<end; iter+={d // 4}) {{\nfloat4 acc0=loop_sum;"
    if kind == "loop.k.end":
        return f"loop_sum={a[0]};\n}}"
    if kind == "partial.publish":
        tiles = 4 if s.atom == "wgmma_rs" else s.tiles_per_cta
        if s.compact_partials or s.parallel_columns:
            return f"__shared__ float2 shared[{tiles}][{w}][8]; if(lane%4==0) shared[group][warp][lane/4]=make_float2({a[0]}.x,{a[0]}.z);"
        return f"__shared__ float4 shared[{tiles}][{w}][32]; shared[group][warp][lane]={a[0]};"
    if kind == "cta.sync":
        if s.packet_delivery == "loader_warp" or s.a_stages:
            return (
                f'asm volatile("bar.sync 1, {w * 32};" ::: "memory"); if(warp) return;'
            )
        if s.cluster_reduce: return "__syncthreads();"
        return "__syncthreads(); if (warp) return;"
    if kind == "partial.reduce.warps":
        guard = "warp==0 ? " if s.cluster_reduce else ""
        otherwise = " : float4{}" if s.cluster_reduce else ""
        if s.parallel_columns:
            return f"float4 reduced={guard}reduce_four_lanes<{w}>(shared[group],lane){otherwise};"
        if s.compact_partials:
            return f"float4 reduced={guard}reduce_column<{w}>({a[0]},shared[group],lane){otherwise};"
        return f"auto reduced={guard}reduce_warps<{w}>({a[0]},shared[group],lane){otherwise};"
    if kind == "cluster.publish":
        tiles = 4 if s.atom == "wgmma_rs" else s.tiles_per_cta
        return f"__shared__ float4 published[{tiles}][32]; if(!warp) published[group][lane]={a[0]};"
    if kind == "cluster.arrive":
        return "auto cluster=cooperative_groups::this_cluster(); cluster.sync();"
    if kind == "cluster.read":
        return f"float4 {v[0]}{{}}; if(!warp && !split) {v[0]}=*cluster.map_shared_rank(&published[group][lane],{attrs['split']});"
    if kind == "cluster.release":
        return f"cluster.sync(); if(warp || split) return; auto retired_sum={a[0]};"
    if kind == "partial.store":
        return f"store_partial<{r},{b}>(partials,{a[0]},split,tile,lane);"
    if kind == "partial.load":
        return (
            f"auto {v[0]}=load_partial<{r},{b}>(partials,{attrs['split']},tile,lane);"
        )
    if kind == "partial.sum":
        return f"auto {v[0]}=add({a[0]},{a[1]});"
    if kind == "rounded.store":
        return f"store<{r},{b},false>(output,{a[0]},tile,lane);"
    if kind == "rounded.load":
        return f"auto rounded=load_round<{r},{b}>(rounded_tiles,tile,lane);"
    if kind == "bf16.round":
        return f"auto rounded=round4({a[0]});"
    if kind == "silu":
        return f"auto activated=silu({a[0]});"
    if kind == "gate.multiply":
        return f"auto gated=gate_mul({a[0]},{a[1]});"
    if kind == "residual.add":
        return f"auto summed=add_residual<{r},{b}>({a[0]},residual,tile,lane);"
    if kind == "argmax.load_pair":
        return f"auto local_pairs=argmax_load<{s.argmax_width or r}>({a[0]},tile,lane);"
    if kind == "argmax.warp_max":
        return f"auto row_pairs=argmax_rows({a[0]});"
    if kind == "argmax.cta_max":
        return f"argmax_publish<{r // 16},{b},{s.argmax_width or r}>({a[0]},pairs,tile,lane);"
    if kind == "output.store":
        return f"store<{r},{b},{layout}>(output,{a[0]},tile,lane);"
    j = attrs.get("step", 4 * attrs.get("packet", 0))
    p = j // 4
    q = f"(iter+{p})"
    check = f"{q}<end"
    if kind == "load.weight.packet":
        expression = (
            f"load_packet<{w},{s.tile_group},{s.packets}>(weight,tile,{q},warp,lane)"
        )
        if s.packet_delivery == "loader_warp":
            expression = "pipe.take(iter-first,warp,lane)"
        elif s.acquire and s.prefetch == "register_all":
            expression = f"resident[{q}-first]"
        elif s.acquire and s.prefetch == "register" and p == 0:
            expression = f"iter==first ? resident[0] : {expression}"
        if guarded and p:
            expression = f"{check} ? {expression} : packed_packet::Quartet{{}}"
    elif kind == "decode.weight.fragment":
        expression = f"packed_packet::fragment({a[0]},fallback,{j % 4},lane)"
    elif kind == "load.activation.fragment":
        expression = f"load_b<{s.cols},{b},{str(s.input_fragments).lower()}>(activation,iter*{4 * w}+{j * w}+warp,lane)"
        if guarded and p:
            expression = f"{check} ? {expression} : uint2{{}}"
    elif kind == "mma.m16n8k16":
        expression = f"mma({a[0]},{a[1]},{a[2]})"
        if guarded and p:
            expression = f"{check} ? {expression} : {a[0]}"
    else:
        raise ValueError(f"Unknown dense instruction {kind}")
    return f"auto {v[0]}={expression};"


def emit(s, lists=None):
    ref = instruction_lists(s)
    lists = ref if lists is None else lists
    if set(lists) != set(ref):
        raise ValueError("Expected dense and dense_reduce instruction lists")
    for kind, ops in lists.items():
        legacy = (s.atom == "mma" and not s.a_stages and not s.preload_warps
                  and s.norm_delivery == "shared" and s.prefetch != "decoded_all"
                  and not s.successor_bytes and s.release_at == "entry")
        _validate(ops, ref[kind], kind, allow_legacy=legacy)
    key = hashlib.sha256(
        repr(s).encode() + json.dumps(lists, sort_keys=True).encode()
    ).hexdigest()[:16]

    def body(kind):
        stride = s.depth // 4
        code = []
        if kind == "dense" and s.warp_order:
            threads = (4*s.k_groups if s.atom == "wgmma_rs" else s.warps*s.tiles_per_cta)*32
            code.append(f"__shared__ volatile unsigned order_scratch[{threads}];")
        for inst in lists[kind]:
            if s.residency != "cuda" and inst["op"] in (
                "pdl.trigger",
                "pdl.acquire",
                "load.weight.prefetch",
                "successor.prefetch.l2",
            ):
                continue
            args = {}
            if "order_wait" in inst and s.warp_order.phase == "operand":
                packet = inst["inputs"][0]
                result = inst["outputs"][0]
                args = dict(input_reg=f"{packet}.codes.x", checkpoint="".join(
                    f"order_scratch[threadIdx.x]={result}.{field};" for field in "xyzw"))
            elif "order_wait" in inst:
                # Bind admission to an actual A register. Hopper can defer
                # blocking independent ALU instructions after BAR.SYNC.
                fragment = inst["inputs"][1]
                args = dict(input_reg=f"{fragment}.x")
            code.append(ordering.wrap(inst, _emit_inst(s, inst), "threadIdx.x",
                                      f"(iter-first)/{stride}", f"(end-first+{stride-1})/{stride}", **args))
        if kind == "dense" and s.norm_delivery == "warp_registers":
            code.insert(0, f"RegisterRow<{s.warps},{4*s.packets}> row;")
        return "\n".join(code)

    args = "const uint4* weight,const uint4* fallback,const BF* activation,BF* output,float* partials,const BF* residual"
    if s.norm_ranks:
        args = args.replace("const BF* residual", "const BF* gamma")
    if s.argmax_pairs:
        args += ",unsigned long long* pairs"
    if s.successor_bytes:
        args += ",const char* successor_weight"
    cluster_dims = f"__cluster_dims__(1,{s.splits},1) " if s.cluster_reduce else ""
    cta_tiles = 4 if s.atom == "wgmma_rs" else s.tiles_per_cta
    groups = s.rows // (16 * cta_tiles)

    def tile_rank(rank):
        stripes = s.tile_stripes
        if stripes == 1:
            return rank
        # Transpose CTA ranks across stripes, including a shorter final row.
        col = f"(int({rank})%{stripes})"
        return f"({col}*{groups // stripes}+min({col},{groups % stripes})+int({rank})/{stripes})"

    loader = ""
    if s.packet_delivery == "loader_warp":
        loader = f"""__shared__ PacketPipe<{s.warps}> pipe;
if(!threadIdx.x) pipe.init();
__syncthreads();
if(threadIdx.x/32=={s.warps}) {{
    if(!lane) pipe.load<{s.tile_group},{s.packets}>(weight,base_tile,first,end);
    return;
}}"""
    bound = f"__launch_bounds__({32*(s.warps*s.tiles_per_cta+bool(s.a_stages))}) " if s.preload_warps or s.a_stages else ""
    kernel = f"""__global__ {bound}void {cluster_dims}dense_{key}({args}) {{
int group=threadIdx.x/{s.warps * 32};
int base_tile={tile_rank("blockIdx.x")}*{s.tiles_per_cta};
int tile=base_tile+group, split=blockIdx.y, warp=(threadIdx.x/32)%{s.warps}, lane=threadIdx.x%32;
int first={s.packets}*split/{s.splits}, end={s.packets}*(split+1)/{s.splits};
{loader}
{body("dense")}
}}"""
    if s.atom == "wgmma_rs":
        kernel = f"""__global__ __launch_bounds__({128*s.k_groups + 32*(s.loader_warps + bool(s.a_stages))}) void {cluster_dims}dense_{key}({args}) {{
int group=threadIdx.x/32%4, warp=threadIdx.x/128, lane=threadIdx.x%32;
int tile={tile_rank("blockIdx.x")}*4+group, split=blockIdx.y;
int first={s.work_packets}*split/{s.splits}, end={s.work_packets}*(split+1)/{s.splits};
{body("dense")}
}}"""
    if s.residency != "cuda":
        import inst_sm

        formals = "weight,fallback,activation,output,partials," + ("gamma" if s.norm_ranks else "residual")
        if s.successor_bytes:
            formals += ",successor_weight"
        kernel = inst_sm.worker(s, key, args, formals, body("dense"), tile_rank, groups)
    elif s.worker_ctas and s.worker_ctas < s.rows // (16 * s.tiles_per_cta):
        # A device call can retire its compute warps locally. Every worker
        # rejoins before another tile reuses this CTA's partial-sum storage.
        formals = "weight,fallback,activation,output,partials,residual" + (
            ",pairs" if s.argmax_pairs else ""
        )
        kernel = f"""__device__ __forceinline__ void tile_{key}({args},int block_tile) {{
int group=threadIdx.x/{s.warps * 32};
int tile={tile_rank("block_tile")}*{s.tiles_per_cta}+group, split=blockIdx.y, warp=(threadIdx.x/32)%{s.warps}, lane=threadIdx.x%32;
int first={s.packets}*split/{s.splits}, end={s.packets}*(split+1)/{s.splits};
{body("dense")}
}}
__global__ void dense_{key}({args}) {{
for(int t=blockIdx.x;t<{s.rows // (16 * s.tiles_per_cta)};t+=gridDim.x) {{
    tile_{key}({formals},t);
    __syncthreads();
}}
}}"""
    if s.global_partials:
        kernel += f"""\n__global__ void collect_{key}(float* partials,BF* output,const BF* residual) {{
int tile=blockIdx.x*8+threadIdx.x/32, lane=threadIdx.x%32;
if (tile>={s.rows // 16}) return;
{body("dense_reduce")}
}}"""
    args6 = "weight,fallback,activation,output,partials,residual"
    if s.norm_ranks:
        args6 = args6.replace("residual", "gamma")
    if s.argmax_pairs:
        args6 += ",pairs"

    if s.successor_bytes:
        args6 += ",successor_weight"

    def launch(kernel_name, arguments, grid, threads, wait):
        if wait:
            return f"""cudaLaunchAttribute attr{{}};
attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr.val.programmaticStreamSerializationAllowed=1;
cudaLaunchConfig_t cfg{{}}; cfg.gridDim={grid}; cfg.blockDim=dim3({threads}); cfg.stream=stream;
cfg.attrs=&attr; cfg.numAttrs=1;
return cudaLaunchKernelEx(&cfg,{kernel_name},{arguments});"""
        return f"{kernel_name}<<<{grid},{threads},0,stream>>>({arguments}); return cudaGetLastError();"

    dense_blocks = groups
    if s.worker_ctas:
        dense_blocks = min(dense_blocks, s.worker_ctas)
    threads = (cta_tiles*s.k_groups + s.loader_warps + int(bool(s.a_stages)) + int(s.packet_delivery=="loader_warp"))*32
    dense_launch = launch("dense_" + key, args6, "grid", threads, s.acquire)
    probe = ""
    reservation = 0
    if s.residency != "cuda":
        reservation = inst_sm.reservation(s)
        args += ",unsigned* placement"
        dense_launch = inst_sm.launch(s, key, threads, args6)
        probe = f'extern "C" int setup_{key}() {{return cudaFuncSetAttribute(dense_{key},cudaFuncAttributeMaxDynamicSharedMemorySize,{reservation});}}'
    if s.norm_ranks > 1:
        threads = s.warps * 32
        addresses = ",".join("&" + arg for arg in args6.split(","))
        dense_launch = f"void* params[]={{{addresses}}}; return wf_cluster::launch((const void*)dense_{key},params,grid,dim3({threads}),{s.norm_ranks},{str(s.acquire).lower()},stream,true);"
        probe = f'extern "C" int probe_{key}(int* max,int* active) {{return wf_cluster::inspect((const void*)dense_{key},dim3({dense_blocks}),dim3({threads}),{s.norm_ranks},max,active,true);}}'
    small_grid = f"dim3({(s.rows // 16 + 7) // 8})"
    source = f"""{kernel}
{probe}
extern "C" int wf_{key}({args},cudaStream_t stream) {{
dim3 grid({dense_blocks},{s.splits});
{dense_launch}
}}
"""
    if s.global_partials:
        collect_launch = launch(
            "collect_" + key,
            "partials,output,residual",
            small_grid,
            256,
            s.reduce_acquire,
        )
        source += f"""extern "C" int wf_collect_{key}(float* partials,BF* output,const BF* residual,cudaStream_t stream) {{
{collect_launch}
}}
"""
    if s.materialize == "rounded":
        epilogue_launch = launch(
            "epilogue_" + key,
            "rounded_tiles,output,residual",
            small_grid,
            256,
            s.epilogue_acquire,
        )
        source += f"""__global__ void epilogue_{key}(const BF* rounded_tiles,BF* output,const BF* residual) {{
int tile=blockIdx.x*8+threadIdx.x/32, lane=threadIdx.x%32;
if (tile>={s.rows // 16}) return;
{body("dense_epilogue")}
}}
extern "C" int wf_epilogue_{key}(const BF* rounded_tiles,BF* output,const BF* residual,cudaStream_t stream) {{
{epilogue_launch}
}}
"""
    source += f"""extern "C" int resources_{key}(int* regs,int* shared,int* active,int* threads) {{
cudaFuncAttributes attrs{{}};
auto rc = cudaFuncGetAttributes(&attrs,dense_{key});
if(rc != cudaSuccess) return rc;
*regs=attrs.numRegs; *shared=attrs.sharedSizeBytes; *threads={threads};
return cudaOccupancyMaxActiveBlocksPerMultiprocessor(active,dense_{key},{threads},{reservation});
}}
"""
    return key, source


class Library:
    def __init__(self, path, entries, manifest):
        self.path, self.manifest = path, manifest
        self._so = ctypes.CDLL(str(path))
        self.keys = entries
        self.entries = {}
        self.placements = {}
        self.collectors = {}
        self.cluster_info = {}
        self.epilogues = {}
        for s, key in entries.items():
            if s.norm_ranks > 1:
                from inst_cluster import inspect

                self.cluster_info[key] = inspect(self._so, f"probe_{key}", s.norm_ranks)
            if s.residency != "cuda":
                import torch

                count = min(s.worker_ctas, s.rows // 16)
                rc = getattr(self._so, f"setup_{key}")()
                if rc:
                    raise RuntimeError(f"Worker SM reservation failed with CUDA error {rc}")
                capacity = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
                if s.residency in ("claim", "claim_id"):
                    # Two rows of observations, a 64-bit launch ticket, and
                    # one epoch per slot. Keep the backing allocation alive.
                    storage = torch.zeros(3 * count + 2, dtype=torch.int32, device="cuda")
                    self.placements[s] = storage[: 2 * count].view(2, count)
                else:
                    if count > capacity * self.resources(s)["active_cta_bound_per_sm"]:
                        raise ValueError("Cooperative worker grid exceeds simultaneous residency")
                    self.placements[s] = torch.empty((2, count), dtype=torch.int32, device="cuda")
            f = getattr(self._so, f"wf_{key}")
            f.restype = ctypes.c_int
            f.argtypes = [ctypes.c_void_p] * (
                7 + int(s.argmax_pairs) + int(bool(s.successor_bytes)) + int(s.residency != "cuda")
            )
            self.entries[s] = f

            if s.materialize == "rounded":
                epilogue = getattr(self._so, f"wf_epilogue_{key}")
                epilogue.restype = ctypes.c_int
                epilogue.argtypes = [ctypes.c_void_p] * 4
                self.epilogues[s] = epilogue
            if s.global_partials:
                collect = getattr(self._so, f"wf_collect_{key}")
                collect.restype = ctypes.c_int
                collect.argtypes = [ctypes.c_void_p] * 4
                self.collectors[s] = collect

    def packet_choices(self):
        spec, = [s for s in self.keys if s.packet_order in progress.PROGRESS_POLICIES]
        count = spec.rows // 16 * spec.splits
        raw = (ctypes.c_uint * (4 * count))()
        read = self._so.wf_read_choices
        read.argtypes = [ctypes.POINTER(ctypes.c_uint)]
        if read(raw) != 0:
            raise RuntimeError("Reading packet admission histogram failed")
        bins = [sum(raw[j::4]) for j in range(4)]
        if sum(bins) != (spec.work_packets - spec.splits) * spec.rows // 16:
            raise ValueError("Packet readiness samples do not cover every contested tile")
        return dict(zip(("neither", "full_only", "consumers_only", "both"), bins))

    def resources(self, spec):
        probe = getattr(self._so, "resources_" + self.keys[spec])
        probe.argtypes = [ctypes.POINTER(ctypes.c_int)] * 4
        probe.restype = ctypes.c_int
        fields = ("registers_per_thread", "static_shared_bytes", "active_cta_bound_per_sm", "cta_threads")
        values = [ctypes.c_int() for _ in fields]
        rc = probe(*(ctypes.byref(v) for v in values))
        if rc:
            raise RuntimeError(f"Dense resource query returned CUDA error {rc}")
        result = {name: val.value for name, val in zip(fields, values, strict=True)}
        if not result["active_cta_bound_per_sm"]:
            raise ValueError(f"Dense warp placement exceeds device resources: {result}")
        return result

    @staticmethod
    def _ptr(t):
        return t.data_ptr() if t is not None else None

    @staticmethod
    def _bound(t, count, dtype, device):
        if (
            t is None
            or t.numel() < count
            or t.dtype != dtype
            or t.device != device
            or not t.is_contiguous()
        ):
            raise ValueError(
                "Dense instruction operand has incompatible shape, dtype, device or strides"
            )

    def project(
        self,
        spec,
        weight,
        x,
        y=None,
        partial=None,
        residual=None,
        pairs=None,
        gamma=None,
        successor=None,
    ):
        import torch

        if getattr(weight, "inst_layout", "row") != spec.weight_layout:
            raise ValueError("Packet order does not match the generated weight load")
        if (
            weight.kw != spec.warps
            or weight.packets.numel() * 4 != spec.rows * spec.cols * 3 // 2
        ):
            raise ValueError("Mismatched packet weight shape or K warp geometry")
        device = weight.packets.device
        if spec.norm_ranks:
            self._bound(gamma, spec.cols, torch.bfloat16, device)
        elif gamma is not None:
            raise ValueError("Unexpected normalization weight")
        stored_input = 8 if spec.input_fragments and spec.batch > 1 else spec.batch
        self._bound(x, stored_input * spec.cols, torch.bfloat16, device)
        if spec.global_partials:
            self._bound(
                partial, spec.rows * spec.batch * spec.splits, torch.float32, device
            )
        elif spec.materialize == "rounded":
            self._bound(y, spec.batch * spec.rows, torch.bfloat16, device)
        else:
            self._bindings(spec, y, residual, device)
        extra = []
        if spec.argmax_pairs:
            self._bound(pairs, spec.batch * (spec.rows // 16), torch.int64, device)
            extra = [pairs.data_ptr()]
        elif pairs is not None:
            raise ValueError("Unexpected output pairs")
        if spec.successor_bytes:
            self._bound(successor, spec.successor_bytes // 4, torch.int32, device)
            extra.append(successor.data_ptr())
        if spec.residency != "cuda":
            extra.append(self.placements[spec].data_ptr())
        result = self.entries[spec](
            self._ptr(weight.packets),
            self._ptr(weight.fallback),
            self._ptr(x),
            self._ptr(y),
            self._ptr(partial),
            self._ptr(gamma if spec.norm_ranks else residual),
            *extra,
            torch.cuda.current_stream(device).cuda_stream,
        )
        if result:
            raise RuntimeError(
                f"Generated dense operation returned CUDA error {result}"
            )

    def _bindings(self, spec, y, residual, device):
        import torch

        stored = 8 if spec.output_fragments and spec.batch > 1 else spec.batch
        self._bound(
            y,
            stored * (spec.rows // 2 if spec.gated else spec.rows),
            torch.bfloat16,
            device,
        )
        if spec.residual:
            self._bound(residual, spec.batch * spec.rows, torch.bfloat16, device)
        elif residual is not None:
            raise ValueError("Unexpected residual for this generated projection")

    def reduce(self, spec, partial, y, residual=None):
        import torch

        if not spec.global_partials:
            raise ValueError("Unsplit dense instructions have no collector")
        if spec.materialize == "rounded":
            self._bound(y, spec.batch * spec.rows, torch.bfloat16, partial.device)
        else:
            self._bindings(spec, y, residual, partial.device)
        self._bound(
            partial, spec.rows * spec.batch * spec.splits, torch.float32, partial.device
        )
        result = self.collectors[spec](
            self._ptr(partial),
            self._ptr(y),
            self._ptr(residual),
            torch.cuda.current_stream(partial.device).cuda_stream,
        )
        if result:
            raise RuntimeError(
                f"Generated partial reduction returned CUDA error {result}"
            )

    def epilogue(self, spec, rounded_tiles, y, residual=None):
        import torch

        if spec.materialize != "rounded":
            raise ValueError("No rounded-register materialization")
        self._bound(rounded_tiles, spec.rows * spec.batch, torch.bfloat16, y.device)
        self._bindings(spec, y, residual, y.device)
        result = self.epilogues[spec](
            rounded_tiles.data_ptr(),
            y.data_ptr(),
            self._ptr(residual),
            torch.cuda.current_stream(y.device).cuda_stream,
        )
        if result:
            raise RuntimeError(f"Generated epilogue returned CUDA error {result}")

    def run(
        self, spec, weight, x, y, partial=None, residual=None, rounded=None, pairs=None
    ):
        materialized = spec.materialize == "rounded"
        target = rounded if materialized else y
        self.project(
            spec,
            weight,
            x,
            target,
            partial,
            None if materialized else residual,
            pairs=pairs,
        )
        if spec.global_partials:
            if spec.defer_collect:
                return
            self.reduce(spec, partial, target, None if materialized else residual)
        if materialized:
            self.epilogue(spec, rounded, y, residual)


def compile_many(specs, instruction_lists=None, *, observe_packet_order=False):
    """Build supplied SSA instructions once, before capture. Equal specs share one function."""
    programs = {
        s: emit(s, None if instruction_lists is None else instruction_lists[s])
        for s in specs
    }
    if not programs:
        raise ValueError("No dense specs")
    source = '#include "inst_dense.cuh"\n#include "inst_packet_pipe.cuh"\nusing namespace inst_dense;\n' + "\n".join(
        body for _, body in sorted(set(programs.values()))
    )
    extra_headers = []
    if any(s.argmax_pairs for s in programs):
        source = '#include "inst_dense_argmax.cuh"\n' + source
        extra_headers = ["inst_dense_argmax.cuh", "../inst_misc.cuh"]
    compiler = subprocess.check_output(["nvcc", "--version"], text=True)
    flags = ["-O3", "-std=c++17", "-arch=sm_90a", "-Xcompiler=-fPIC", "-shared"]
    header_names = ("inst_dense.cuh", "inst_packet_pipe.cuh", "packed_packet.cuh", "packed.cuh", *extra_headers)
    gmma = any(s.atom == "wgmma_rs" or s.a_stages or s.preload_warps for s in programs)
    if gmma or any(s.norm_ranks for s in programs):
        from inst_donors import lower

        upstream = lower.upstream_sources()
        cccl = upstream / f"cccl-{lower.CCCL_REV}"
        flags.extend(
            f"-I{p}"
            for p in [
                upstream / "include",
                cccl / "libcudacxx/include",
                cccl / "cub",
                cccl / "thrust",
            ]
        )
        source = (
            '#include "../inst_donors/norm.cuh"\n#include "../inst_cluster.cuh"\n'
            + source
        )
        header_names += ("../inst_donors/norm.cuh", "../inst_cluster.cuh")
    if any(s.norm_delivery == "warp_registers" for s in programs):
        source = '#include "inst_norm_register.cuh"\n' + source
        header_names += ("inst_norm_register.cuh",)
    donor_hashes = {}
    if gmma:
        cutlass_include, donor_hashes = warpgroup.donor_headers(upstream)
        flags.append(f"-I{cutlass_include}")
        source = '#include "inst_warpgroup.cuh"\n' + source
        header_names += ("inst_warpgroup.cuh",)
    if any(s.packet_order in progress.PROGRESS_POLICIES for s in programs):
        source = """
#include <cuda_runtime.h>
#include <stdint.h>
__device__ __forceinline__ bool wf_test_phase(const uint64_t &bar, unsigned phase) {
    unsigned result, addr = __cvta_generic_to_shared(&bar);
    asm volatile("{.reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p,[%1],%2;"
                 "selp.u32 %0,1,0,p;}" : "=r"(result) : "r"(addr), "r"(phase) : "memory");
    return result != 0;
}
""" + source
    if observe_packet_order:
        observed = [s for s in programs if s.packet_order in progress.PROGRESS_POLICIES]
        if len(observed) != 1:
            raise ValueError("Observe one progress-admitted projection geometry at a time")
        spec, = observed
        blocks = spec.rows // 16 * spec.splits
        source = f"#include <cuda_runtime.h>\n__device__ unsigned wf_choices[{blocks}][4];\n" + """
__device__ void wf_record(const unsigned (&hits)[4]) {
    unsigned block = blockIdx.y * gridDim.x + blockIdx.x;
    for (unsigned j = 0; j < 4; ++j) wf_choices[block][j] = hits[j];
}
extern "C" int wf_read_choices(unsigned *out) {
    return cudaMemcpyFromSymbol(out, wf_choices, sizeof(wf_choices));
}
#define WF_OBSERVE_CHOICES(requested,full) (++hits[2*int(requested)+int(full)])
""" + source
    header_bytes = {name: (HERE / name).read_bytes() for name in header_names}
    inputs = {
        name: hashlib.sha256(content).hexdigest()
        for name, content in header_bytes.items()
    }
    manifest = {
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "inputs": {**inputs, **donor_hashes},
        "compiler": compiler,
        **(
            {"flashinfer_headers": lower.HEADERS_SHA256, "cccl": lower.CCCL_SHA256}
            if gmma or any(s.norm_ranks for s in programs)
            else {}
        ),
        "flags": flags,
    }
    hashkey = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[
        :24
    ]
    folder = HERE.parents[2] / "build" / "warp_factory" / "instructions"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"dense-{hashkey}.so"
    with target.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                cu = Path(tmp) / "dense.cu"
                so = Path(tmp) / "dense.so"
                cu.write_text(source)
                # Compile the bytes included in the cache key, even if another
                # worker updates the checkout during this compilation.
                headers = Path(tmp) / "llama"
                headers.mkdir()
                for name, content in header_bytes.items():
                    (headers / name).parent.mkdir(exist_ok=True, parents=True)
                    (headers / name).write_bytes(content)
                subprocess.run(
                    ["nvcc", *flags, "-I", str(headers), str(cu), "-o", str(so)],
                    check=True,
                )
                os.replace(cu, target.with_suffix(".cu"))
                os.replace(so, target)
    manifest["binary_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
    return Library(target, {s: k for s, (k, _) in programs.items()}, manifest)
