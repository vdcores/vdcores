"""Calibrate dense instruction costs on every layer of a checkpoint in decode order."""

import argparse
import ctypes
import gzip
import hashlib
import json
import os
import statistics
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import inst_dense
import packed
import packed_multi
import packed_packet
import torch
from executor import DecodeProgram, build_library
from inst_dense_bench import ROLES, get_matrix, shapes, timing
from safetensors import safe_open


def screen(role, rows, cols, b):
    gate = role == "gateup"
    pairs = (
        [(8, 4, 1), (8, 8, 1), (8, 8, 2)]
        if role in ("out", "qkv", "down")
        else [(8, 4, 1), (8, 8, 1)]
    )
    if gate:
        pairs += [(4, 4, 1), (4, 8, 1), (4, 16, 1), (8, 16, 1)]
    if role == "down":
        pairs.append((8, 8, 4))
    if role == "head":
        pairs.append((4, 4, 1))
    for w, d, n in pairs:
        if n > cols // (64 * w):
            continue
        for il in (False, True) if b > 1 and role != "head" else (False,):
            for ol in (False, True) if gate and b > 1 else (False,):
                base = inst_dense.DenseSpec(
                    rows,
                    cols,
                    b,
                    role,
                    w,
                    d,
                    n,
                    il,
                    ol,
                    residual=role in ("out", "down"),
                )
                yield base
                # Check alternate physical placement at representative geometries.
                if (w, d) == (8, 8) or (gate and (w, d) == (4, 8)):
                    for wl in ("k-major", "tile8", "tile16"):
                        yield replace(base, weight_layout=wl)
                if (gate and (w, d) == (4, 8)) or (
                    role == "out" and (w, d, n) == (8, 8, 2)
                ):
                    yield replace(base, materialize="rounded")


def wide(role, rows, cols, b):
    for warps in (8, 16, 32):
        if cols % (64 * warps):
            continue
        for splits in (1, 2) if role != "gateup" else (1,):
            if splits > cols // (64 * warps):
                continue
            for depth in (4, 8):
                yield inst_dense.DenseSpec(
                    rows,
                    cols,
                    b,
                    role,
                    warps,
                    depth,
                    splits,
                    input_fragments=b > 1 and role != "head",
                    output_fragments=b > 1 and role == "gateup",
                    residual=role in ("out", "down"),
                    weight_layout="k-major",
                )


def load_records(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as f:
        return json.load(f)["records"]


def shortlist(source, role, rows, cols, b):
    candidates = [
        r
        for r in source
        if r["kind"] == "generated"
        and r["spec"]["role"] == role
        and r["spec"]["batch"] == (1 if b == 1 else 8)
    ]
    # Keep winners for every transport and a fixed row-major & split control.
    pools = {}
    for r in candidates:
        s = inst_dense.DenseSpec(**r["spec"])
        for key in (
            (s.input_fragments, s.output_fragments, s.materialize),
            (
                s.input_fragments,
                s.output_fragments,
                s.materialize,
                s.splits,
                s.weight_layout == "row",
            ),
        ):
            if key not in pools or statistics.median(r["round_us"]) < statistics.median(
                pools[key]["round_us"]
            ):
                pools[key] = r
    selected = dict.fromkeys(
        replace(inst_dense.DenseSpec(**r["spec"]), batch=b) for r in pools.values()
    )
    if any(s.warps > 8 for s in selected):
        # The prior bound used packed B; the enclosing attention or norm may
        # instead emit a contiguous row. Measure both actual boundary costs.
        for s in list(selected):
            if s.batch > 1 and s.role != "head":
                selected[replace(s, input_fragments=False)] = None
                if s.gated:
                    selected[replace(s, output_fragments=False)] = None
                    selected[
                        replace(s, input_fragments=False, output_fragments=False)
                    ] = None
    return list(selected)


def verify_output(shell, blib, plib, s, raw, base, inp, residual, partial):
    b, r = s.batch, s.rows
    dev = inp.device
    result = torch.empty((b, r), dtype=torch.bfloat16, device=dev)
    if s.warps > 8:
        packed._call(
            shell.ref.wf_inst_raw,
            dev,
            raw,
            inp,
            result,
            partial,
            residual,
            r,
            s.cols,
            b,
            s.warps,
            s.splits,
        )
    else:
        packed_packet.project(
            plib,
            0,
            raw,
            base,
            inp,
            result,
            partial,
            residual,
            r,
            s.cols,
            b,
            s.warps,
            s.splits,
            1,
            False,
        )
    if s.gated:
        joined = result.reshape(b, -1, 2, 8).transpose(1, 2).contiguous().view(b, r)
        result = torch.empty((b, r // 2), dtype=torch.bfloat16, device=dev)
        shell.call("gate", joined, result, b, r // 2)
    if s.output_fragments:
        result = packed_multi.pack_activation(blib, result).view(torch.bfloat16)
        # pack_activation reuses input row zero for inactive MMA columns.
        # A retiring output explicitly writes zero per its transport contract.
        if 1 < b < 8:
            result.view(-1, 32, 4)[:, 4 * b :, :].zero_()
    return result


def qualify_role(args, role, variants, lib, config, index, shell, blib, plib, clib):
    device = shell.device
    rows, cols = variants[0].rows, variants[0].cols
    copies = 1 if role == "head" else config["num_hidden_layers"]
    raw = []
    for i in range(copies):
        m = get_matrix(args.model, index, role, i)
        d = torch.empty_like(m)
        shell.call("pack", m, d, rows, cols, 0)
        raw.append(d)
    records = []
    for w in sorted({s.warps for s in variants}):
        bases = [
            packed_packet.prepare_from_dense(clib, r, min(w, 8), lane_repair=True)
            for r in raw
        ]
        if w > 8:
            base_spec = replace(
                next(s for s in variants if s.warps == w), weight_layout="row"
            )
            bases = [inst_dense.prepare_weight(q, base_spec) for q in bases]
        layouts = {"row": bases}
        for s in variants:
            if s.warps == w and s.weight_layout not in layouts:
                layouts[s.weight_layout] = [
                    inst_dense.prepare_weight(x, s) for x in bases
                ]
        for b in args.batches:
            cases = [s for s in variants if s.warps == w and s.batch == b]
            if not cases:
                continue
            x = torch.randn((b, cols), device=device, dtype=torch.bfloat16)
            bx = packed_multi.pack_activation(blib, x).view(torch.bfloat16)
            res = (
                torch.randn((b, rows), device=device, dtype=torch.bfloat16)
                if role in ("out", "down")
                else None
            )
            part = torch.empty(
                (max(s.splits for s in cases), b, rows),
                device=device,
                dtype=torch.float32,
            )
            inter = torch.empty((b, rows), device=device, dtype=torch.bfloat16)
            graphs, expected, outputs = {}, {}, {}
            for s in cases:
                # Every candidate compares its independent raw-weights golden on every layer.
                key = (s.splits, s.output_fragments)
                if key not in expected:
                    expected[key] = [
                        verify_output(shell, blib, plib, s, d, base, x, res, part)
                        for d, base in zip(raw, bases, strict=True)
                    ]
                inp = bx if s.input_fragments else x
                y = torch.empty_like(expected[key][0])
                outputs[s] = y
                selected = layouts[s.weight_layout]
                # The prior benchmark's fixed dense body is a paired control on its supported 8B geometry.
                stock = (
                    s.gated
                    and w in (4, 8)
                    and rows == 28672
                    and cols == 4096
                    and s.depth in (4, 8)
                    and s.splits == 1
                    and s.weight_layout == "row"
                    and s.materialize == "none"
                )
                for kind in ("generated", "stock_fixed") if stock else ("generated",):
                    for i, weight in enumerate(selected):
                        y.view(torch.int16).fill_(0x7FFF)
                        if kind == "generated":
                            lib.run(s, weight, inp, y, part, res, rounded=inter)
                        else:
                            shell.call(
                                "fixed_gate",
                                weight.packets,
                                weight.view(),
                                inp,
                                y,
                                b,
                                w,
                                s.depth,
                                0,
                                int(s.output_fragments) | int(s.input_fragments) << 1,
                            )
                        if not torch.equal(
                            y.view(torch.int16), expected[key][i].view(torch.int16)
                        ):
                            raise ValueError(
                                f"{s} differs from raw dense at layer {i}, {kind}"
                            )
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        for weight in selected:
                            if kind == "generated":
                                lib.run(s, weight, inp, y, part, res, rounded=inter)
                            else:
                                shell.call(
                                    "fixed_gate",
                                    weight.packets,
                                    weight.view(),
                                    inp,
                                    y,
                                    b,
                                    w,
                                    s.depth,
                                    0,
                                    int(s.output_fragments)
                                    | int(s.input_fragments) << 1,
                                )
                    for _ in range(3):
                        graph.replay()
                    graphs[s, kind] = graph
            raw_times = timing(graphs, copies, args.rounds, args.replays, 1127)
            for (s, kind), v in raw_times.items():
                records.append(
                    {
                        "kind": kind,
                        "spec": asdict(s),
                        "round_us": v,
                        "median_us": statistics.median(v),
                        "copies": copies,
                        "weight_bytes": sum(t.nbytes for t in layouts[s.weight_layout]),
                        "bitwise_layers": copies,
                    }
                )
            best = min(
                (
                    r
                    for r in records
                    if r["kind"] == "generated" and r["spec"]["batch"] == b
                ),
                key=lambda r: r["median_us"],
            )
            print(
                role,
                b,
                w,
                f"{best['median_us']:.3f}",
                best["spec"]["weight_layout"],
                flush=True,
            )
        del layouts, bases
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--shortlist", type=Path)
    p.add_argument("--compile-only", action="store_true")
    p.add_argument("--wide", action="store_true")
    p.add_argument("--roles", nargs="+", default=list(ROLES))
    p.add_argument("--batches", nargs="+", type=int, default=[1, 8])
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--replays", type=int, default=2)
    args = p.parse_args()
    config = json.loads((args.model / "config.json").read_text())
    dims = shapes(config)
    source = load_records(args.shortlist) if args.shortlist else None
    variants = {
        role: [
            s
            for b in args.batches
            for s in (
                shortlist(source, role, *dims[role], b)
                if source
                else (wide if args.wide else screen)(role, *dims[role], b)
            )
        ]
        for role in args.roles
    }
    with ThreadPoolExecutor(5) as ex:
        libs = dict(
            zip(
                variants,
                ex.map(inst_dense.compile_many, variants.values()),
                strict=True,
            )
        )
    if args.compile_only:
        print(
            "Compiled",
            sum(map(len, variants.values())),
            "full-rotation settings",
            flush=True,
        )
        return
    torch.manual_seed(391)
    shell = DecodeProgram.__new__(DecodeProgram)
    shell.device = torch.device("cuda")
    shell.lib = build_library()
    q, i = ctypes.c_void_p, ctypes.c_int
    shell.lib.wf_fixed_gate.argtypes = [q, packed.View, q, q, i, i, i, i, i, q]
    if args.wide:
        shell.ref = packed.load_library("inst_dense_ref")
        shell.ref.wf_inst_raw.argtypes = [q] * 5 + [i] * 5 + [q]
        shell.ref.wf_inst_raw.restype = i
    blib, plib, clib = (
        packed_multi.build_library(),
        packed_packet.build_library(),
        packed.build_library(),
    )
    index_file = args.model / "model.safetensors.index.json"
    if index_file.exists():
        index = json.loads(index_file.read_text())["weight_map"]
    else:
        with safe_open(
            args.model / "model.safetensors", framework="pt", device="cpu"
        ) as f:
            index = dict.fromkeys(f.keys(), "model.safetensors")
    data = {
        "model_revision": args.model.name,
        "geometry": dims,
        "device": torch.cuda.get_device_name(),
        "device_uuid": str(torch.cuda.get_device_properties(0).uuid),
        "rounds": args.rounds,
        "replays": args.replays,
        "timing": "Each CUDA graph traverses every distinct layer matrix in decoder order (head once). Every layer of every setting is bitwise checked against explicit raw MMA. Warm 3 graphs then shuffle within geometry group per round and divide CUDA event time by replays times number of layers. 1B Out spans 96 MiB, other streams exceed 2x L2. Stock fixed Gate is the same input, output and work on its supported 8B shapes.",
        "bench_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "libraries": {r: l.manifest for r, l in libs.items()},
        "records": [],
    }
    with torch.inference_mode():
        for role in args.roles:
            data["records"] += qualify_role(
                args,
                role,
                variants[role],
                libs[role],
                config,
                index,
                shell,
                blib,
                plib,
                clib,
            )
            # Other model executors may consume a completed role while the
            # remaining roles run. Replace the compressed receipt atomically.
            with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
                temp = Path(tmp) / args.output.name
                with (
                    gzip.open(temp, "wt") if temp.suffix == ".gz" else temp.open("w")
                ) as out:
                    json.dump(data, out, separators=(",", ":"))
                os.replace(temp, args.output)


if __name__ == "__main__":
    main()
