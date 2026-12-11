"""Compile matched warp-order experiments offline and emit full-decoder replay schedules."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from collections import Counter

from inst_compiler import compile_program
from inst_donors import lower as donor
from inst_evolve import bind_shapes, save
from inst_feedback import select
from inst_ir import llama_program
from inst_tune import patch_schedule, profile, read_json
from llama import inst_dense, inst_progress

HERE = Path(__file__).resolve().parent


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def semantic_graph(plan):
    # Verify that each arm changes only local order at the same physical sites.
    graph = deepcopy(plan["macros"])
    for macro in graph:
        macro["attrs"].pop("warp_order", None)
        macro["attrs"].pop("packet_order", None)
        for inst in macro["insts"]:
            inst.pop("admission", None)
            inst.pop("order_wait", None)
            inst.pop("order_arrive", None)
    return digest(graph)


def inspect_ir(plan, family):
    role, phase_name = {
        "attention-warp-order": ("attn", "attention"),
        "gate-warp-order": ("gateup", "mma"),
        "head-packet-progress": ("head", "packet"),
        "head-warpgroup-order": ("head", "wgmma_rs"),
    }[family]
    nodes = [m for m in plan["macros"]
             if (role == "attn" and m["kind"] in ("attn_chunk", "attn_row", "attn_scores", "attn_values"))
             or (m["kind"] == "dense" and m["attrs"]["role"] == role)]
    if family == "head-packet-progress":
        records = []
        for m in nodes:
            sites = [i for i in m["insts"] if "admission" in i]
            if sites:
                assert [i["op"] for i in sites] == ["packet.copy.async", "packet.wait.ready"]
                assert sites[0]["admission"] == sites[1]["admission"]
                records.append(dict(id=m["id"], admission=sites[0]["admission"]))
        return nodes, records
    ordered = [m for m in nodes if m["attrs"].get("warp_order")]
    records = []
    for m in ordered:
        exits = [i for i in m["insts"] if "order_arrive" in i]
        entries = [i for i in m["insts"] if "order_wait" in i]
        assert len(exits) == len(entries) == 1
        assert entries[0]["order_wait"] == exits[0]["order_arrive"]
        records.append(dict(id=m["id"], phase=phase_name, start=entries[0]["op"],
                            end=exits[0]["op"], order=entries[0]["order_wait"]))
    return nodes, records


def binary(macro, ir):
    if macro["kind"] == "dense":
        spec = inst_dense.DenseSpec.from_attrs(macro["attrs"])
        lists = inst_dense.instruction_lists(spec)
        lists["dense"] = macro["insts"]
        lib = inst_dense.compile_many([spec], {spec: lists})
        name, path = "dense_" + lib.keys[spec], lib.path
    else:
        lib = donor.compile_many([macro], ir["model"], ir["batch"], ir["context"])
        name, path = "inst_0", lib.so
    code = inst_progress.sass(path, name)
    counts = Counter(i["op"] for i in code)
    receipt = dict(name=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    attrs = macro["attrs"]
    if attrs.get("warp_order"):
        phase = attrs["warp_order"]["phase"]
        expected = dict(qk="SHFL", softmax="MUFU.EX2", pv="FFMA", operand="PRMT",
                        issue="HGMMA" if attrs.get("atom") == "wgmma_rs" else "HMMA",
                        retire="WARPGROUP.DEPBAR")[phase]
        # A counted named wait has two operands. BAR.SYNC 0 for CTA scratch
        # and other barriers in the same kernel are irrelevant to this cut.
        spans = []
        start = None
        for index, op in enumerate(code):
            if op["op"].startswith("BAR.SYNC") and "," in op["args"]:
                start = index
            if start is not None and op["op"].startswith("BAR.AR"):
                enclosed = code[start+1:index]
                matches = [i for i in enclosed if i["op"].startswith(expected)]
                if phase in ("issue", "retire") and attrs.get("atom") == "wgmma_rs":
                    retired = any(i["op"].startswith("WARPGROUP.DEPBAR") for i in enclosed)
                    issued = any(i["op"].startswith("HGMMA") for i in enclosed)
                    if not issued or retired != (phase == "retire"):
                        matches = []
                if matches:
                    spans.append(dict(wait=code[start]["pc"], arrive=op["pc"],
                                      enclosed=[(i["pc"], i["op"]) for i in matches]))
                start = None
        if not spans:
            raise ValueError(f"{phase}: no counted wait/arrival span encloses {expected} in {path}")
        receipt["scopes"] = spans
    if attrs.get("a_stages") and attrs["role"] == "head":
        if not counts["UBLKCP.S.G"] or not any(k.startswith("HMMA.") for k in counts):
            raise ValueError("Missing bulk copy or compute atom")
        if attrs.get("packet_order") in inst_progress.PROGRESS_POLICIES:
            if not any("PHASECHK" in k and "TRYWAIT" not in k for k in counts):
                raise ValueError("Missing nonblocking readiness sample")
            receipt["calibration"] = inst_progress.calibration(
                inst_dense.DenseSpec.from_attrs(dict(attrs, packet_order=None)))
        receipt["synchronization"] = {k: v for k, v in counts.items() if k.startswith("SYNCS.")}
    return receipt


def next_round(probe, schedules, context):
    cases = [c for c in probe["cases"].values() if c.get("packet_readiness")]
    if len(cases) != 1 or not cases[0]["passed"] or cases[0]["schedule"] != schedules["progress"]:
        raise ValueError("Feedback needs a qualified probe of this exact strict progress schedule")
    if (probe["batch"], probe["sm"], probe["context"]) != (1, 90, context):
        raise ValueError("Mismatched packet observation workload")
    counts = Counter()
    for sample in cases[0]["packet_readiness"]:
        counts.update(sample)
    if not counts.total() or set(counts) != {"neither", "full_only", "consumers_only", "both"}:
        raise ValueError("Incomplete packet readiness histogram")
    names = ["incumbent", "progress", "selected"]
    if counts["both"]:
        names += ["progress-hint", "consumer-first", "producer-first"]
        reason = "Joint readiness observed. Compare strict and one-way priority against fixed grants."
    elif counts["consumers_only"]:
        names += ["full-then-issue", "progress-on-full"]
        reason = "Consumers requested incomplete packets. Sample after completion and isolate the timing change."
    else:
        names += ["producer-first"]
        reason = "No consumer requested service when sampled. Test the cost of granting producer priority."
    return {k: schedules[k] for k in names}, dict(counts=dict(counts), reason=reason, arms=names)


def run(args):
    ir = llama_program(json.loads(args.config.read_text()), 1, args.context)
    base = select(ir, args.base_profile, 90)
    plan = compile_program(ir, sm=90, schedule_profile=profile(ir, base, 90))
    shapes = {a["role"]: f"{a['rows']}x{a['cols']}" for m in plan["macros"]
              if m["kind"] == "dense" for a in [m["attrs"]]}
    out = {}
    for family in json.loads((HERE / "inst-warp-order-approaches.json").read_text()):
        name = family["id"]
        proposals, cases = {}, {}
        for arm, patch in family["variants"].items():
            schedule = patch_schedule(base, bind_shapes(patch, shapes))
            plan = compile_program(ir, sm=90, schedule_profile=profile(ir, schedule, 90))
            nodes, records = inspect_ir(plan, name)
            if not nodes or bool(records) != (arm != "free"):
                raise ValueError(f"{name}/{arm} did not realize its requested warp order")
            graph = semantic_graph(plan)
            if cases and graph != cases["free"]["graph_sha256"]:
                raise ValueError(f"{name}/{arm} also changed the logical work or macro connections")
            representative = next((m for m in nodes if m["attrs"].get("warp_order")), nodes[0])
            compiled = binary(representative, ir)
            proposals["incumbent" if arm == "free" else arm] = schedule
            cases[arm] = dict(graph_sha256=graph, macros=len(plan["macros"]), placements=records,
                              binary=compiled)
            print(f"{name}/{arm}   {len(records)} ordered macros", flush=True)
        if name == "head-packet-progress":
            proposals["selected"] = base
            save(args.output_dir / "progress-profile.json", profile(ir, proposals["progress-on-full"], 90))
            save(args.output_dir / "packet-probe.json", {"progress": proposals["progress"]})
            if args.probe:
                candidates, decision = next_round(read_json(args.probe), proposals, args.context)
                save(args.output_dir / "next-round.json", candidates)
                save(args.output_dir / "next-round-decision.json", decision)
        save(args.output_dir / f"{name}.json", proposals)
        out[name] = cases
    save(args.output_dir / "compiled.json.gz", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--base-profile", type=Path, help="Replay the comparisons from an archived control")
    ap.add_argument("--probe", type=Path, help="Use a packet readiness observation to emit the next round")
    ap.add_argument("--context", type=int, default=256)
    run(ap.parse_args())
