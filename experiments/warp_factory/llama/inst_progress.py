"""Compile progress-aware admission at the ready boundary of a two-slot SM90 packet ring."""

from dataclasses import replace
from functools import lru_cache
from graphlib import TopologicalSorter
from itertools import accumulate
import re
import subprocess


PROGRESS_POLICIES = ("progress", "progress_hint", "progress_on_full")
ADMISSION_POLICIES = (*PROGRESS_POLICIES, "producer_first", "consumer_first", "full_then_issue")


def progress(delays):
    """Remaining declared delay before each issue. Time spent blocked consumes none."""
    return tuple(reversed(tuple(accumulate(reversed(delays)))))


def priority(epoch, offset, remaining):
    return epoch + offset, -remaining


def task_offsets(seq):
    # Match the full-slot signal with its consumer. The return-credit edge
    # crosses iterations and must not reverse the task dependency.
    emitters, receivers = {}, {}
    roles = {"packet.copy.async": "producer", "packet.wait.ready": "consumer"}
    placements = {}
    for inst in seq:
        op, attrs = inst["op"], inst["attrs"]
        if op not in roles or attrs.get("iteration_distance") != 0:
            continue
        channel = attrs["channel"] + "_channel"
        if channel not in inst["inputs"]:
            raise ValueError("Missing dependency on the full packet channel")
        role = roles[op]
        placements[role] = inst["execution"]
        endpoints = emitters if op == "packet.copy.async" else receivers
        endpoints.setdefault(channel, set()).add(role)
    if set(placements) != {"producer", "consumer"} or placements["producer"] == placements["consumer"]:
        raise ValueError("Packet progress needs distinct producer and consumer roles")
    if not emitters or emitters.keys() != receivers.keys():
        raise ValueError("Incomplete forward packet edge")
    parents = {role: set() for role in placements}
    for channel, writers in emitters.items():
        for reader in receivers[channel]:
            parents[reader].update(writers)
    offsets = {}
    for role in TopologicalSorter(parents).static_order():
        offsets[role] = max((offsets[w] + 1 for w in parents[role]), default=0)
    return offsets


def sass(path, symbol):
    dump = subprocess.check_output(["cuobjdump", "--dump-sass", str(path)], text=True)
    section, = [f for f in dump.split("Function : ")[1:] if symbol in f.splitlines()[0]]
    if "EF_CUDA_SM90 " not in section:
        raise ValueError("Expected SM90 SASS")
    # SM90 uses the low four control bits at bit 105 of its 128-bit instruction.
    pattern = (r"/\*([\da-f]+)\*/\s+(?:@!?U?P\w+\s+)?([\w.]+)\s*([^;]*?);\s*"
               r"/\* 0x[\da-f]{16} \*/\s*/\* 0x([\da-f]{16}) \*/")
    return [dict(pc=int(pc, 16), op=op, args=args.strip(), delay=max(1, int(high, 16) >> 41 & 15))
            for pc, op, args, high in re.findall(pattern, section)]


def delay_intervals(code):
    # Use the fall-through, already-ready path in the unmodified binary.
    # From expected-byte declaration through bulk issue, and from completed
    # full-slot wait through the fourth MMA in the four-K packet.
    def interval(body):
        if not body or any(i["op"].startswith(("BRA", "JMP", "CALL", "RET", "EXIT"))
                           for i in body):
            raise ValueError("Unsupported branch inside the SM90 packet delay interval")
        d = [i["delay"] for i in body]
        return dict(pc=[body[0]["pc"], body[-1]["pc"]], delays=d, remaining=progress(d)[0])

    try:
        copy = next(j for j, i in enumerate(code) if i["op"] == "UBLKCP.S.G")
        expect = max(j for j in range(copy) if code[j]["op"] == "SYNCS.ARRIVE.TRANS64")
        mma = [j for j, i in enumerate(code) if i["op"].startswith("HMMA.")]
        if len(mma) < 4:
            raise ValueError("Missing four-K compute body")
        test = max(j for j in range(mma[0]) if "PHASECHK" in code[j]["op"])
        branch = next(j for j in range(test+1, mma[0]) if code[j]["op"].startswith("BRA"))
    except (ValueError, StopIteration) as exc:
        raise ValueError("Cannot identify SM90 packet delay intervals in this binary") from exc
    return {"producer": interval(code[expect:copy+1]), "consumer": interval(code[branch+1:mma[3]+1])}


@lru_cache(None)
def calibration(free):
    if __package__:
        from .inst_dense import compile_many
    else:
        from inst_dense import compile_many
    lib = compile_many([free])
    return dict(source=lib.manifest["source_sha256"],
                stages=delay_intervals(sass(lib.path, "dense_" + lib.keys[free])))


def annotate(spec, seq):
    offsets = task_offsets(seq)
    meta = dict(policy=spec.packet_order, task_offset=offsets, scope="cta.shared",
                tile_distance=1, producer_eligible="slot_empty",
                consumer_eligible=["all_consumer_warps_at_wait", "transaction_complete"])
    if spec.packet_order in PROGRESS_POLICIES:
        # With the one-way hint the consumers can pass the wait independently.
        # An already returned credit makes the producer's courtesy wait a no-op.
        if spec.packet_order == "progress_hint":
            meta["consumer_eligible"][0] = "all_consumer_warps_reached_wait"
        ref = calibration(replace(spec, packet_order=None))
        # packet.expect.bytes has issued before the loader samples readiness.
        # The consumers are still at admission, with their entire ready path ahead.
        stages = ref["stages"]
        d = {"producer": progress(stages["producer"]["delays"])[1],
             "consumer": stages["consumer"]["remaining"]}
        meta.update(remaining_delay=d, calibration_source=ref["source"])
        # Loader is issuing t+1 while consumers are admitting t. Both roles
        # increment their task ID per packet. Equal priority leaves loader first.
        favor_consumer = priority(0, offsets["consumer"], d["consumer"]) < priority(
            1, offsets["producer"], d["producer"])
    else:
        favor_consumer = spec.packet_order == "consumer_first"
    if spec.packet_order in ("full_then_issue", "progress_on_full"):
        meta["sample_after"] = "previous_transaction_complete"
    meta["favor_consumer"] = favor_consumer
    for inst in seq:
        if inst["op"] in ("packet.copy.async", "packet.wait.ready"):
            inst["admission"] = meta
