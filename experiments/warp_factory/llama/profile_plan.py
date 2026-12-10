"""Attribute an actual Llama decode CUDA graph with CUDA 13.0 CUPTI concurrent-kernel timestamps."""
import argparse
import ctypes
import dataclasses
import gzip
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from executor import DecodeProgram, Policy, build_library

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fixture import cache_digest, shared_prefix, token_ids


def build_tracer():
    source = HERE / "profile_activity.cu"
    nvcc = Path(shutil.which("nvcc")).resolve()
    cuda = nvcc.parent.parent
    key = hashlib.sha256(source.read_bytes() + subprocess.check_output([nvcc, "--version"])).hexdigest()[:24]
    dest = HERE.parents[2] / "build" / "warp_factory" / f"profile-{key}.so"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            target = Path(tmp) / dest.name
            subprocess.run([nvcc, "-O3", "-std=c++17", "-arch=sm_90a", "-shared", "-Xcompiler=-fPIC",
                            source, "-I"+str(cuda/"targets/x86_64-linux/include"), "-L"+str(cuda/"lib"),
                            "-lcupti", "-o", target], check=True)
            os.replace(target, dest)
    tr = ctypes.CDLL(str(dest))
    tr.snapshot.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_bool]
    tr.begin_trace.argtypes = [ctypes.c_char_p]
    tr.reason.restype = ctypes.c_char_p
    p = ctypes.c_void_p
    tr.reference_read.argtypes = [p, p, ctypes.c_size_t, ctypes.c_int, p]
    return tr


def check(tr, rc):
    if rc:
        raise RuntimeError(f"CUPTI {rc}: {tr.reason(rc)!r}")


def event_ms(launch):
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    a.record()
    launch()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)


def reference_bandwidth(tr):
    source = torch.randint(-(2**31), 2**31-1, (2**27,), dtype=torch.int32, device="cuda")
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    dest = torch.empty(16*sms*256, dtype=torch.int32, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream
    choices = []
    for multiplier in (4, 8, 16):
        blocks = sms * multiplier

        def read():
            rc = tr.reference_read(source.data_ptr(), dest.data_ptr(), source.nbytes, blocks, stream)
            if rc:
                raise RuntimeError(f"reference_read returned CUDA status {rc}")

        for _ in range(3):
            read()
        samples = [event_ms(read) for _ in range(9)]
        choices.append(dict(blocks=blocks, ms=samples, tbps=source.nbytes/statistics.median(samples)/1e9))
    return dict(input_bytes=source.nbytes, l2_bytes=torch.cuda.get_device_properties(0).L2_cache_size,
                checksum=dest[0].item(), variants=choices, tbps=max(r["tbps"] for r in choices))


def mark_nodes(program, tr):
    # These wrappers set host-only CUPTI metadata. They add zero CUDA nodes.
    # Captured operations outside these methods retain the framework label.
    state = {"phase": "framework", "norm": 0, "layer": -1}

    def mark(owner, method, get_label):
        original = getattr(owner, method)

        def wrapped(*args, **kwargs):
            if not torch.cuda.is_current_stream_capturing():
                return original(*args, **kwargs)
            if state["phase"] != "framework":
                return original(*args, **kwargs)
            label = get_label(*args, **kwargs)
            state["phase"] = label
            stream = torch.cuda.current_stream().cuda_stream
            check(tr,tr.snapshot(stream,label.encode(),True))
            try:
                return original(*args, **kwargs)
            finally:
                check(tr,tr.snapshot(stream,label.encode(),False))
                state["phase"] = "framework"
        setattr(owner, method, wrapped)

    def norm(*args, **kwargs):
        index = state["norm"]
        state["norm"] += 1
        state["layer"] = index // 2
        role = "final_norm" if index == 64 else ("input_norm", "post_attention_norm")[index % 2]
        return f'{state["layer"]}/{role}'

    def call(name, *args):
        if state["phase"] != "framework":
            return state["phase"]
        role = {"rope":"rope_cache", "rope_prefetch":"rope_cache", "gate":"silu", "gate_project":"gateup","fixed_gate":"gateup",
                "attention":"attention", "prefetch":"prefetch"}.get(name, name)
        return f'{state["layer"]}/{role}'

    mark(program, "norm", norm)
    mark(program, "dense", lambda action, *a, **k: f'{state["layer"]}/{action.name}')
    mark(program, "call", call)
    if program.attention_backend is not None:
        if getattr(program, "fused_rope", False):
            mark(program.attention_backend, "run_fused_rope", lambda *a, **k: f'{state["layer"]}/rope_attention')
        else:
            mark(program.attention_backend, "run", lambda *a, **k: f'{state["layer"]}/attention')

    return state


def weight_reads(w):
    if torch.is_tensor(w) or hasattr(w,"compact_k") or hasattr(w,"packets"):
        # A partitioned weight stores disjoint raw and compact fragments.
        return w.nbytes
    # Each fragment contains 256 BF16 values. Tagged inline loads the compact
    # planes before the fallback. Planar reads either compact or fallback.
    compact = w.low.nbytes + w.codes.nbytes
    if w.mode == 0:
        exceptions = w.fallback.nbytes // 512
        return compact + w.fallback.nbytes - exceptions*384 + w.exceptions.nbytes
    return compact + w.fallback.nbytes


def byte_model(program):
    amount = defaultdict(int)
    for weights in program.weights:
        for action, w in zip(program.plan, weights, strict=True):
            amount[action.name] += weight_reads(w)
    amount["lm_head"] = weight_reads(program.lm_head)
    # Logical unique K and V bytes, shared by four query heads per KV head.
    attention_role = "rope_attention" if getattr(program, "fused_rope", False) else "attention"
    amount[attention_role] = 32 * 2 * program.batch * 8 * program.seq * 128 * 2
    return dict(amount)


def intervals(rows):
    """Durations with at least one and at least two kernels resident, in ns."""
    points = defaultdict(int)
    for start, end in rows:
        if start <= 0 or end <= start:
            raise ValueError("Invalid CUPTI interval")
        points[start] += 1
        points[end] -= 1
    active = overlap = count = 0
    prev = min(points)
    for t, change in sorted(points.items()):
        if count:
            active += t-prev
        if count > 1:
            overlap += t-prev
        count += change
        prev = t
    return active, overlap


def summarize(path, program, bandwidth):
    rows = []
    for line in path.read_text().splitlines():
        start, end, graph, node, stream, label, name = line.split("\t")
        layer = None
        if "/" in label:
            idx, role = label.split("/", 1)
            layer = int(idx)
        elif label == "framework":
            if "indexSelect" in name:
                role = "embedding"
            elif "reduce" in name:
                role = "argmax"
            elif "Cat" in name or "cat" in name:
                role = "concat"
            else:
                raise ValueError(f"Unattributed framework node {name}")
        else:
            raise ValueError(f"Unattributed node {node} ({label}): {name}")
        rows.append(dict(start=int(start), end=int(end), graph=int(graph), node=int(node),
                         stream=int(stream), role=role, layer=layer, name=name))
    if not rows or len({r["graph"] for r in rows}) != 1 or len({r["node"] for r in rows}) != len(rows):
        raise ValueError(f"Expected exactly one complete graph replay; found {len(rows)} records")
    phases = defaultdict(list)
    layers = defaultdict(list)
    for r in rows:
        phases[r["role"]].append((r["start"],r["end"]))
        layers[r["layer"],r["role"]].append((r["start"],r["end"]))
    attention_roles = ("rope_attention",) if getattr(program, "fused_rope", False) else ("rope_cache", "attention")
    for role in ("input_norm", "qkv", *attention_roles, "out", "post_attention_norm", "gateup", "down"):
        if any((i, role) not in layers for i in range(32)):
            raise ValueError(f"Incomplete 32-layer phase {role}")
    if any(role not in phases for role in ("embedding","final_norm","lm_head","argmax")):
        raise ValueError("Missing embedding or final decode stage")
    reads = byte_model(program)
    stats = {}
    for role, spans in phases.items():
        ns, _ = intervals(spans)
        stats[role] = dict(nodes=len(spans), active_us=ns/1e3)
        if role in reads:
            stats[role].update(single_pass_bytes=reads[role], tbps=reads[role]/ns/1e3,
                               empirical_stream_us=reads[role]/bandwidth/1e6)
    all_spans = [(r["start"],r["end"]) for r in rows]
    active, overlap = intervals(all_spans)
    earliest = min(a for a,_ in all_spans)
    hull = max(b for _,b in all_spans) - earliest
    pdl = []
    for i in range(32):
        producer = layers[i,"post_attention_norm"][0]
        consumer = min(layers[i,"gateup"])
        pdl.append(max(0, min(producer[1],consumer[1])-max(producer[0],consumer[0])) / 1e3)
    return dict(nodes=len(rows), hull_us=hull/1e3, active_union_us=active/1e3, idle_inside_hull_us=(hull-active)/1e3,
                concurrent_us=overlap/1e3, phase_stats=stats, norm_gate_overlap_us=pdl)


def archive_traces(output, paths):
    header = b"case\tstart_ns\tend_ns\texec_graph_id\tgraph_node_id\tstream_id\tlayer_or_framework_and_role\tmangled_kernel_name\n"
    content = bytearray(header)
    for path in sorted(paths):
        prefix = path.stem.encode() + b"\t"
        for line in path.read_bytes().splitlines(keepends=True):
            content.extend(prefix + line)
    data = gzip.compress(content, mtime=0)
    dest = output.with_suffix(".tsv.gz")
    dest.write_bytes(data)
    return dict(file=dest.name, sha256=hashlib.sha256(data).hexdigest())


@torch.inference_mode()
def run(args):
    tr = build_tracer()
    check(tr,tr.attach())
    torch.manual_seed(8711)
    bw = reference_bandwidth(tr)
    print(f'Read-only stream {bw["tbps"]:.3f} TB/s', flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"":"cuda"},
                local_files_only=True, attn_implementation="sdpa").eval()
    lib = build_library()
    tuning = json.loads(args.tuning.read_text()) if args.tuning else {}
    tuning = tuning.get("tuning",tuning)
    result = dict(tuning=tuning, gpu=torch.cuda.get_device_name(), uuid=str(torch.cuda.get_device_properties(0).uuid),
                  torch=torch.__version__, checkpoint=args.model.name, bandwidth=bw, records=[])
    trace_paths = []
    for batch in args.batches:
        ids = token_ids(batch,args.context).cuda()
        cache = model(ids[:,:-1], use_cache=True, logits_to_keep=1).past_key_values
        layers = [(l.keys,l.values) for l in cache.layers]
        if args.prefix_cache_dir:
            saved = shared_prefix(args.prefix_cache_dir,args.model.name,ids.cpu(),layers)
            layers = [(k.to(ids.device),v.to(ids.device)) for k,v in saved]
        prefix_hash = cache_digest(layers)
        for plan in args.plans:
            program = DecodeProgram(model, [k for k,v in layers], [v for k,v in layers],
                        args.context-1, policy=Policy(dense_backend=args.backend), library=lib,
                        tuning=tuning.get(str(batch),{}), attention=args.attention,
                        attention_shape=args.attention_shape, norm_threads=args.norm_threads,stage_norm=args.stage_norm,
                        rotary_prefetch_percent=args.rotary_prefetch_percent,gate_stages=args.gate_stages,
                        gate_b_fragments=args.gate_b_fragments,
                        fuse_gate=plan in ("fused","pdl"), pdl=plan=="pdl")
            tr.reset_labels()
            mark_nodes(program,tr)
            program.capture(ids[:,-1])
            for _ in range(4):
                program.graph.replay()
            torch.cuda.synchronize()
            plain = [event_ms(program.graph.replay) for _ in range(9)]
            tsv = args.trace_dir / f"B{batch}-{plan}.tsv"
            check(tr,tr.begin_trace(os.fsencode(tsv)))
            traced_ms = event_ms(program.graph.replay)
            check(tr,tr.end_trace())
            data = summarize(tsv,program,bw["tbps"])
            trace_paths.append(tsv)
            result["raw_trace"] = archive_traces(args.output,trace_paths)
            row = dict(batch=batch, context=args.context, plan=plan, attention=args.attention,
                       attention_shape=args.attention_shape,norm_threads=args.norm_threads,stage_norm=args.stage_norm,
                       prefix_kv_sha256=prefix_hash,rotary_prefetch_percent=args.rotary_prefetch_percent,
                       gate_stages=args.gate_stages,gate_b_fragments=args.gate_b_fragments,
                       dense=[dataclasses.asdict(a) for a in (*program.plan,program.head)],
                       untraced_ms=plain, traced_ms=traced_ms, tokens=program.tokens.tolist(),
                       pdl_edges=getattr(program,"pdl_edges",0), **data)
            result["records"].append(row)
            args.output.write_text(json.dumps(result,indent=2)+"\n")
            print(f'B{batch} {plan} {row["nodes"]} nodes, active {row["active_union_us"]:.1f} us, '
                  f'idle {row["idle_inside_hull_us"]:.1f} us, overlap {row["concurrent_us"]:.1f} us',flush=True)
            del program
            import gc
            gc.collect()
            torch.cuda.empty_cache()
        del cache


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=[1,8])
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--backend", choices=["mma","packed","stream","torch"], default="packed")
    parser.add_argument("--attention", choices=["local","row","chunk","separate","fused-rope","torch-flash","torch-cudnn"], default="chunk")
    parser.add_argument("--prefix-cache-dir",type=Path)
    parser.add_argument("--norm-threads",type=int,choices=(0,128,256,512),default=0)
    parser.add_argument("--stage-norm",action="store_true")
    parser.add_argument("--attention-shape")
    parser.add_argument("--rotary-prefetch-percent",type=int,default=0)
    parser.add_argument("--gate-stages",type=int,default=0)
    parser.add_argument("--gate-b-fragments",action="store_true")
    parser.add_argument("--plans", nargs="+", choices=["ordinary","fused","pdl"], default=["ordinary","fused","pdl"])
    parser.add_argument("--tuning", type=Path, help="Per-batch tuning policy, or a saved profile JSON containing its tuning policy")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace-dir", type=Path, required=True)
    args = parser.parse_args()
    args.trace_dir.mkdir(parents=True,exist_ok=True)
    run(args)
