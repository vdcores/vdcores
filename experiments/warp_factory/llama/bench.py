"""Measure the generated decode graph on each row of the shared request fixture."""

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch
from transformers import AutoModelForCausalLM

from executor import DecodeProgram, PersistentProgram, Policy, build_library

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fixture import cache_digest, shared_prefix, token_ids


@torch.inference_mode()
def benchmark(args):
    library = build_library()
    cuda_library_digest = hashlib.sha256(Path(library._name).read_bytes()).hexdigest()
    source_digest = hashlib.sha256(Path(__file__).with_name("actions.cu").read_bytes()).hexdigest()
    device = torch.cuda.get_device_properties(0)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": "cuda"},
        local_files_only=True,
        attn_implementation="sdpa",
    ).eval()
    rows = []
    tune = json.loads(args.tuning.read_text()) if args.tuning else {}
    base_args=args
    graph_keys = {"backend","warps","splits","separate","separate_residual","attention","attention_shape","attention_b_fragments",
                  "fuse_gate","pdl","early_qkv","pdl_lead","gate_stages","gate_b_fragments",
                  "norm_threads","stage_norm","fp32_norm","norm_fragments","collect_norm","argmax_chunk",
                  "lane_repair","planar_lane_repair","prefetch_out","rotary_prefetch_percent",
                  "persistent","blocks_per_sm","queue_chunk","queue_mask"}
    for batch in base_args.batches:
        if base_args.from_plan:
            graph=tune.get(str(batch),{}).get("graph")
            if not isinstance(graph,dict) or not graph or set(graph)-graph_keys:
                raise ValueError(f"Missing or invalid graph field in the B{batch} policy")
            args=argparse.Namespace(**(vars(base_args)|graph))
        ids = token_ids(batch, args.context, args.fixture_seed)
        device_ids = ids.cuda()
        prefix = model(device_ids[:, :-1], use_cache=True, logits_to_keep=1)
        cache = prefix.past_key_values
        layers = [(l.keys, l.values) for l in cache.layers]
        if getattr(args, "prefix_cache_dir", None):
            saved = shared_prefix(args.prefix_cache_dir, args.model.name, ids, layers)
            layers = [(k.to(device_ids.device), v.to(device_ids.device)) for k, v in saved]
        prefix_digest = cache_digest(layers)
        reference = model(device_ids, use_cache=False, logits_to_keep=1, output_hidden_states=True)
        expected = reference.logits[:, -1].float()
        expected_norm = reference.hidden_states[-1][:, -1].float()
        del reference
        policy = Policy(
            args.warps, args.splits, not args.separate, args.backend, not args.separate_residual
        )
        backend = PersistentProgram if args.persistent else DecodeProgram
        placement = (
            dict(
                blocks_per_sm=args.blocks_per_sm,
                queue_mask=args.queue_mask,
                queue_chunk=args.queue_chunk,
            )
            if args.persistent
            else {}
        )
        program = backend(
            model,
            [k for k, v in layers],
            [v for k, v in layers],
            args.context - 1,
            policy=policy,
            library=library,
            tuning=tune.get(str(batch), {}),
            attention=args.attention,
            fuse_gate=args.fuse_gate,
            pdl=args.pdl,
            prefetch_out=args.prefetch_out,
            rotary_prefetch_percent=args.rotary_prefetch_percent,
            profile_layer=args.profile_layer,
            collect_norm=args.collect_norm,
            norm_threads=args.norm_threads,
            pdl_lead=args.pdl_lead,
            early_qkv=args.early_qkv,
            gate_b_fragments=args.gate_b_fragments,
            stage_norm=args.stage_norm,
            fp32_norm=args.fp32_norm,
            attention_shape=args.attention_shape,
            attention_b_fragments=args.attention_b_fragments,
            argmax_chunk=args.argmax_chunk,
            gate_stages=args.gate_stages,
            lane_repair=args.lane_repair,
            planar_lane_repair=args.planar_lane_repair,
            norm_fragments=args.norm_fragments,
            **placement,
        )
        del layers, cache, prefix
        program.capture(device_ids[:, -1])
        torch.cuda.synchronize()
        samples = []
        all_steps_pass = True
        first_digest=None
        for replay in range(args.warmup + args.repeats):
            start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            program.graph.replay()
            stop.record()
            stop.synchronize()
            ms = start.elapsed_time(stop)
            actual = program.logits.float()
            error = ((actual - expected).abs().mean(1) / expected.abs().mean(1)).tolist()
            normalized = program.normalized.float()
            norm_error = (
                (normalized - expected_norm).abs().mean(1) / expected_norm.abs().mean(1)
            ).tolist()
            predicted = program.tokens.tolist()
            reference_ids = expected.argmax(-1).tolist()
            consistent = predicted == actual.argmax(-1).tolist()
            ok = consistent and predicted == reference_ids and max(error) <= 0.10 and max(norm_error) <= 0.05
            witness={}
            if args.check_replays:
                def digest(t):
                    data=t.contiguous().view(torch.uint8).cpu().numpy().tobytes()
                    return hashlib.sha256(data).hexdigest()
                kv=torch.stack((program.keys[:,:,:,-1],program.values[:,:,:,-1]),dim=1).cpu()
                digests={"logits":digest(program.logits),"norm":digest(program.normalized),
                         "append_kv":[digest(layer) for layer in kv]}
                if first_digest is None:first_digest=digests
                changed=[l for l,(left,right) in enumerate(zip(first_digest["append_kv"],digests["append_kv"])) if left!=right]
                witness={"matches_first_replay":first_digest==digests,"first_changed_kv_layer":min(changed,default=None),**digests}
                ok &= witness["matches_first_replay"]
            all_steps_pass &= ok
            marks = list(program.phase_markers.items())
            phase_us = {
                name: left.elapsed_time(right) * 1000
                for (_, left), (name, right) in zip(marks, marks[1:])
            }
            samples.append(
                dict(
                    warmup=replay < args.warmup,
                    milliseconds=ms,
                    ids=predicted,
                    argmax_consistent=consistent,
                    logits_relative_mae=error,
                    norm_relative_mae=norm_error,
                    passed=ok,
                    phase_us=phase_us,
                    replay_witness=witness,
                )
            )
        top = expected.topk(2, dim=-1)
        candidate_top = program.logits.float().topk(2, dim=-1)
        result = dict(
            batch=batch,
            context=args.context,
            prefix_kv_sha256=prefix_digest,
            prefix_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
            source_sha256=source_digest,
            cuda_library_sha256=cuda_library_digest,
            cuda_library=Path(library._name).name,
            gpu_uuid=str(device.uuid),
            expected=reference_ids,
            expected_top2=top.indices.tolist(),
            expected_margin=(top.values[:, 0] - top.values[:, 1]).tolist(),
            candidate_top2=candidate_top.indices.tolist(),
            candidate_margin=(candidate_top.values[:, 0] - candidate_top.values[:, 1]).tolist(),
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
            model=args.model.name,
            policy=dataclasses.asdict(policy),
            persistent=args.persistent,
            blocks=getattr(program, "blocks", None),
            queue_mask=args.queue_mask,
            queue_chunk=args.queue_chunk,
            attention=args.attention,
            attention_shape=args.attention_shape,
            attention_b_fragments=args.attention_b_fragments,
            argmax_chunk=args.argmax_chunk,
            gate_stages=args.gate_stages,
            lane_repair=args.lane_repair,
            planar_lane_repair=args.planar_lane_repair,
            norm_fragments=args.norm_fragments,
            early_qkv=args.early_qkv,
            gate_b_fragments=args.gate_b_fragments,
            stage_norm=args.stage_norm,
            fp32_norm=args.fp32_norm,
            pdl_lead=args.pdl_lead,
            norm_threads=args.norm_threads,
            collect_norm=args.collect_norm,
            profile_layer=args.profile_layer,
            prefetch_out=args.prefetch_out,
            rotary_prefetch_percent=args.rotary_prefetch_percent,
            fused_gate=args.fuse_gate,
            pdl_edges=getattr(program, "pdl_edges", 0),
            per_layer=[dataclasses.asdict(a) for a in program.plan],
            head=dataclasses.asdict(program.head),fixture_seed=args.fixture_seed,
            gate_by_layer=tune.get(str(batch),{}).get("gate_by_layer",{}),
            passed=all_steps_pass,
            records=samples,
            median_ms=statistics.median(s["milliseconds"] for s in samples if not s["warmup"]),
        )
        providers = {name:getattr(program,name,None) for name in ("packet_lib","bulk_lib","fp32_lib")}
        for name in ("norm_backend","attention_backend"):
            providers[name] = getattr(getattr(program,name,None),"lib",None)
        result["kernel_libraries"]={name:hashlib.sha256(Path(lib._name).read_bytes()).hexdigest()
            for name,lib in providers.items() if lib is not None}
        if args.attention=="torch-cudnn":
            result["cudnn_version"] = torch.backends.cudnn.version()
        if program.packed is not None:
            result["packed_library_sha256"] = hashlib.sha256(
                Path(program.packed_lib._name).read_bytes()
            ).hexdigest()
            result["encoded_weight_bytes"] = (
                sum(w.nbytes for l in program.weights for w in l) + program.lm_head.nbytes
            )
        rows.append(result)
        print(
            f"B={batch} {result['median_ms']:.4f} ms ids={predicted} expected={reference_ids} "
            f"worst logits MAE {max(error):.4f} passed={all_steps_pass}",
            flush=True,
        )
        args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
        del program
        torch.cuda.empty_cache()
    return all(row["passed"] for row in rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attention-b-fragments",action="store_true",
                        help="Write shaped FlashInfer merge results directly into the output projection B operand layout")
    parser.add_argument("--rotary-prefetch-percent",type=int,default=0,
                        help="Percentage of each output weight plane prefetched by retiring rotary CTAs")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--prefix-cache-dir", type=Path, help="Share exact prefill tensors across runs"
    )
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--fixture-seed",type=int,default=791)
    parser.add_argument("--batches", nargs="+", type=int, default=list(range(1, 9)))
    parser.add_argument(
        "--backend",
        choices=["mma", "stream", "packed", "partitioned", "bulk", "packet", "torch"],
        default="mma",
    )
    parser.add_argument(
        "--stage-norm",
        action="store_true",
        help="Stage the fixed BF16 RMS operands in CTA shared memory",
    )
    parser.add_argument(
        "--norm-threads",
        type=int,
        choices=(0, 128, 256, 512),
        default=0,
        help="0/128 use original/fixed VDCores BF16 RMS; 256/512 use FlashInfer FP32 RMS",
    )
    parser.add_argument(
        "--collect-norm",
        action="store_true",
        help="Fuse split-K residual retirement with the next RMSNorm",
    )
    parser.add_argument(
        "--profile-layer", type=int, help="Instrument one layer with external timing events"
    )
    parser.add_argument(
        "--prefetch-out", type=int, default=0, help="Overlapping output-weight prefetch CTA count"
    )
    parser.add_argument(
        "--gate-b-fragments",
        action="store_true",
        help="Write SiLU output directly in the Down warp MMA B layout",
    )
    parser.add_argument("--fuse-gate", action="store_true")
    parser.add_argument(
        "--pdl-lead",
        choices=(0, 1, 4, 8),
        type=int,
        default=0,
        help="MMA A fragments retained across dependency acquisition",
    )
    parser.add_argument(
        "--early-qkv",
        action="store_true",
        help="Stage QKV weights into shared memory before input RMS completes",
    )
    parser.add_argument("--pdl", action="store_true")
    parser.add_argument("--argmax-chunk",type=int,choices=(0,256,1024,2048,4096,8192),default=0)
    parser.add_argument("--persistent", action="store_true")
    parser.add_argument(
        "--queue-mask",
        type=int,
        default=0,
        help="Global tile queues for persistent QKV/out/GateUp/Down/head (bits 0..4)",
    )
    parser.add_argument("--queue-chunk", choices=(1, 4, 8), type=int, default=1)
    parser.add_argument("--blocks-per-sm", type=int, default=0)
    parser.add_argument(
        "--gate-stages",
        choices=[0, 1, 2, 4, 8],
        type=int,
        default=0,
        help="Fixed unsplit Gate/Up register lookahead",
    )
    parser.add_argument("--norm-fragments",choices=["none","qkv","gate","both"],default="none",help="Emit normalized rows in consumer MMA B order")
    parser.add_argument("--planar-lane-repair",action="store_true",help="Repair individual exceptional lanes in planar mode-0 weights")
    parser.add_argument("--lane-repair",action="store_true",help="Repair individual exceptional lanes in packet weights")
    parser.add_argument("--attention-shape", help="Fused FlashInfer attention geometry")
    parser.add_argument(
        "--attention",
        choices=["local", "row", "chunk", "separate", "fused-rope", "torch-flash", "torch-cudnn"],
        default="local",
    )
    parser.add_argument("--warps", type=int, default=8)
    parser.add_argument("--splits", type=int, default=1)
    parser.add_argument("--separate", action="store_true")
    parser.add_argument("--separate-residual", action="store_true")
    parser.add_argument("--fp32-norm",action="store_true",help="FP32 sum, scale and affine with a single BF16 output rounding")
    parser.add_argument("--from-plan",action="store_true",help="Read per-batch graph decisions from the tuning document")
    parser.add_argument("--check-replays",action="store_true",help="Require and record bitwise identical logits, normalized output and all appended KV across replays")
    parser.add_argument("--tuning", type=Path)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.argmax_chunk and args.persistent:
        parser.error("The cooperative kernel already owns greedy reduction")
    if args.queue_mask and not args.persistent:
        parser.error("Global tile queues require the cooperative megakernel")
    if args.warmup < 0 or args.repeats < 1:
        parser.error("Require nonnegative warmup and positive repeats")
    sys.exit(0 if benchmark(args) else 1)
