"""Interleave full-model cuDNN graphs with different rotary CTA L2 prefetch coverage."""
import argparse
import hashlib
import json
import os
import random
import statistics
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from executor import DecodeProgram, Policy, build_library
from profile_plan import (archive_traces, build_tracer, cache_digest, check, event_ms, mark_nodes, shared_prefix,
                          summarize, token_ids)


@torch.inference_mode()
def measure(args):
    library = build_library()
    tracer = build_tracer()
    check(tracer,tracer.attach())
    model = AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.bfloat16,
                    device_map={"":"cuda"},local_files_only=True,attn_implementation="sdpa").eval()
    tuning = json.loads(args.tuning.read_text())
    result = dict(gpu=torch.cuda.get_device_name(),uuid=str(torch.cuda.get_device_properties(0).uuid),
                  checkpoint=args.model.name,torch=torch.__version__,gate_stages=args.gate_stages,
                  gate_b_fragments=args.gate_b_fragments, attention="torch-cudnn",norm_threads=128,stage_norm=True,
                  library_sha256=hashlib.sha256(Path(library._name).read_bytes()).hexdigest(),
                  tuning=tuning,records=[])
    trace_paths=[]
    for batch in args.batches:
        ids = token_ids(batch,256)
        device_ids = ids.cuda()
        cache = model(device_ids[:,:-1],use_cache=True,logits_to_keep=1).past_key_values
        saved=shared_prefix(args.prefix_cache_dir,args.model.name,ids,[(l.keys,l.values) for l in cache.layers])
        diag = model(device_ids,use_cache=False,logits_to_keep=1,output_hidden_states=True)
        logits_ref,hidden_ref=diag.logits[:,-1].float(),diag.hidden_states[-1][:,-1].float()
        del cache,diag
        program=DecodeProgram(model,[k.cuda() for k,v in saved],[v.cuda() for k,v in saved],255,library=library,
                      policy=Policy(dense_backend="packed"), tuning=tuning[str(batch)],attention="torch-cudnn",
                      norm_threads=128,stage_norm=True,pdl=True,fuse_gate=True,gate_stages=args.gate_stages,
                      gate_b_fragments=args.gate_b_fragments)
        state=mark_nodes(program,tracer)
        records,graphs={},{}
        baseline=None
        control_repeat_changes=[]
        for percent in args.percent:
            # Keep each immutable captured graph and its outputs alive. The
            # new graph uses exactly the same packed weights and physical K/V.
            program.graph=None
            state.update(norm=0,layer=-1)
            tracer.reset_labels()
            program.configure_rotary_prefetch(percent)
            program.capture(device_ids[:,-1])
            g=program.graph
            program.keys[:,:,:,-1].fill_(float("nan"))
            program.values[:,:,:,-1].fill_(float("nan"))
            g.replay()
            if not torch.equal(program.tokens,logits_ref.argmax(-1)):
                raise AssertionError(f"Greedy ID mismatch B{batch} {percent}%")
            logits_err=((program.logits.float()-logits_ref).abs().mean(-1)/logits_ref.abs().mean(-1)).max().item()
            hidden_err=((program.normalized.float()-hidden_ref).abs().mean(-1)/hidden_ref.abs().mean(-1)).max().item()
            if logits_err>.10 or hidden_err>.05:
                raise AssertionError(f"HF comparison failed B{batch} {percent}%")
            data=(program.logits,program.normalized,program.keys[:,:,:,-1],program.values[:,:,:,-1])
            if baseline is None:
                baseline=[v.clone() for v in data]
                for _ in range(8):
                    g.replay()
                    control_repeat_changes.append([int((a!=b).sum()) for a,b in zip(baseline,data,strict=True)])
            counts=[int((a!=b).sum()) for a,b in zip(baseline,data,strict=True)]
            if any(counts) and not any(any(v) for v in control_repeat_changes):
                raise AssertionError(f"Outputs differ despite a bitwise-stable baseline: {counts}")
            for _ in range(5):
                g.replay()
            torch.cuda.synchronize()
            tsv=args.trace_dir/f"B{batch}-{percent}.tsv"
            check(tracer,tracer.begin_trace(os.fsencode(tsv)))
            g.replay()
            torch.cuda.synchronize()
            check(tracer,tracer.end_trace())
            # The stage union and gaps require no bandwidth estimate.
            trace=summarize(tsv,program,1.0)
            trace_paths.append(tsv)
            phase_stats=trace["phase_stats"]
            roles=("rope_cache","attention","out")
            stage_us={k:phase_stats[k]["active_us"] for k in roles}
            graphs[percent]=(g,program.logits,program.normalized,program.tokens)
            records[percent]=dict(percent=percent,median_ms=None,samples_ms=[],nodes=trace['nodes'],
                         pdl_edges=program.pdl_edges, traced_hull_us=trace["hull_us"],stage_us=stage_us,
                         traced_active_us=trace["active_union_us"],traced_gaps_us=trace["idle_inside_hull_us"],
                         prefetched_bytes_per_layer=[sum(p.bytes) for p in program.rotary_ranges],
                         initial_control_difference_counts=counts,tokens=program.tokens.tolist(),logits_relative_mae=logits_err,normalized_relative_mae=hidden_err,qualified=True)
            print(f"B{batch} {percent}% stage {stage_us}",flush=True)
        rng=random.Random(104)
        for repeat in range(args.repeats+3):
            order=list(graphs)
            rng.shuffle(order)
            for percent in order:
                ms=event_ms(graphs[percent][0].replay)
                if repeat>=3:
                    rec=records[percent]
                    rec["samples_ms"].append(ms)
                    _,logits,normalized,tokens=graphs[percent]
                    le=((logits.float()-logits_ref).abs().mean(-1)/logits_ref.abs().mean(-1)).max().item()
                    he=((normalized.float()-hidden_ref).abs().mean(-1)/hidden_ref.abs().mean(-1)).max().item()
                    rec["logits_relative_mae"]=max(rec["logits_relative_mae"],le)
                    rec["normalized_relative_mae"]=max(rec["normalized_relative_mae"],he)
                    rec["qualified"] &= torch.equal(tokens,logits_ref.argmax(-1)) and le<=.10 and he<=.05
        for record in records.values():
            record["median_ms"]=statistics.median(record["samples_ms"])
        winner=min((p for p in graphs if p),key=lambda p:records[p]["median_ms"])
        heldout={0:[],winner:[]}
        test_rng=random.Random(389)
        for _ in range(args.repeats):
            order=[0,winner]
            test_rng.shuffle(order)
            for p in order:
                heldout[p].append(event_ms(graphs[p][0].replay))
        delta=[a-b for a,b in zip(heldout[0],heldout[winner],strict=True)]
        bootstrap=sorted(statistics.median(test_rng.choices(delta,k=len(delta))) for _ in range(4000))
        output=dict(batch=batch,context=256,prefix_kv_sha256=cache_digest(saved),results=list(records.values()),
                    zero_control_replay_difference_counts=control_repeat_changes,
                    holdout=dict(selected_percent=winner,samples_ms=heldout,
                                 median_paired_saving_ms=statistics.median(delta),
                                 bootstrap95_ms=[bootstrap[100],bootstrap[3899]]))
        result["raw_trace"]=archive_traces(args.output,trace_paths)
        print(f"Held-out 0 vs {winner}% median paired saving {statistics.median(delta)*1000:.1f} us",flush=True)
        result['records'].append(output)
        args.output.write_text(json.dumps(result,indent=2)+"\n")
        print("Full step",{p:round(r["median_ms"],4) for p,r in records.items()},flush=True)
        del baseline,data,program,graphs,g,saved


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--tuning",type=Path,required=True)
    p.add_argument("--prefix-cache-dir",type=Path,required=True)
    p.add_argument("--trace-dir",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--batches",nargs="+",type=int,default=[8])
    p.add_argument("--percent",nargs="+",type=int,default=[0,2,5,10,20,35,50,75,100])
    p.add_argument("--repeats",type=int,default=21)
    p.add_argument("--gate-stages",type=int,default=4)
    p.add_argument("--gate-b-fragments",action="store_true")
    args=p.parse_args()
    if len(args.percent)<2 or args.percent[0]!=0 or len(set(args.percent))!=len(args.percent) or not all(0<=v<=100 for v in args.percent):
        p.error("Start the unique 0..100 coverage list with the unmodified zero-coverage control")
    args.trace_dir.mkdir(parents=True,exist_ok=True)
    measure(args)
