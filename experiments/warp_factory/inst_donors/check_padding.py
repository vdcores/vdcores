"""Verify and time direct MMA-B producers with once-initialized padding for B=2..7."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import random
import statistics
import sys

import torch

from check import macro
from lower import ATT, MERGE, NORM, ROPE, HERE, compile_many
sys.path.insert(0,str(HERE.parent))
sys.path.insert(0,str(HERE.parent/"llama"))
import inst_dense
import packed
import packed_packet
from inst_runtime import CompiledProgram, lane_weight


def spec(b,d):
    return inst_dense.DenseSpec(16,32*d,b,warps=4,depth=4,input_fragments=True)


def build(b,d):
    model=dict(hidden=32*d,intermediate=14336 if d==128 else 8192,heads=32,kv_heads=8,head_dim=d,eps=1e-5)
    ms={}
    for mode,pad in (("every",False),("once",True)):
        attrs=dict(out_layout="mma-B",padding_initialized=pad)
        att=dict(x=16,y=4,z=4,t=16)
        for k,op,ins,extra in (("norm",NORM,"x gamma",dict(stage_norm=True)),
                               ("attn_merge",MERGE,"po md",att),
                               ("attn_row",ROPE+ATT+MERGE,"joined cos sin k v",dict(fused_rope=True,**att))):
            n=k+"_"+mode
            outputs="k v "+n if k=="attn_row" else n
            ms[n]=macro(n,k,op,ins,outputs,**attrs,**extra)
    return ms,compile_many(ms.values(),model,b,256)


def timed(graphs,rounds,count,chain):
    rng=random.Random(771)
    result={n:[] for n in graphs}
    for g in graphs.values():g.replay()
    torch.cuda.synchronize()
    for _ in range(rounds):
        order=list(graphs)
        rng.shuffle(order)
        for n in order:
            a,z=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(count):graphs[n].replay()
            z.record();z.synchronize()
            result[n].append(a.elapsed_time(z)*1000/(count*chain))
    return result


@torch.inference_mode()
def check(b,d,library,reader,args):
    ms,lib=library
    h=32*d
    def bf(*shape):return torch.randn(*shape,device="cuda",dtype=torch.bfloat16)
    data=dict(x=bf(b,h),gamma=bf(h),joined=bf(b,48,d),cos=bf(d),sin=bf(d),
              k=bf(b,8,256,d),v=bf(b,8,256,d),
              po=torch.randn(b,32,4,d,device="cuda"),md=torch.randn(b,32,4,2,device="cuda"))
    data["md"][...,1].abs_().add_(2.)
    for n in ms:data[n]=torch.empty(8,h,device="cuda",dtype=torch.bfloat16)
    def slots(t):return t.view(h//16,8,4,2,2)
    def unpack(t):return slots(t).permute(1,0,3,2,4).reshape(8,h)
    def call(n):lib.run(ms[n],data,torch.cuda.current_stream().cuda_stream)
    # Probe all positions for stable padding. Full outputs are also consumed by
    # the actual warp-instruction MMA reader with sixteen independent one-hot rows.
    columns=torch.randperm(h,device="cuda")[:16]
    weights=torch.zeros(16,h,device="cuda",dtype=torch.bfloat16)
    weights[torch.arange(16,device="cuda"),columns]=1
    native_weights=packed_packet.prepare_from_dense(packed.build_library(),lane_weight([weights],False),4,lane_repair=True)
    dense_output=bf(b,16)
    for n in ms:
        if n.endswith("_once"):
            data[n].fill_(157)
            call(n)
            assert (slots(data[n])[:,b:]==157).all().item()
            slots(data[n])[:,b:].zero_()
    graphs={}
    for n in ms:
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(args.chain):call(n)
        graphs[n]=g
    for _ in range(args.checks):
        for n in ("x","gamma","joined","po"):data[n].normal_()
        for n,g in graphs.items():
            if n.endswith("_every"):data[n].fill_(157)
            else:slots(data[n])[:,:b].fill_(float("nan"))
            g.replay()
        for kind in ("norm","attn_merge","attn_row"):
            every=data[kind+"_every"]
            once=data[kind+"_once"]
            torch.testing.assert_close(once,every,rtol=0,atol=0)
            assert slots(once)[:,b:].count_nonzero().item()==0
            logical=unpack(every)[:b]
            reader.project(spec(b,d),native_weights,once,dense_output)
            torch.testing.assert_close(dense_output,logical[:,columns],rtol=0,atol=0)
    # Verify allocation-time setup for an externally provided physical tensor
    # through the public runtime. Its active cells must survive construction.
    m=dict(ms["norm_once"],id=0,incoming=[])
    model=dict(hidden=h,intermediate=14336 if d==128 else 8192,heads=32,kv_heads=8,head_dim=d,eps=1e-5)
    values={n:dict(shape=list(data[n].shape),dtype="bf16",role="input") for n in m["inputs"]}
    values["norm_once"]=dict(shape=[8,h],dtype="bf16",role="temp",layout="mma-B")
    plan=dict(macros=[m],values=values,outputs={"y":"norm_once"},batch=b,context=256,model=model)
    public=torch.full_like(data["norm_once"],157)
    runner=CompiledProgram(plan,{"x":data["x"],"gamma":data["gamma"],"norm_once":public})
    assert slots(public)[:,b:].count_nonzero().item()==0
    assert (slots(public)[:,:b]==157).all().item()
    runner.capture()
    runner.run()
    torch.testing.assert_close(public,data["norm_every"],rtol=0,atol=0)
    times=timed(graphs,args.rounds,args.replays,args.chain)
    return dict(batch=b,d=d,output_width=h,checks=args.checks,unchanged_padding_probe=True,
                external_runtime_padding_verified=True,active_padding_and_mma_mismatches=0,medians_us={n:statistics.median(t) for n,t in times.items()},
                samples_us=times)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",required=True,type=Path)
    ap.add_argument("--compile",action="store_true")
    ap.add_argument("--chain",type=int,default=32)
    ap.add_argument("--checks",type=int,default=5)
    ap.add_argument("--rounds",type=int,default=9)
    ap.add_argument("--replays",type=int,default=4)
    args=ap.parse_args()
    cases=[(b,d) for d in (64,128) for b in range(2,8)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        libraries=dict(zip(cases,pool.map(lambda bd:build(*bd),cases),strict=True))
    reader=inst_dense.compile_many([spec(b,d) for b,d in cases])
    if not args.compile:
        torch.manual_seed(5151)
        info=dict(uuid=str(torch.cuda.get_device_properties(0).uuid),gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__,seed=5151,chain=args.chain,replays=args.replays,rounds=args.rounds,records=[])
        for b,d in cases:
            r=check(b,d,libraries[b,d],reader,args)
            info["records"].append(r)
            print(b,d,r["medians_us"],flush=True)
            payload=(json.dumps(info,indent=2)+"\n").encode()
            args.output.write_bytes(gzip.compress(payload,mtime=0) if args.output.suffix==".gz" else payload)
