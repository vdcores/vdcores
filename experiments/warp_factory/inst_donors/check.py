"""Compile and check real-shape macro boundaries and matched production CUDA graphs."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import statistics
import sys

import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

from lower import compile_many, NORM, ROPE, ATT, MERGE, HERE
from original import production_norm
from operands import FORMALS, bind_cut
from flashinfer_decode import FI_REV


def macro(name,kind,ops,ins,outs,**attrs):
    m=dict(id=name,kind=kind,insts=[],inputs=ins.split(),outputs=outs.split(),attrs=attrs)
    bound=bind_cut(m)
    for op in ops:
        fi,fo=FORMALS[op]
        m["insts"].append(dict(op=op,inputs=[bound.setdefault(f,name+"/"+f) for f in fi],
                               outputs=[bound.setdefault(f,name+"/"+f) for f in fo],attrs={}))
    return m


def workload(b,d,seq,tile=16):
    h=32*d
    model=dict(hidden=h,heads=32,kv_heads=8,head_dim=d,eps=1e-5,intermediate=14336 if d==128 else 8192)
    n=256 if d==64 else 512
    norm=[macro("norm","norm",NORM,"x w","y",threads=n),
          macro("norm128","norm",NORM,"x w","y128",threads=128),
          macro("nr","norm_reduce",NORM[:3],"x","inv",threads=n),
          macro("na","norm_apply",NORM[-1:],"x w inv","ys",threads=n),
          macro("gather","norm",("embed.gather",)+NORM,"id emb w","xg yg",embed=True,threads=n),
          macro("frag","norm",NORM,"x w","yf",threads=n,out_layout="mma-B")]
    norm += [macro("stage","norm",NORM,"x w","ystage",threads=n,stage_norm=True),
             macro("stage_apply","norm_apply",NORM[-1:],"x w inv","ysstage",threads=n),
             macro("stage_frag","norm",NORM,"x w","yfb",threads=n,out_layout="mma-B",stage_norm=True)]
    norm[-2]["insts"][0]["attrs"]={"stage_norm":True}
    args=dict(x=16,y=4,z=4,t=tile)
    att=[macro("rot","rope",ROPE,"qkv c s k v","q k v"),
         macro("row","attn_row",ATT+MERGE,"q k v","orow",**args),
         macro("frow","attn_row",ROPE+ATT+MERGE,"qkv c s k v","k v ofrow",fused_rope=True,**args),
         macro("chunk","attn_chunk",ATT,"q k v","po md",**args),
         macro("fchunk","attn_chunk",ROPE+ATT,"qkv c s k v","k v po md",fused_rope=True,**args),
         macro("merge","attn_merge",MERGE,"po md","oy",**args)]
    att += [macro("scores","attn_scores",ATT[:2],"q k","prob mds",**args),
            macro("fscores","attn_scores",ROPE+ATT[:2],"qkv c s k v","k v prob mds",fused_rope=True,**args),
            macro("values","attn_values",ATT[-1:],"prob v","pos",**args),
            macro("smerge","attn_merge",MERGE,"pos mds","sy",state_slices=True,**args),
            macro("smerge_b","attn_merge",MERGE,"pos mds","sb",state_slices=True,out_layout="mma-B",**args),
            macro("merge_b","attn_merge",MERGE,"po md","yb",out_layout="mma-B",**args),
            macro("frow_b","attn_row",ROPE+ATT+MERGE,"qkv c s k v","k v rb",fused_rope=True,
                  out_layout="mma-B",**args)]
    gate=[macro("gate","gate",("silu","mul"),"g u","fg"),macro("silu","silu",("silu",),"g","act"),
          macro("mul","mul",("mul",),"act u","sg")]
    vector_dag=dict(id="vector_dag",kind="pointwise",inputs=["g","u"],outputs=["activated","vsum"],
                    attrs=dict(width=model["intermediate"]),insts=[
                        dict(op="silu",inputs=["g"],outputs=["activated"],attrs={}),
                        dict(op="mul",inputs=["activated","u"],outputs=["vprod"],attrs={}),
                        dict(op="residual_add",inputs=["vprod","activated"],outputs=["vsum"],attrs={})])
    ls=norm+att+gate+[vector_dag]
    return model,ls


def run_case(b,d,seq,only_compile,args):
    model,ls=workload(b,d,seq,args.tile)
    lib=compile_many(ls,model,b,seq)
    if only_compile:
        print(f"Generated {lib.source}",flush=True)
        return
    ms={m["id"]:m for m in ls}
    t={}
    bf=torch.bfloat16
    def rand(*s):
        return torch.randn(*s,device="cuda",dtype=bf)
    def empty(*s,dtype=bf):
        return torch.empty(*s,device="cuda",dtype=dtype)
    h=32*d
    c=(seq+4*args.tile-1)//(4*args.tile)
    # Distinct real row ids within a complete Llama embedding-table shape.
    emb=empty(128256,h)
    ids=torch.randperm(128256)[:b].cuda()
    x=rand(b,h)
    emb.index_copy_(0,ids,x)
    t.update(x=x,id=ids,emb=emb,w=rand(h),inv=empty(b,dtype=torch.float),
             yf=empty(1 if b==1 else 8,h),g=rand(b,model["intermediate"]),u=rand(b,model["intermediate"]))
    t["yfb"]=torch.empty_like(t["yf"])
    for n in ("y","y128","ys","xg","yg","ystage","ysstage"):
        t[n]=empty(b,h)
    for n in ("act","sg","fg","activated","vsum"):
        t[n]=torch.empty_like(t["g"])
    qkv=rand(b,48,d)
    a=torch.randn(d//2,device="cuda").repeat(2)
    t.update(qkv=qkv,c=a.cos().bfloat16(),s=a.sin().bfloat16(),k=rand(b,8,seq,d),v=rand(b,8,seq,d),
             q=empty(b,32,d),po=empty(b,32,c,d,dtype=torch.float),md=empty(b,32,c,2,dtype=torch.float))
    t.update(prob=empty(b,32,c,4,args.tile,dtype=torch.float),mds=empty(b,32,c,4,2,dtype=torch.float),
             pos=empty(b,32,c,4,d,dtype=torch.float),sy=empty(b,32,d))
    for n in ("sb","yb","rb"): t[n]=torch.empty_like(t["yf"])
    for n in ("orow","ofrow","oy"):
        t[n]=empty(b,32,d)
    def call(*names):
        for name in names:
            lib.run(ms[name],t,torch.cuda.current_stream().cuda_stream)
    def eq(x,y):
        torch.testing.assert_close(x,y,rtol=0,atol=0)
    def hash_tensor(x):
        return hashlib.sha256(x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
    for name in ("norm","norm128","nr","na","gather","frag","gate","silu","mul","vector_dag","stage","stage_apply","stage_frag"):
        call(name)
    eq(t["xg"],x);eq(t["y"],t["yg"]);eq(t["y"],t["ys"])
    # Independent inverse of the B-fragment permutation including physically zero padded rows.
    logical=t["yf"].view(h//16,1 if b==1 else 8,4,2,2).permute(1,0,3,2,4).reshape(-1,h)
    eq(logical[:b],t["y"])
    if b not in (1,8):
        eq(logical[b:],torch.zeros_like(logical[b:]))
    w=t["w"]
    stage_ref=(x.float()*t["inv"][:,None]).bfloat16()*w
    eq(t["ystage"],stage_ref);eq(t["ysstage"],stage_ref)
    stage_logical=t["yfb"].view(h//16,1 if b==1 else 8,4,2,2).permute(1,0,3,2,4).reshape(-1,h)
    eq(stage_logical[:b],stage_ref)
    hf_stage_ref=(x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+model["eps"])).bfloat16()*w
    hf_stage_unequal=int((hf_stage_ref!=stage_ref).sum())
    reference=(x.double()*torch.rsqrt(x.double().square().mean(-1,keepdim=True)+model["eps"])*w.double()).bfloat16()
    norm_error=(reference.float()-t["y"].float()).abs().max().item()
    torch.testing.assert_close(t["y"],reference,atol=.0001,rtol=.008)
    equid=[float((t[k]!=reference).float().mean()) for k in ("y","y128")]
    prod_gate=F.silu(t["g"])*t["u"]
    eq(t["sg"],prod_gate);eq(t["fg"],prod_gate)
    eq(t["activated"],F.silu(t["g"]));eq(t["vsum"],prod_gate+F.silu(t["g"]))
    before_k=t["k"].clone();before_v=t["v"].clone()
    call("rot")
    q0=t["q"].clone();k0=t["k"].clone();v0=t["v"].clone()
    eq(k0[:,:,:-1],before_k[:,:,:-1]);eq(v0[:,:,:-1],before_v[:,:,:-1]);eq(v0[:,:,-1],qkv[:,40:])
    raw=qkv[:,:40].double()
    neg=torch.cat((-raw[...,d//2:],raw[...,:d//2]),dim=-1)
    rot=(raw*t["c"].double()+(neg*t["s"].double()).bfloat16().double()).bfloat16()
    eq(q0,rot[:,:32]);eq(k0[:,:,-1],rot[:,32:])
    call("row","chunk","merge")
    mat=t["oy"].clone()
    for fused,name in (("frow","ofrow"),("fchunk","oy")):
        t["k"][:,:,-1].fill_(float("nan")); t["v"][:,:,-1].fill_(float("nan"))
        call(fused)
        if fused=="fchunk": call("merge")
        eq(k0,t["k"]);eq(v0,t["v"])
        eq(t[name],t["orow"] if fused=="frow" else mat)
    call("scores","values","smerge","smerge_b","merge_b","frow_b")
    eq(t["sy"],mat)
    first_prob=t["prob"].clone();first_md=t["mds"].clone()
    t["k"][:,:,-1].fill_(float("nan"));t["v"][:,:,-1].fill_(float("nan"))
    call("fscores","values","smerge")
    eq(t["prob"],first_prob);eq(t["mds"],first_md)
    eq(t["sy"],mat);eq(t["k"],k0);eq(t["v"],v0)
    for key,ref_key in (("sb","sy"),("yb","oy"),("rb","ofrow")):
        restored=t[key].view(h//16,1 if b==1 else 8,4,2,2).permute(1,0,3,2,4).reshape(-1,h)
        eq(restored[:b],t[ref_key].reshape(b,h))
        if 1<b<8: eq(restored[b:],torch.zeros_like(restored[b:]))
    q=q0.double().reshape(b,8,4,d)
    score=torch.einsum("bngd,bnsd->bngs",q,k0.double())/(d**.5)
    ref=torch.einsum("bngs,bnsd->bngd",score.softmax(-1),v0.double()).reshape(b,32,d)
    att_errors={}
    for name in ("orow","ofrow","oy"):
        torch.testing.assert_close(t[name].double(),ref,rtol=.004,atol=.0002)
        att_errors[name]=(t[name].double()-ref).abs().max().item()
    stage_counts=dict(staged_vs_unstaged_unequal=int((t["y"]!=stage_ref).sum()),
                      hf_stage_unequal=hf_stage_unequal,published_scale_stage_unequal=0)
    pnorm=torch.empty_like(x)
    xref=torch.empty_like(x)
    fact=torch.empty_like(t["g"]); fgout=torch.empty_like(fact)
    def gate_ref():
        torch.ops.aten.silu.out(t["g"],out=fact)
        torch.mul(fact,t["u"],out=fgout)
    def gate_only():
        torch.ops.aten.silu.out(t["g"],out=fact)
    def index():
        torch.index_select(emb,0,ids,out=xref)
    calls={"inst_stage_norm":lambda:call("stage"),"inst_norm":lambda:call("norm"),"inst_norm128":lambda:call("norm128"),
           "split_norm":lambda:call("nr","na"),"inst_gather_norm":lambda:call("gather"),
           "inst_gate":lambda:call("gate"),"pytorch_gate_pair":gate_ref,
           "inst_silu":lambda:call("silu"),"pytorch_silu":gate_only,
           "inst_attn_row":lambda:call("row"),"inst_attn_split":lambda:call("chunk","merge"),
           "inst_full_row":lambda:call("frow"),"inst_full_split":lambda:call("fchunk","merge"),
           "inst_attn_separate_scores_pv":lambda:call("scores","values","smerge"),
           "inst_full_separate_scores_pv":lambda:call("fscores","values","smerge"),
           "inst_full_separate_scores_pv_b_layout":lambda:call("fscores","values","smerge_b"),
           "inst_full_split_b_layout":lambda:call("fchunk","merge_b"),
           "inst_full_row_b_layout":lambda:call("frow_b"),
           "materialized_rope_then_split":lambda:call("rot","chunk","merge"),
           "materialized_rope_then_row":lambda:call("rot","row"),
           "materialized_rope_then_scores_pv":lambda:call("rot","scores","values","smerge")}
    donor=production_norm()
    def fi(xx):
        rc=donor.original(xx.data_ptr(),w.data_ptr(),pnorm.data_ptr(),b,h,model["eps"],torch.cuda.current_stream().cuda_stream)
        if rc: raise RuntimeError(f"Production FlashInfer returned {rc}")
    fi(x)
    eq(pnorm,t["y"])
    def combo():
        index()
        fi(xref)
    combo();eq(pnorm,t["yg"]);eq(xref,t["xg"])
    calls.update(flashinfer_norm=lambda:fi(x),aten_index_then_flashinfer_norm=combo)
    qsd=q0.view(b,32,1,d)
    for tag,backend in (("torch_flash",SDPBackend.FLASH_ATTENTION),("torch_cudnn",SDPBackend.CUDNN_ATTENTION)):
        def sdpa(backend=backend):
            with sdpa_kernel(backend):
                return F.scaled_dot_product_attention(qsd,k0,v0,enable_gqa=True)
        try:
            ref_binary=sdpa()
        except RuntimeError as ex:
            print(tag,ex)
            continue
        delta=ref_binary.view_as(ref).double()-ref
        att_errors[tag]=delta.abs().max().item()
        relative_rms=(delta.square().mean()/ref.square().mean()).sqrt().item()
        att_errors[tag+"_relative_rms"]=relative_rms
        if relative_rms>.008 or delta.abs().max().item()>.005:
            raise AssertionError(f"{tag} exceeds FP64 bounds: {att_errors}")
        calls[tag]=sdpa
    def fork_ref():
        gate_only()
        torch.mul(fact,t["u"],out=fgout)
        torch.add(fgout,fact,out=t["vsum"])
    calls.update(inst_pointwise_fork=lambda:call("vector_dag"),pytorch_pointwise_fork=fork_ref)
    graphs={}
    for name,fun in calls.items():
        fun()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(args.chain): fun()
        graphs[name]=g
    for g in graphs.values():
        g.replay()
    torch.cuda.synchronize()
    times={k:[] for k in calls}
    rng=random.Random(1889)
    for _ in range(args.rounds):
        order=list(graphs);rng.shuffle(order)
        for name in order:
            start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            for _ in range(args.replays): graphs[name].replay()
            end.record();end.synchronize()
            times[name].append(start.elapsed_time(end)*1000/(args.chain*args.replays))
    med={k:statistics.median(v) for k,v in times.items()}
    print(f"B{b} D{d} S{seq} {med}",flush=True)
    usage=subprocess.check_output(["cuobjdump","--dump-resource-usage",str(lib.so)],text=True)
    stats={symbol:dict(registers_per_thread=int(reg),static_shared_bytes=int(shared),
                       local_bytes_per_thread=int(local),stack_bytes_per_thread=int(stack))
           for symbol,reg,stack,shared,local in re.findall(
               r"Function _Z[0-9]+(inst_[0-9]+)\w*:\n\s*REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)",usage)}
    resource_usage={name:stats[symbol] for name,symbol in lib.symbols.items()}
    original_binary=Path(donor._name)
    return dict(batch=b,head_dim=d,seq=seq,model=model,tile=args.tile,stage_checks=stage_counts,resource_usage=resource_usage,
                original_so_sha256=hashlib.sha256(original_binary.read_bytes()).hexdigest(),
                original_tu_sha256=hashlib.sha256(original_binary.with_suffix(".cu").read_bytes()).hexdigest(),
                source_sha256=hashlib.sha256(lib.source.read_bytes()).hexdigest(),
                so_sha256=hashlib.sha256(lib.so.read_bytes()).hexdigest(),norm_ref_error=norm_error,
                norm_ref_unequal_fraction=equid,attention_fp64_max_abs=att_errors,
                output_hashes={k:hash_tensor(t[k]) for k in ("xg","yg","oy","ofrow","k","v","fg")},
                same_bitwise=["production ATen silu/mul vs inst_gate","materialized and fused RoPE K/V, all prefix slots",
                              "post-online materialization and in-register PV","row and MMA-B stores incl zero padding",
                              "joint and split norm", "external and inlined RoPE at same attention cut",
                              "original FlashInfer vs generated norm, standalone and embedded"],
                medians_us=med,samples_us=times)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case",nargs=3,type=int,action="append",metavar=("B","D","S"))
    ap.add_argument("--compile",action="store_true")
    ap.add_argument("--tile",choices=(8,16),type=int,default=16)
    ap.add_argument("--chain",type=int,default=32)
    ap.add_argument("--rounds",type=int,default=11)
    ap.add_argument("--replays",type=int,default=4)
    ap.add_argument("--output",type=Path)
    args=ap.parse_args()
    info={}
    if not args.compile:
        torch.manual_seed(993)
        info=dict(gpu=torch.cuda.get_device_name(),uuid=str(torch.cuda.get_device_properties(0).uuid),
                  torch=torch.__version__,torch_git=torch.version.git_version,flashinfer_revision=FI_REV,
                  cudnn=torch.backends.cudnn.version(),cuda=torch.version.cuda,seed=993,
                  rounds=args.rounds,replays=args.replays,chain=args.chain,records=[])
    for b,d,s in args.case or [(1,128,256),(8,128,256),(1,64,256),(8,64,256)]:
        r=run_case(b,d,s,args.compile,args)
        if r:
            info["records"].append(r)
            if args.output: args.output.write_text(json.dumps(info,indent=2)+"\n")
