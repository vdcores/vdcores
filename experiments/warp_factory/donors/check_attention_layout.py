"""Check the exact FlashInfer-to-packet projection handoff and its CUDA Graph cost."""
import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

import torch
from safetensors import safe_open

from check_rope import build_library, capture, event_group
from flashinfer_decode import FlashInferDecode

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"llama"))
import packed
import packed_packet


def physical_indices(batch):
    # The native paired gate and staged norm use the same m16n8k16 B lane
    # layout. Validate the bijection over all stored rows, including padding.
    rows=1 if batch==1 else 8
    f=torch.arange(4096).view(1,-1)
    b=torch.arange(rows).view(-1,1)
    ix=((f//16*(4 if batch==1 else 32)+b*4+f%8//2)*4+f%16//8*2+f%2)
    if not torch.equal(ix.flatten().sort().values,torch.arange(rows*4096)):
        raise AssertionError("Physical B mapping is not a bijection")
    return ix


def output_weight(model, native):
    key="model.layers.0.self_attn.o_proj.weight"
    mapping=json.loads((model/"model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(model/mapping[key],framework="pt",device="cpu") as f:
        weight=f.get_tensor(key).cuda().contiguous()
    lane=torch.empty_like(weight)
    rc=native.wf_pack(weight.data_ptr(),lane.data_ptr(),4096,4096,0,torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f"Native lane pack returned {rc}")
    return packed_packet.prepare_from_dense(packed.build_library(),lane,8,lane_repair=True)


def test(batch,seq,weight,lib,repeats):
    rows=1 if batch==1 else 8
    joined=torch.randn(batch,6144,device="cuda",dtype=torch.bfloat16)
    angle=torch.randn(64,device="cuda").repeat(2)
    c,s=angle.cos().bfloat16(),angle.sin().bfloat16()
    k0=torch.randn(batch,8,seq,128,device="cuda",dtype=torch.bfloat16)
    v0=torch.randn_like(k0)
    residual=torch.randn(batch,4096,device="cuda",dtype=torch.bfloat16)
    scratch=torch.empty(2*batch*4096,dtype=torch.float32,device="cuda")
    staged=[]
    graphs=[]
    shape="x16y4z4t16-split"
    for fragment in (False,True):
        plan=FlashInferDecode(batch,seq,shape=shape,out_fragments=fragment)
        k,v=k0.clone(),v0.clone()
        a=torch.empty(rows if fragment else batch,4096,device="cuda",dtype=torch.bfloat16)
        y=torch.empty_like(residual)

        def run():
            plan.run_fused_rope(joined,c,s,k,v,a)
            packed_packet.run(lib,weight,a,y,scratch,residual,4096,4096,batch,2,b_layout=fragment)

        graphs.append(capture(run))
        k[:,:,-1].fill_(float("nan"))
        v[:,:,-1].fill_(float("nan"))
        a.fill_(float("nan"))
        graphs[-1].replay()
        staged.append((plan,a,y,k,v))
    row,frag=staged
    decoded=frag[1].flatten()[physical_indices(batch).cuda()]
    for what,x,y in (("attention",decoded[:batch],row[1]),("projection",frag[2],row[2]),
                     ("K cache",frag[3],row[3]),("V cache",frag[4],row[4])):
        if not torch.equal(x,y):
            raise AssertionError(f"{what} changed at B{batch}, S{seq}: {int((x!=y).sum())}")
    if decoded[batch:].count_nonzero().item():
        raise AssertionError("Nonzero physical padding")
    samples=[[],[]]
    for round_no in range(7):
        for i in ((0,1) if round_no%2==0 else (1,0)):
            samples[i].append(event_group(graphs[i],repeats))
    return dict(batch=batch,seq=seq,shape=shape,samples_us=samples,median_us=[statistics.median(t) for t in samples],
                projection_sha256=hashlib.sha256(row[2].cpu().view(torch.uint8).numpy().tobytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--repeats",type=int,default=40)
    args=p.parse_args()
    torch.manual_seed(942)
    torch.set_num_threads(2)
    native=build_library()
    weight=output_weight(args.model,native)
    lib=packed_packet.build_library()
    results=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,model=args.model.name,records=[])
    for b,seq in ((1,1),(3,17),(2,257),(1,256),(7,256),(8,256)):
        r=test(b,seq,weight,lib,args.repeats)
        results["records"].append(r)
        print(b,seq,r["median_us"],flush=True)
        args.output.write_text(json.dumps(results,indent=2)+"\n")
