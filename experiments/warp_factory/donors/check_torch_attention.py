"""Validate and time complete rotary/cache+attention graphs for installed PyTorch SDPA."""
import argparse
import hashlib
import json
import os
import statistics
from pathlib import Path

import torch
from torch.nn.attention import sdpa_kernel

from check_decode import reference
from check_rope import build_library, capture, event_group
from profile_plan import build_tracer, check as check_cupti
from flashinfer_decode import FlashInferDecode
from torch_attention import BACKENDS, TorchDecodeAttention


def check(b, seq, native, replays, tracedir, tracer):
    d = torch.device("cuda")
    qkv = torch.randn(b,6144,device=d,dtype=torch.bfloat16)
    angles = torch.randn(64,device=d).repeat(2)
    c,s = angles.cos().bfloat16(),angles.sin().bfloat16()
    base = [torch.randn(b,8,seq,128,device=d,dtype=torch.bfloat16) for _ in range(2)]
    for t in base:
        t[:,:,-1].fill_(float("nan"))
    kf,vf = (t.clone() for t in base)
    q = torch.empty(b,32,128,device=d,dtype=torch.bfloat16)
    out = torch.empty_like(q)
    donor = FlashInferDecode(b,seq,"chunk")
    graphs = {"fused-rope":capture(lambda:donor.run_fused_rope(qkv,c,s,kf,vf,out))}
    result, rejected = {}, {}
    for mode in BACKENDS:
        k,v = (t.clone() for t in base)
        plan = TorchDecodeAttention(b,seq,mode,d)
        outputs = []

        def production():
            stream = torch.cuda.current_stream().cuda_stream
            rc = native.wf_rope(*(t.data_ptr() for t in (qkv,c,s,q,k,v)),b,seq,stream)
            if rc:
                raise RuntimeError(f"RoPE returned CUDA error {rc}")
            outputs[:] = [plan.run(q,k,v)]

        # Try all actual backends outside capture first. A positive availability
        # probe alone does not prove the installed binary accepts this shape.
        try:
            production()
            with sdpa_kernel(plan.backend):
                selected = torch.ops.aten._fused_sdp_choice(q.view(b,32,1,128),k,v,None,0.,False,enable_gqa=True)
            assert selected == int(plan.backend)
        except (RuntimeError,NotImplementedError) as exc:
            rejected[mode] = str(exc)
            continue
        g = capture(production)
        k[:,:,-1].fill_(float("nan"))
        v[:,:,-1].fill_(float("nan"))
        g.replay()
        graphs["fused-rope"].replay()
        if not (torch.equal(k,kf) and torch.equal(v,vf)):
            raise AssertionError(f"{mode} changed the KV cache")
        ideal,scores,values = reference(q,k,v)
        y = outputs[0].view(b,32,128).cpu().double()
        # FlashAttention may round probabilities before the PV MMA. With
        # positive and negative V values, |sum(P*V)| can approach zero even
        # when this absolute error is measurable. Bound it against sum(P*|V|)
        # and the final BF16 rounding scale. The factor two allows successive
        # softmax tile rescalings. Also gate error at the per-request level.
        probs = scores.view(b,8,4,seq).softmax(-1)
        abs_sum = torch.einsum("bhgt,bhtd->bhgd",probs,values.abs()).reshape_as(y)
        envelope = 2**-8 * (2*abs_sum + ideal.abs()) + 1e-6
        abs_err = (y-ideal).abs()
        ratio = (abs_err/envelope).max().item()
        row_mae = (abs_err.mean(dim=(1,2))/ideal.abs().mean(dim=(1,2))).max().item()
        if ratio > 1 or row_mae > .01:
            raise AssertionError(f"{mode} exceeds FP64 PV envelope: {ratio}, row relative MAE {row_mae}")
        torch.testing.assert_close(out.cpu().double(),ideal,rtol=.004,atol=.00025)
        # The graph retains fixed output and input addresses. Keep every
        # tensor alive so later captures and timed replays cannot alias them.
        graphs[mode] = g
        result[mode] = dict(dispatch_id=selected,max_abs_fp64_error=abs_err.max().item(),
                            max_fraction_of_pv_bound=ratio,max_row_relative_mae=row_mae,
                            graph_tensors=(k,v,q,outputs[0]))
    if not result:
        raise ValueError(f"No installed production backend accepted the workload: {rejected}")
    for g in graphs.values():
        for _ in range(5):
            g.replay()
    samples = {mode:[] for mode in graphs}
    keys = list(graphs)
    for step in range(7):
        for mode in keys[step%len(keys):]+keys[:step%len(keys)]:
            samples[mode].append(event_group(graphs[mode],replays))
    # Trace a complete replay after timing. The kernel symbols verify actual
    # device dispatch and capture auxiliary and layout kernels, if any.
    if seq==256 and b in (1,8):
        for mode,g in graphs.items():
            path=tracedir/f"{mode}-B{b}.tsv"
            check_cupti(tracer,tracer.begin_trace(os.fsencode(path)))
            g.replay()
            torch.cuda.synchronize()
            check_cupti(tracer,tracer.end_trace())
            rows=[line.split("\t") for line in path.read_text().splitlines()]
            symbols=[r[-1] for r in rows]
            if not symbols:
                raise AssertionError(f"No device work captured for {mode}")
            result.setdefault(mode,{})["graph_kernels"]=symbols
    for mode in result:
        result[mode].pop("graph_tensors",None)
    for mode,data in samples.items():
        result.setdefault(mode,{}).update(samples_us=data,median_us=statistics.median(data))
    return dict(batch=b,seq=seq,backends=result,rejected=rejected)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--trace-dir",type=Path,required=True)
    parser.add_argument("--replays",type=int,default=50)
    args=parser.parse_args()
    args.trace_dir.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(962)
    torch.set_num_threads(2)
    lib=build_library()
    tracer=build_tracer()
    check_cupti(tracer,tracer.attach())
    result=dict(torch=torch.__version__,torch_git=torch.version.git_version,cudnn=torch.backends.cudnn.version(),
                gpu=torch.cuda.get_device_name(),uuid=str(torch.cuda.get_device_properties(0).uuid),
                native_sha256=hashlib.sha256(Path(lib._name).read_bytes()).hexdigest(), replays=args.replays,records=[])
    for b,seq in [(1,1),(3,17),*((n,256) for n in range(1,9)),(2,257)]:
        row=check(b,seq,lib,args.replays,args.trace_dir,tracer)
        result['records'].append(row)
        print(b,seq,{k:round(v['median_us'],3) for k,v in row['backends'].items()},row['rejected'],flush=True)
        args.output.write_text(json.dumps(result,indent=2)+"\n")
