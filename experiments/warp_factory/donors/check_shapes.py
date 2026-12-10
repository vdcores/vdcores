"""Screen explicit FlashInfer decode warp geometries and row/CTA merge boundaries."""
import argparse
import ctypes
import hashlib
import json
import statistics
from pathlib import Path

import torch

from check_decode import reference
from check_rope import build_library, capture, event_group
from flashinfer_decode import FlashInferDecode, SHAPES


def case(batch, seq, lib, replays):
    source = torch.randn(batch,6144,device="cuda",dtype=torch.bfloat16)
    theta = torch.randn(64,device="cuda").repeat(2)
    c,s = theta.cos().bfloat16(),theta.sin().bfloat16()
    k = torch.randn(batch,8,seq,128,device="cuda",dtype=torch.bfloat16)
    v = torch.randn_like(k)
    q = torch.empty(batch,32,128,device="cuda",dtype=torch.bfloat16)
    rc = lib.wf_rope(*(t.data_ptr() for t in (source,c,s,q,k,v)),batch,seq,torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f"RoPE returned CUDA error {rc}")
    kref,vref = k.clone(),v.clone()
    ref,_,_ = reference(q,k,v)
    rows = []
    out = torch.empty_like(q)
    for shape in (None,*SHAPES):
        plan = FlashInferDecode(batch,seq,"chunk",shape=shape)
        def run():
            return plan.run_fused_rope(source,c,s,k,v,out)
        test_timing = seq==256
        if test_timing:
            g = capture(run)
        out.fill_(float("nan"))
        k[:,:,-1].fill_(float("nan"))
        v[:,:,-1].fill_(float("nan"))
        if test_timing:
            g.replay()
        else:
            run()
        if not (torch.equal(k,kref) and torch.equal(v,vref)):
            raise AssertionError(f"{shape} changed the KV cache at B{batch} S{seq}")
        result = out.cpu().double()
        torch.testing.assert_close(result,ref,rtol=.004,atol=.00025)
        record = dict(shape=shape or "original",scratch_bytes=plan.work.nbytes,
                      max_abs_fp64_error=(result-ref).abs().max().item())
        if test_timing:
            for _ in range(5):
                g.replay()
            times=[event_group(g,replays) for _ in range(7)]
            record.update(median_us=statistics.median(times),samples_us=times)
        rows.append(record)
    return dict(batch=batch,seq=seq,rows=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--native-library",type=Path,help="Existing native rotary library for an isolated oracle")
    parser.add_argument("--replays",type=int,default=35)
    args=parser.parse_args()
    torch.manual_seed(715)
    torch.set_num_threads(2)
    if args.native_library:
        lib=ctypes.CDLL(str(args.native_library.resolve()))
        ptr,integer=ctypes.c_void_p,ctypes.c_int
        lib.wf_rope.argtypes=[ptr,ptr,ptr,ptr,ptr,ptr,integer,integer,ptr]
    else:
        lib=build_library()
    result=dict(gpu=torch.cuda.get_device_name(),uuid=str(torch.cuda.get_device_properties(0).uuid),
                kernel_sha256=hashlib.sha256(Path(FlashInferDecode(1,1).lib._name).read_bytes()).hexdigest(),
                native_sha256=hashlib.sha256(Path(lib._name).read_bytes()).hexdigest(),replays=args.replays,records=[])
    # Tail cases cover empty Z substates and identical current-token writes by
    # distinct Q-head CTAs. At S256 test both endpoints and intermediate B4.
    for b,seq in ((1,1),(3,17),(2,257),(1,256),(4,256),(8,256)):
        r=case(b,seq,lib,args.replays)
        result['records'].append(r)
        args.output.write_text(json.dumps(result,indent=2)+"\n")
        if seq==256:
            best=sorted(r["rows"],key=lambda v:v["median_us"])[:4]
            print(f'B{b}: {[(v["shape"],round(v["median_us"],3)) for v in best]}',flush=True)
        else:
            print(f'B{b} S{seq}: {len(r["rows"])} verified',flush=True)
