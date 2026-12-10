"""Compare native VDCores and unmodified production RMSNorm on BF16 rows."""
import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

import torch

from check_rope import capture, event_group
from flashinfer_norm import FI_REV, NORM_SHA256, FlashInferNorm

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"llama"))
from executor import build_library


def check(native, b, replays):
    device = torch.device("cuda")
    x = torch.randn(b,4096, device=device, dtype=torch.bfloat16)
    w = torch.randn(4096, device=device, dtype=torch.bfloat16)
    out = [torch.empty_like(x) for _ in range(3)]
    eps = 1e-5
    donors = [FlashInferNorm(t,device) for t in (256,512)]

    def baseline():
        e = native.wf_norm(x.data_ptr(),w.data_ptr(),out[0].data_ptr(),b,eps,0,
                           torch.cuda.current_stream().cuda_stream)
        if e:
            raise RuntimeError(f"native RMSNorm returned CUDA error {e}")

    graphs = [capture(baseline), *[capture(lambda i=i: donors[i].run(x,w,out[i+1],eps)) for i in range(2)]]
    cases = {}
    saved = x.clone()
    for case in ("random","zero","small","large"):
        if case == "random":
            x.copy_(saved)
        elif case == "zero":
            x.zero_()
        else:
            x.copy_(saved * (1e-5 if case=="small" else 500.0))
        for g in graphs:
            g.replay()
        xx, ww = x.cpu().double(), w.cpu().double()
        ideal = xx * torch.rsqrt(xx.square().mean(-1,keepdim=True) + eps) * ww
        target = ideal.bfloat16().double()
        diff = []
        for i,t in enumerate(out):
            y = t.cpu().double()
            if not y.isfinite().all():
                raise AssertionError(f"Nonfinite output in {case}")
            if i:
                # Two correctly rounded results near a rounding midpoint may
                # differ by one BF16 ULP due to the FP32 reduction order.
                torch.testing.assert_close(y, target, rtol=2**-7, atol=1e-10)
            diff.append(dict(max_abs_fp64=(ideal-y).abs().max().item(),
                             bf16_mismatches=int((y!=target).sum())))
        cases[case] = diff
    x.copy_(saved)
    for g in graphs:
        for _ in range(5):
            g.replay()
    samples = [[],[],[]]
    for iteration in range(7):
        for i in (iteration%3,(iteration+1)%3,(iteration+2)%3):
            samples[i].append(event_group(graphs[i],replays))
    return dict(batch=b,cases=cases, sample_order=["native128","flashinfer256","flashinfer512"],
                donor_sha256=hashlib.sha256(Path(donors[0].lib._name).read_bytes()).hexdigest(),
                samples_us=samples, median_us=[statistics.median(v) for v in samples])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--replays",type=int,default=80)
    args=parser.parse_args()
    if args.replays<1:
        parser.error("Expected a positive replay count")
    torch.manual_seed(914)
    torch.set_num_threads(2)
    native=build_library()
    result=dict(device=torch.cuda.get_device_name(),uuid=str(torch.cuda.get_device_properties(0).uuid),
                flashinfer_commit=FI_REV,header_sha256=NORM_SHA256, replays=args.replays,
                native_sha256=hashlib.sha256(Path(native._name).read_bytes()).hexdigest(),records=[])
    for batch in range(1,9):
        r=check(native,batch,args.replays)
        result["records"].append(r)
        print(f'B{batch} native/256/512 = {r["median_us"]}',flush=True)
        args.output.write_text(json.dumps(result,indent=2)+"\n")
