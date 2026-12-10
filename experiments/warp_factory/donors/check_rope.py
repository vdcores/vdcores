"""Validate and time one RoPE/cache stage + chunked FlashInfer versus their fusion."""
import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

import torch

from check_decode import reference
from flashinfer_decode import FlashInferDecode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llama"))
from executor import build_library


def event_group(graph, count):
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    a.record()
    for _ in range(count):
        graph.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) * 1000 / count


def capture(call):
    call()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        call()
    return g


def check(b, seq, lib, replays):
    plan = FlashInferDecode(b, seq, "chunk")
    qkv = torch.randn(b, 6144, device="cuda", dtype=torch.bfloat16)
    angles = torch.randn(64,device="cuda").repeat(2)
    cosine, sine = angles.cos().bfloat16(), angles.sin().bfloat16()
    cache = [torch.randn(b,8,seq,128,device="cuda",dtype=torch.bfloat16) for _ in range(2)]
    for t in cache:
        t[:,:,-1].fill_(float("nan"))
    kc, vc = (t.clone() for t in cache)
    kf, vf = (t.clone() for t in cache)
    q = torch.empty(b,32,128,device="cuda",dtype=torch.bfloat16)
    ordinary, fused = torch.empty_like(q), torch.empty_like(q)

    def standalone():
        # Use the capture stream, which can differ from the calling stream.
        stream = torch.cuda.current_stream().cuda_stream
        err = lib.wf_rope(*(t.data_ptr() for t in (qkv,cosine,sine,q,kc,vc)),b,seq,stream)
        if err:
            raise RuntimeError(f"RoPE returned CUDA error {err}")
        plan.run(q,kc,vc,ordinary)

    graphs = [capture(standalone), capture(lambda: plan.run_fused_rope(qkv,cosine,sine,kf,vf,fused))]
    for t in (kc,vc,kf,vf):
        t[:,:,-1].fill_(float("nan"))
    for out in (q,ordinary,fused):
        out.fill_(float("nan"))
    for g in graphs:
        g.replay()
    source = qkv.cpu().view(b,48,128)
    cosine, sine = cosine.cpu(), sine.cpu()
    # nvcc can contract an adjacent BF16 multiply and add in the ordinary
    # producer. Resolve its legal rounding order independently in FP64 and
    # demand the same order for both Q and K and a bit-identical fused cache.
    source_qk = source[:,:40].double()
    rotated = torch.cat((-source_qk[...,64:], source_qk[...,:64]),dim=-1)
    p0, p1 = source_qk * cosine.double(), rotated * sine.double()
    choices = {
        "two_rounded_products": (p0.bfloat16().double() + p1.bfloat16().double()).bfloat16(),
        "left_rounded_right_fma": (p0.bfloat16().double() + p1).bfloat16(),
        "right_rounded_left_fma": (p0 + p1.bfloat16().double()).bfloat16(),
    }
    native = torch.cat((q.cpu(),kc[:,:,-1].cpu()),dim=1)
    matches = [key for key,value in choices.items() if torch.equal(native,value)]
    if not matches:
        raise AssertionError(f"Unsupported rotating producer rounding: {[(k,int((v!=native).sum())) for k,v in choices.items()]}")
    q_expected = choices[matches[0]][:,:32]
    k_expected, v_expected = [c.cpu() for c in cache]
    k_expected[:,:,-1] = choices[matches[0]][:,32:40]
    v_expected[:,:,-1] = source[:,40:48]
    for name,actual,expected in (("unfused key",kc,k_expected), ("unfused value",vc,v_expected),
                                ("fused key",kf,k_expected), ("fused value",vf,v_expected),
                                ("fused output",fused,ordinary.cpu())):
        if not torch.equal(actual.cpu(),expected):
            raise AssertionError(f"{name}: {(actual.cpu()!=expected).sum().item()} unequal elements")
    ref, _, _ = reference(q_expected,k_expected,v_expected)
    out = fused.cpu().double()
    torch.testing.assert_close(out,ref,rtol=.004,atol=.00025)
    for g in graphs:
        for _ in range(5):
            g.replay()
    samples = [[],[]]
    for round_no in range(7):
        for idx in ((0,1) if round_no%2==0 else (1,0)):
            samples[idx].append(event_group(graphs[idx],replays))
    return dict(batch=b, seq=seq, rotary_rounding=matches[0], max_abs_fp64_error=(out-ref).abs().max().item(),
                ordinary_us=samples[0], fused_us=samples[1],
                ordinary_median_us=statistics.median(samples[0]),fused_median_us=statistics.median(samples[1]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replays", type=int, default=50)
    args = parser.parse_args()
    if args.replays<1:
        parser.error("Expected a positive replay count")
    torch.manual_seed(881)
    torch.set_num_threads(2)
    lib = build_library()
    results = dict(gpu=torch.cuda.get_device_name(),uuid=str(torch.cuda.get_device_properties(0).uuid),
                   warm_replays=5,rounds=7,replays=args.replays,
                   native_sha256=hashlib.sha256(Path(lib._name).read_bytes()).hexdigest(),records=[])
    for batch,seq in [(1,1),(3,17),*((b,256) for b in range(1,9)),(2,257)]:
        row = check(batch,seq,lib,args.replays)
        results["records"].append(row)
        print(f'B{batch} S{seq} ordinary {row["ordinary_median_us"]:.3f} fused {row["fused_median_us"]:.3f} us',flush=True)
        args.output.write_text(json.dumps(results,indent=2)+"\n")
