"""Compare TMA and direct-register delivery of the same compressed MMA weights."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import statistics

from safetensors import safe_open
import torch
from executor import build_library as build_actions, HERE
import packed
from bulk import build_library as build_bulk


@torch.inference_mode()
def run(args):
    source = HERE / "bulk.cu"
    bulk = build_bulk().wf_bulk
    dense, codec = build_actions(), packed.build_library()
    stream = torch.cuda.current_stream().cuda_stream
    index = json.loads((args.model / "model.safetensors.index.json").read_text())["weight_map"]
    output = {"kernel_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
              "gpu":torch.cuda.get_device_name(), "rows":[]}
    rng = random.Random(791)
    torch.manual_seed(791)
    for key in args.weights:
        with safe_open(args.model / index[key], framework="pt") as f:
            w = f.get_tensor(key).cuda()
        rows, cols = w.shape
        tiled = torch.empty_like(w)
        if dense.wf_pack(w.data_ptr(), tiled.data_ptr(), rows, cols, 0, stream):
            raise RuntimeError("MMA weight reorder failed")
        ws = packed.prepare(codec, tiled)
        del w, tiled
        for batch in args.batches:
            x = torch.randn(batch, cols, device="cuda", dtype=torch.bfloat16)
            out = torch.empty((batch, rows), device="cuda", dtype=torch.bfloat16)
            partial = torch.empty((8, batch, rows), device="cuda", dtype=torch.float32)
            configs = [(w,s,t) for w in (4,8) for s in (1,2,4,8) for t in (8,16,32)
                       if cols % (16*s*t) == 0]
            rng.shuffle(configs)
            for warps, splits, steps in configs:
                def direct():
                    packed.project(codec, ws, x, out, partial, None, rows, cols, batch, warps, splits, 4)
                def tma(loader=False):
                    err = bulk(ws.view(), x.data_ptr(), out.data_ptr(), partial.data_ptr(), None,
                               rows, cols, batch, warps, splits, steps, 2*int(loader), stream)
                    if err:
                        raise RuntimeError(f"TMA launch failed: {err}")
                direct()
                reference = out.clone()
                tma()
                if not torch.equal(reference, out):
                    raise RuntimeError(f"Bit mismatch in {key} at {warps}/{splits}/{steps}")
                tma(loader=True)
                if not torch.equal(reference, out):
                    raise RuntimeError(f"Loader warp bit mismatch in {key} at {warps}/{splits}/{steps}")
                variants = [("bulk", tma), ("loader", lambda: tma(loader=True)), ("direct", direct)]
                graphs = {}
                for name, fun in variants:
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        # Capture on the current capture stream.
                        stream = torch.cuda.current_stream().cuda_stream
                        fun()
                    stream = torch.cuda.current_stream().cuda_stream
                    for _ in range(3):
                        g.replay()
                    graphs[name] = g
                samples = {mode: [] for mode in graphs}
                for _ in range(args.rounds):
                    rng.shuffle(variants)
                    for mode, _ in variants:
                        a,b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                        a.record()
                        for _ in range(10):
                            graphs[mode].replay()
                        b.record(); b.synchronize()
                        samples[mode].append(a.elapsed_time(b)/10)
                output["rows"].append(dict(weight=key,batch=batch,warps=warps,splits=splits,
                                           steps=steps,samples=samples,bitwise=True))
            subset = [r for r in output["rows"] if r["weight"] == key and r["batch"] == batch]
            print(key, batch, {m: min(statistics.median(r["samples"][m]) for r in subset)
                              for m in samples}, flush=True)
            args.output.write_text(json.dumps(output, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--weights", nargs="+", default=["model.layers.0.mlp.gate_proj.weight",
                                                         "model.layers.0.mlp.down_proj.weight", "lm_head.weight"])
    parser.add_argument("--batches", nargs="+", type=int, default=[1,8])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
