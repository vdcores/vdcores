"""Hash fixed-input CUDA Graph replays of each actual attention backend."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch

from flashinfer_decode import FlashInferDecode
from torch_attention import TorchDecodeAttention


def digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


@torch.inference_mode()
def check(batch, repeats, seed):
    torch.manual_seed(seed)
    q=torch.randn(batch,32,128,device="cuda",dtype=torch.bfloat16)
    k=torch.randn(batch,8,256,128,device="cuda",dtype=torch.bfloat16)
    v=torch.randn_like(k)
    rows=[]
    for name in ("torch-cudnn","torch-flash","chunk"):
        plan=FlashInferDecode(batch,256,"chunk") if name=="chunk" else TorchDecodeAttention(batch,256,name,"cuda")
        out=torch.empty_like(q)
        plan.run(q,k,v,out)
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            result=plan.run(q,k,v,out)
        hashes=Counter()
        for _ in range(repeats):
            g.replay()
            hashes[digest(result)]+=1
        rows.append(dict(backend=name,output_hash_counts=hashes))
    return dict(seed=seed,q=digest(q),k=digest(k),v=digest(v),backends=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches",type=int,nargs="+",default=[7,8])
    parser.add_argument("--repeats",type=int,default=64)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    result=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,cudnn=torch.backends.cudnn.version(),
                seq=256,repeat_count=args.repeats,records=[])
    for b in args.batches:
        for seed in (921,922,923):
            r=check(b,args.repeats,seed)
            r["batch"]=b
            result['records'].append(r)
            args.output.write_text(json.dumps(result,indent=2)+"\n")
            print(b,seed,{v['backend']:len(v['output_hash_counts']) for v in r['backends']},flush=True)
