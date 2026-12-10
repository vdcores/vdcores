"""Compose split-K retirement, residual addition, and RMS instructions on a row CTA."""

from pathlib import Path
from inst_donors import lower
from inst_misc import build


def emit(m, model, batch, index):
    ops = [a["op"] for a in m["insts"]]
    at = m["attrs"]
    splits = at["splits"]
    expected = (
        ["partial.load"] * splits
        + ["partial.sum"] * (splits - 1)
        + [
            "bf16.round",
            "residual.add",
            "output.store",
            "norm_load",
            "norm_sumsq",
            "norm_reduce",
            "norm_apply",
        ]
    )
    if ops != expected or len(m["inputs"]) != 3 or len(m["outputs"]) != 2:
        raise ValueError("Illegal dependent row instructions")
    h = at["rows"]
    threads = at.get("threads", 256)
    if h % (threads * 8):
        raise ValueError("Expected complete row vectors")
    operations = []
    for a in m["insts"]:
        op = a["op"]
        if op == "partial.load":
            k = a["attrs"]["split"]
            operations.append(f"float part{k}=partials[({k}*{batch}+b)*{h}+col];")
        elif op == "partial.sum":
            operations.append(f"float {a['outputs'][0]}={a['inputs'][0]}+{a['inputs'][1]};")
        elif op == "bf16.round":
            operations.append(f"BF rounded=__float2bfloat16_rn({a['inputs'][0]});")
        elif op == "residual.add":
            operations.append("BF summed=__hadd(rounded,skip[j]);")
        elif op == "output.store":
            operations.append("row.x[r][j]=summed;")
    frags = str(at["out_layout"] == "mma-B").lower()
    return f"""
__global__ void retire_{index}(const float* partials,const BF* residual,const BF* gamma,BF* hidden,BF* norm) {{
    {"cudaTriggerProgrammaticLaunchCompletion();" if at.get("trigger") else ""}
    int b=blockIdx.x;
    Norm<{h},{threads}> row;
    __shared__ float scratch[{threads // 32}];
    #pragma unroll
    for(int r=0;r<row.rounds;++r) {{
        typename Norm<{h},{threads}>::Vec skip;
        int start=row.column(r);
        skip.load(residual+b*{h}+start);
        #pragma unroll
        for(int j=0;j<8;++j) {{
            int col=start+j;
            {chr(10).join(operations)}
        }}
    }}
    row.publish(hidden+b*{h});
    float sum=row.sumsq();
    float inv=row.reduce(sum,scratch,{float(model.get("eps", 1e-5)):.16e}f);
    row.apply<{batch},{frags},{str(bool(at.get("stage_norm", False))).lower()},{str(bool(at.get("padding_initialized", False))).lower()}>(gamma,inv,norm,b);
}}
extern "C" int launch_{index}(void** ptr,cudaStream_t stream) {{
    retire_{index}<<<{batch},{threads},0,stream>>>((float*)ptr[0],(BF*)ptr[1],(BF*)ptr[2],(BF*)ptr[3],(BF*)ptr[4]);
    return cudaGetLastError();
}}"""


def compile_many(macros, model, batch, context):
    blocks = {}
    ids = []
    for m in macros:
        code = emit(m, model, batch, "INDEX")
        ids.append(blocks.setdefault(code, len(blocks)))
    prefix = '#include "norm.cuh"\n'
    src = prefix + "\n".join(code.replace("INDEX", str(i)) for code, i in blocks.items())
    folder = lower.ROOT / "build/warp_factory/donors"
    folder.mkdir(parents=True, exist_ok=True)
    fi = lower.acquire_sources(folder)
    cccl = fi / f"cccl-{lower.CCCL_REV}"
    dep = Path(lower.__file__).parent
    so = build(
        src,
        includes=[dep, fi / "include", cccl / "libcudacxx/include", cccl / "cub", cccl / "thrust"],
        extra=(dep / "norm.cuh").read_bytes() + lower.HEADERS_SHA256.encode(),
        prefix=False,
    )
    return lower.Library(macros, ids, so, so.with_name("misc.cu"))
