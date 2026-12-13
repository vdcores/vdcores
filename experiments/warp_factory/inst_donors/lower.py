"""Lower small decode SSA domains to CUDA. Each emitted TU remains in the build cache."""
from __future__ import annotations

import ctypes
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "donors"))
from flashinfer_decode import acquire_sources, HEADERS_SHA256, CCCL_SHA256, CCCL_REV, ROOT


if __package__:
    from .tiles import bind_tiles, lower_tiles, lower_pointwise
    from .operands import ATT, MERGE, NORM, ROPE, check_operands, cut_formals
else:
    sys.path.insert(0, str(HERE.parent))
    from inst_donors.tiles import bind_tiles, lower_tiles, lower_pointwise
    from operands import ATT, MERGE, NORM, ROPE, check_operands, cut_formals
from llama.inst_warp_order import WarpOrder, attention_site, wrap

from inst_composition import scratch_bytes

KINDS = {"norm", "norm_reduce", "norm_apply", "rope", "attn_chunk", "attn_row", "attn_merge",
         "attn_scores", "attn_values", "pointwise", "gate", "silu", "mul", "residual_add"}


def pointwise_instructions(macro):
    """SSA register allocation for any ordered DAG of supported vector operations."""
    regs={}
    code=[]
    for index,name in enumerate(macro["inputs"]):
        regs[name]=f"r{len(regs)}"
        code.append(f"flashinfer::vec_t<BF,8> {regs[name]};{regs[name]}.load(p{index}+base);")
    arities={"silu":1,"mul":2,"residual_add":2}
    for pos,inst in enumerate(macro["insts"]):
        for source in macro["attrs"].get("await_sources",{}).get(str(pos),()):
            code.append(f"wf_inst::await_completion<{source}>(threadIdx.x);")
        op=inst["op"]
        if op not in arities or len(inst["inputs"])!=arities[op] or len(inst["outputs"])!=1:
            raise ValueError(f"Unsupported pointwise instruction {inst}")
        if any(n not in regs for n in inst["inputs"]):
            raise ValueError(f"Pointwise operand unavailable at {inst['op']}")
        src=[regs[n] for n in inst["inputs"]]
        dst=inst["outputs"][0]
        if dst in regs: raise ValueError(f"Pointwise SSA redefinition {dst}")
        reg=regs[dst]=f"r{len(regs)}"
        operands=",".join(f"{r}[i]" for r in src)
        expr=f"wf_inst::{op}({operands})"
        code += [f"flashinfer::vec_t<BF,8> {reg};","#pragma unroll",f"for(int i=0;i<8;++i) {reg}[i]={expr};"]
        if pos in macro["attrs"].get("publish_tokens",()):
            code.append(f"wf_inst::publish_completion<{pos}>(&{reg}[0]);")
    for index,name in enumerate(macro["outputs"],len(macro["inputs"])):
        code.append(f"{regs[name]}.store(p{index}+base);")
    return code


def ordered_attention(inst, code, positions, vector_width, ticket, count):
    if "order_wait" not in inst:
        return code
    # Online d depends on every exponentiation. QK and PV have independent
    # vector results, so publish each before the nonblocking arrival.
    inputs = {"attn_qk": "a.q[0]", "attn_online": "a.scores[0]", "attn_pv": "a.scores[0]"}
    if inst["op"] == "attn_online":
        checkpoint = "order_scratch[a.tid]=a.st.d;"
    else:
        name, length = ("scores", positions) if inst["op"] == "attn_qk" else ("st.o", vector_width)
        checkpoint = f"\n#pragma unroll\nfor(int j=0;j<{length};++j) order_scratch[a.tid]=a.{name}[j];"
    return wrap(inst, code, "a.tid", ticket, count, input_reg=inputs[inst["op"]], checkpoint=checkpoint)


def region_branch(regions, index):
    if index+1 == len(regions):
        return "else {" if index else "{"
    # pos is zero-based and includes the current append.
    limit = regions[index+1]["start"] - 1
    return ("else " if index else "") + f"if(pos<{limit}) {{"


def generation_tiles(macro, q, kv, dim, capacity, stride, early_cache):
    attrs = macro["attrs"]
    regions = attrs.get("kv_regions") or [dict(attrs, splits=stride)]
    expected = dict(macro)
    bind_tiles(expected, regions, dim)
    programs = macro.get("tile_loops", expected["tile_loops"])
    if programs != expected["tile_loops"]:
        raise ValueError("Physical placement disagrees with the live tile region")
    groups = min(q//r["y"] for r in regions)
    blocks = max(q//r["y"]*r["splits"] for r in regions)
    shape = (groups, blocks//groups, 1)
    lines = ["const int pos=*cursor;"]
    for i, r in enumerate(regions):
        x, y, z, t = (r[n] for n in "xyzt")
        lines.append(f"using A{i}=Attention<{q},{kv},{dim},{capacity},{x},{y},{z},{t},{stride}>;")
    # A block takes exactly one path. Overlay the KV and reduction scratch
    # even when different paths have different physical tile shapes.
    fields = " ".join(f"A{i}::Storage s{i}[{p['plan']['choice']['slots']}];"
                      for i, p in enumerate(programs))
    if scratch_bytes(expected):
        lines += [f"union Scratch {{ {fields} }};", "extern __shared__ __align__(16) char ring[];",
                  "auto& scratch=*reinterpret_cast<Scratch*>(ring);"]
    else:
        lines.append(f"__shared__ union Scratch {{ {fields} }} scratch;")
    for i, r in enumerate(regions):
        y, z, t = (r[n] for n in "yzt")
        scale = (q//y)//groups
        lines.extend([region_branch(regions, i), f"using A=A{i}; auto& sm=scratch.s{i};",
                      f"int part=blockIdx.y/{scale}, group=blockIdx.x+(blockIdx.y%{scale})*{groups};"])
        if q//y*r["splits"] < blocks:
            wait = "cudaGridDependencySynchronize();" if early_cache else ""
            lines.append(f"if(part>={r['splits']}) {{ {wait} return; }}")
        if y == attrs["y"] and not programs[i]["plan"]["choice"]["producer_warps"]:
            lines.append("A a(group,part,0,pos+1);")
        else:
            lines.extend(["int yz=threadIdx.y+blockDim.y*threadIdx.z;",
                          f"A a(group,part,0,pos+1,yz%{y},(yz/{y})%{z});"])
        lines.extend(lower_tiles(programs[i], dim, z*t*r["splits"], early_cache,
                                 macro.get("profile_tiles", False)))
        lines.append("}")
    return shape, programs[0]["plan"]["threads"], lines


def generation_merge(regions, stride, dim):
    warps = max(r["merge_warps"] for r in regions)
    lines = ["const int pos=*cursor;"]
    for i, r in enumerate(regions):
        tile, splits, workers = r["z"]*r["t"], r["splits"], r["merge_warps"]
        lines.append(region_branch(regions, i))
        if workers < warps:
            lines.append(f"if(threadIdx.y>={workers}) return;")
        # A larger tile can strand previously live slots. Until the new
        # schedule overwrites the row, read precisely the active prefix.
        if i and r["start"] <= (splits-1)*tile:
            lines.append(f"if(pos<{(splits-1)*tile}) {{ if(threadIdx.y) return; "
                         f"merge_prefix<{stride},{dim},32>(st,p0,p1,blockIdx.x,pos/{tile}+1); }} else")
        elif not i:
            for parts in (4, 8):
                if parts < splits:
                    lines.append(f"if(pos<{parts*tile}) {{ if(threadIdx.y) return; "
                                 f"merge_global<{stride},{dim},32,{parts}>(st,p0,p1,blockIdx.x); }} else")
        if workers > 1:
            lines.append(f"merge_stripes<{stride},{dim},{splits},{workers}>(st,p0,p1,blockIdx.x);")
        else:
            lines.append(f"merge_global<{stride},{dim},32,{splits}>(st,p0,p1,blockIdx.x);")
        lines.append("}")
    if warps > 1:
        lines.append("if(threadIdx.y) return;")
    return f"dim3(32,{warps})", "\n".join(lines)


def emit(macro, model, batch, context):
    if macro["kind"] == "fragment":
        return macro["code"]
    k, attrs = macro["kind"], macro["attrs"]
    ops = tuple(i["op"] for i in macro["insts"])
    order = WarpOrder.parse(attrs.get("warp_order"))
    site = attention_site(macro, order) if order else None
    if order and site is None:
        raise ValueError("No matching attention warp phase in this macro")
    for pos, inst in enumerate(macro["insts"]):
        expected = site[1] if site and site[0] == pos else None
        if any(inst.get(key) != expected for key in ("order_wait", "order_arrive")):
            raise ValueError("Invalid attention warp order endpoints")
    embed = bool(attrs.get("embed", False))
    fused = bool(attrs.get("fused_rope", False))
    patterns = {"norm": (("embed.gather",) if embed else ()) + NORM, "norm_reduce": NORM[:3],
                "norm_apply": NORM[-1:], "rope": ROPE, "attn_chunk": (ROPE if fused else ()) + ATT,
                "attn_row": (ROPE if fused else ()) + ATT + MERGE, "attn_merge": MERGE,
                "attn_scores": (ROPE if fused else ()) + ATT[:2], "attn_values": ATT[-1:],
                "gate": ("silu", "mul"), "silu": ("silu",), "mul": ("mul",),
                "residual_add": ("residual_add",)}
    if k!="pointwise" and (k not in patterns or ops != patterns[k]):
        raise ValueError(f"Unsupported instruction sequence for {k}: {ops}")
    nin, nout = len(macro["inputs"]), len(macro["outputs"])
    if k!="pointwise":
        fi,fo=cut_formals(k,attrs)
        if (nin,nout)!=(len(fi),len(fo)):
            raise ValueError(f"Wrong number of macro operands for {k}")
        check_operands(macro)
    if attrs.get("out_layout","row") not in ("row","mma-B"):
        raise ValueError(f"Unknown physical output layout for {k}")
    clustered = bool(attrs.get("cluster_merge"))
    if clustered and k != "attn_row":
        raise ValueError("Cluster merge requires full attention instructions")
    S, B = int(context), int(batch)
    if B<1:
        raise ValueError("Batch must be positive")
    if k.startswith("norm"):
        H = int(attrs["width"] if "width" in attrs else model["hidden"])
        if H <= 0 or H % 8 or B > 8:
            raise ValueError("Norm requires full BF16 vectors and up to eight requests")
    if k.startswith("attn") or k=="rope":
        H, D, Q, K = (model[n] for n in ("hidden","head_dim","heads","kv_heads"))
        if H != D*Q or Q%K or D not in (64,128) or B>8 or S<=0:
            raise ValueError("Expected BF16 Llama decode dimensions")
    padding=str(bool(attrs.get("padding_initialized",False))).lower()
    ranks = attrs.get("norm_cluster",1) if k=="norm" else 1
    sig = ["BF*"]*(nin+nout)
    body = []
    if k=="pointwise" and attrs.get("acquire"):
        width=int(attrs["width"])
        for idx in attrs["prefetch_args"]:
            body.append(f'if((blockIdx.x*128+threadIdx.x)*8<{B*width}) asm volatile("prefetch.global.L2 [%0];" :: "l"(p{idx}+(blockIdx.x*128+threadIdx.x)*8) : "memory");')
    early_cache = bool(
        attrs.get("acquire") and (fused or attrs.get("live_prefix")) and k in ("attn_row", "attn_chunk", "attn_scores")
    )
    if attrs.get("acquire") and k == "norm" and not embed:
        body.append(
            f'for(int j=threadIdx.x*8;j<{H};j+=blockDim.x*8) asm volatile("prefetch.global.L2 [%0];" :: "l"(p1+j) : "memory");'
        )
    if attrs.get("acquire") and k == "rope" and attrs.get("live_prefix"):
        body.append('if(!blockIdx.x && !(threadIdx.x%64)) asm volatile("prefetch.global.L2 [%0]; prefetch.global.L2 [%1];"::"l"(p1+threadIdx.x),"l"(p2+threadIdx.x):"memory");')
    if attrs.get("acquire") and not early_cache:
        body.append("cudaGridDependencySynchronize();")
    if attrs.get("trigger"):
        body.append("cudaTriggerProgrammaticLaunchCompletion();")
    if k.startswith("norm"):
        if ranks not in (1,2,4,8,16) or H%(8*ranks):
            raise ValueError("Clustered norm needs whole BF16 vectors per rank")
        n=int(attrs.get("threads", min(1024,max(32,H//(8*ranks)))))
        if n not in (32,64,128,256,512,1024):
            raise ValueError(f"Unsupported norm CTA width {n}")
        fragments=attrs.get("out_layout","row")=="mma-B"
        grid,block=f"dim3({B},{ranks})",f"dim3({n})"
        body += [f"Norm<{H//ranks},{n}> a;", f"int b=blockIdx.x, offset=blockIdx.y*{H//ranks};"]
        if k!="norm_apply":
            body.append(f"__shared__ float scratch[{max(n//32,2) if ranks>1 else n//32}];")
        eps=format(float(model.get("eps",1e-5)),".16e")+"f"
        rounding=next((i.get("attrs",{}) for i in macro["insts"] if i["op"]=="norm_apply"),{})
        if "stage_norm" in attrs and "stage_norm" in rounding and attrs["stage_norm"]!=rounding["stage_norm"]:
            raise ValueError("Conflicting norm_apply rounding requirements")
        stage=str(bool(rounding.get("stage_norm",attrs.get("stage_norm",False)))).lower()
        if k=="norm_reduce":
            sig[-1]="float*"
        if k=="norm_apply":
            sig[2]="float*"
            body+= [f"a.load(p0+b*{H});", "float inv=p2[b];"]
        if embed:
            sig[0]="const int64_t*"
        row=f"p1+p0[b]*{H}" if embed else f"p0+b*{H}"
        row += "+offset"
        gamma="p2" if embed else "p1"
        reduce="reduce_in_each_warp" if attrs.get("warp_broadcast") else "reduce"
        if ranks>1:
            reduce=f"cluster_inverse<{ranks}>"
        statements={"embed.gather":f"const BF* embedding_row={row};",
                    "norm_load":f"a.load({'embedding_row' if embed else row});",
                    "norm_sumsq":"float sum=a.sumsq();",
                    "norm_reduce":f"float inv=a.{reduce}(sum,scratch,{eps});",
                    "norm_apply":f"a.apply<{B},{str(fragments).lower()},{stage},{padding},{H}>({gamma},inv,p{nin+nout-1},b,offset);"}
        for op in ops:
            body.append(statements[op])
            if embed and op=="norm_load":
                body.append(f"a.publish(p3+b*{H}+offset);")
        if k=="norm_reduce":
            body.append("if(threadIdx.x==0) p1[b]=inv;")
    elif k=="rope":
        grid,block=f"dim3({Q+K},{B})",f"dim3({D})"
        pos = "*cursor" if attrs.get("live_prefix") else S-1
        body += [f"int b=blockIdx.y,h=blockIdx.x,d=threadIdx.x; const BF* raw=p0+b*{(Q+2*K)*D};",
                 f"if(h<{Q}) p5[(b*{Q}+h)*{D}+d]=rotate<{D}>(raw+h*{D},p1,p2,d);",
                 f"else {{int kv=h-{Q};size_t off=((b*{K}+kv)*{S}+{pos})*{D}+d;",
                 f"p6[off]=rotate<{D}>(raw+h*{D},p1,p2,d);p7[off]=raw[(h+{K})*{D}+d];}}"]
    elif k.startswith("attn"):
        X,Y,Z,T=(int(attrs.get(n,v)) for n,v in zip("xyzt",(16,4,4,16)))
        if X not in (8,16,32) or D//X>8 or Y<=0 or Q//K%Y or Z<=0 or T<=0 or X*Y*Z>1024:
            raise ValueError(f"Bad attention geometry {(X,Y,Z,T)}")
        if max(4*Z*T*D,4*Z*Y*(D+2)) + (4*X*Y*Z if order else 0)>48*1024 or X*Y*Z%32:
            raise ValueError("Attention needs whole warps and at most 48 KiB of static CTA scratch")
        dynamic = "generation_chunks" in attrs
        C=attrs["generation_chunks"] if dynamic else (S+Z*T-1)//(Z*T)
        if dynamic and (not (fused or attrs.get("live_prefix")) or clustered or order or k not in ("attn_chunk", "attn_merge")):
            raise ValueError("Generation needs a fused rotary chunk and an independent state merge")
        fragments=str(attrs.get("out_layout","row")=="mma-B").lower()
        if k=="attn_merge":
            grid,block=f"dim3({B*Q})","dim3(32)"
            sig[:2]=["float*","float*"]
            merge = (f"merge_slices<{C},{Z},{D},32>(st,p0,p1,blockIdx.x);" if attrs.get("state_slices")
                     else f"merge_global<{C},{D},32>(st,p0,p1,blockIdx.x);")
            if attrs.get("kv_regions"):
                block, merge = generation_merge(attrs["kv_regions"], C, D)
            elif dynamic and not attrs.get("neutral_partials"):
                merge = f"merge_prefix<{C},{D},32>(st,p0,p1,blockIdx.x,min({C},*cursor/{Z*T}+1));"
            body += [f"flashinfer::state_t<{D//32}> st;", merge,
                     f"normalize<{B},{Q},{D},32,{fragments},{padding}>(st,p2,blockIdx.x);"]
        elif dynamic:
            if B != 1:
                raise ValueError("Live KV tiles require batch one")
            block=f"dim3({X},{Y},{Z})"
            sig[-2:]=["float*","float*"]
            (nx, ny, nz), physical, tiles = generation_tiles(macro,Q,K,D,S,C,early_cache)
            grid = f"dim3({nx},{ny},{nz})"
            if physical != X*Y*Z:
                block=f"dim3({X},{physical//X},1)"
            body += tiles
        else:
            split = k != "attn_row" or clustered
            if clustered and not 2 <= C <= 16:
                raise ValueError("Attention requires two through sixteen CTAs per cluster")
            grid,block=f"dim3({Q//Y},{C if split else 1},{B})",f"dim3({X},{Y},{Z})"
            body += [f"using A=Attention<{Q},{K},{D},{S},{X},{Y},{Z},{T}>;",
                     "A a; __shared__ A::Storage sm;"]
            if order:
                body.append(f"__shared__ volatile float order_scratch[{X*Y*Z}];")
            if k=="attn_values":
                sig[0]=sig[2]="float*"
                body += [f"a.stage<false,false,true>(sm,nullptr,p1,blockIdx.y*{Z*T});",
                         "a.import_scores(p0);", "__syncthreads();", ordered_attention(macro["insts"][-1], "a.pv(sm);", T, D//X, "0", "1"), "a.export_pv(p2);"]
            else:
                read_v = str(k != "attn_scores").lower()
                if early_cache:
                    body += [
                        f"a.stage<true,true,{read_v}>(sm,p3,p4,blockIdx.y*{Z * T});",
                        "cudaGridDependencySynchronize();",
                    ]
                body += ["a.rope_q(p0,p1,p2);" if fused else "a.load_q(p0);",
                     "int begin=blockIdx.y;" if split else "int begin=0;",
                     f"for(int block=begin;block<{'begin+1' if split else C};++block) {{",
                     f"int first=block*{Z*T};"]
                read_v=str(k!="attn_scores").lower()
                if fused:
                    if not early_cache or not split:
                        guard = "if(block!=begin) " if early_cache else ""
                        body.append(guard + f"a.stage<true,true,{read_v}>(sm,p3,p4,first);")
                    body.append("a.rope_kv(sm,p0,p1,p2,p5,p6,first);")
                else:
                    vals="nullptr" if k=="attn_scores" else "p2"
                    body += [f"a.stage<false,true,{read_v}>(sm,p1,{vals},first);"]
                body.append("__syncthreads();")
                statements={"attn_qk":"a.qk(sm);","attn_online":"a.online(first);","attn_pv":"a.pv(sm);"}
                for inst in macro["insts"]:
                    if inst["op"] in statements:
                        body.append(ordered_attention(inst, statements[inst["op"]], T, D//X,
                                                      "block-begin", "1" if split else str(C)))
                body += ["__syncthreads();", "}"]
                if k=="attn_scores":
                    sig[-2:]=["float*","float*"]
                    body.append(f"a.export_scores(p{nin+nout-2},p{nin+nout-1});")
                else:
                    body.append("a.merge_z(sm);")
                    if clustered:
                        body += [
                            "a.merge_cluster(sm);",
                            "if(blockIdx.y!=0 || threadIdx.z!=0) return;",
                        ]
                    else:
                        body.append("if(threadIdx.z!=0) return;")
                    if split and not clustered:
                        sig[-2:]=["float*","float*"]
                        body.append(f"a.publish(p{nin+nout-2},p{nin+nout-1});")
                    else:
                        body.append(f"normalize<{B},{Q},{D},{X},{fragments},{padding}>(a.st,p{nin+nout-1},a.row);")
    elif k=="pointwise" and macro.get("tile_loops"):
        grid, block, code = lower_pointwise(macro)
        body += code
    else:
        width=int(attrs["width"] if "width" in attrs else model["hidden" if k=="residual_add" else "intermediate"])
        n=128
        per=8
        grid,block=f"dim3({(B*width+n*per-1)//(n*per)})",f"dim3({n})"
        if width%per:
            raise ValueError("Elementwise width must be a multiple of 8")
        body += [f"int base=(blockIdx.x*blockDim.x+threadIdx.x)*{per};",
                 f"if(base>={B*width}) return;",*pointwise_instructions(macro)]
    loads = macro.get("early_loads", [])
    if loads:
        # The numeric block ranks are unchanged. Additional x ranks, when
        # requested, execute only the independent memory instructions.
        if k == "norm":
            nx, ny, nz = B, ranks, 1
        elif k == "attn_merge":
            nx, ny, nz = B * Q, 1, 1
        elif not (k == "attn_chunk" and dynamic):
            nx, ny, nz = Q // Y, C if split else 1, B
        extra = max((r["workers"] + ny * nz - 1) // (ny * nz) for r in loads)
        grid = f"dim3({nx + extra},{ny},{nz})"
        prefix = [
            f"const int yz=blockIdx.y+blockIdx.z*{ny};",
            "const int tid=threadIdx.x+blockDim.x*(threadIdx.y+blockDim.y*threadIdx.z);",
        ]
        for r in loads:
            ptr = len(sig)
            sig.append("const char*")
            size, chunk = r["bytes"], r["chunk"]
            dedicated = bool(r["workers"])
            prefetch_ranks = extra if dedicated else nx
            guard = f"blockIdx.x>={nx}" if dedicated else f"blockIdx.x<{nx}"
            start = f"(blockIdx.x-{nx})" if dedicated else "blockIdx.x"
            prefix.append(f"""if({guard} && tid==0) {{
                for(int offset=({start}+yz*{prefetch_ranks})*{chunk};offset<{size};offset+={prefetch_ranks * ny * nz * chunk}) {{
                    unsigned n=min({chunk},{size}-offset);
                    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p{ptr}+offset),"r"(n):"memory");
                }}
            }}""")
        if extra:
            trigger = "cudaTriggerProgrammaticLaunchCompletion();" if attrs.get("trigger") else ""
            prefix.append(f"if(blockIdx.x>={nx}) {{{trigger} return;}}")
        body=prefix+body
    args=",".join(t+" p"+str(i) for i,t in enumerate(sig))
    if "decode.position" in macro.get("state_inputs", ()):
        args += ",const int* cursor"
        sig.append("const int*")
    if macro.get("profile_tiles"):
        args += ",unsigned long long* cycles"
        sig.append("unsigned long long*")
    kernel='\n'.join(body)
    ranks = C if clustered else ranks
    shared = scratch_bytes(macro)
    placements = macro.get("tile_loops", [])
    bounds = f"__launch_bounds__({placements[0]['plan']['threads']}) " if placements and placements[0]["plan"]["threads"] > 512 else ""
    content = f"__global__ void {bounds}KERNEL({args}) {{\n{kernel}\n}}\n"
    if shared:
        content += f'extern "C" int prepare_KERNEL() {{return cudaFuncSetAttribute(KERNEL,cudaFuncAttributeMaxDynamicSharedMemorySize,{shared});}}\n'
    if ranks > 1:
        content += f'extern "C" int inspect_KERNEL(int* maximum,int* active) {{return wf_cluster::inspect((const void*)KERNEL,{grid},{block},{ranks},maximum,active);}}\n'
    content+=f'extern "C" int LAUNCH(void** ptr,cudaStream_t stream) {{\n'
    content+=f'void* args[{len(sig)}]; for(int i=0;i<{len(sig)};++i) args[i]=ptr+i;\n'
    if ranks > 1:
        return content+f'return wf_cluster::launch((const void*)KERNEL,args,{grid},{block},{ranks},{str(bool(attrs.get("acquire"))).lower()},stream);}}\n'
    if attrs.get("acquire"):
        content+=f"""cudaLaunchAttribute attr{{}};
attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr.val.programmaticStreamSerializationAllowed=1;
cudaLaunchConfig_t cfg{{}};
cfg.gridDim={grid}; cfg.blockDim={block}; cfg.dynamicSmemBytes={shared}; cfg.stream=stream; cfg.attrs=&attr; cfg.numAttrs=1;
return cudaLaunchKernelExC(&cfg,(const void*)KERNEL,args);
}}
"""
    else:
        content+=f'return cudaLaunchKernel((const void*)KERNEL,{grid},{block},args,{shared},stream);\n}}\n'
    return content


class Library:
    def __init__(self, macrolist, indices, so, source, context):
        self.source=source
        self.so=so
        self.lib=ctypes.CDLL(str(so))
        self.cluster_info={}
        self.bindings={}
        self.symbols={}
        prepared=set()
        for m,idx in zip(macrolist,indices,strict=True):
            if (scratch_bytes(m) or m["attrs"].get("shared_bytes", 0)>48*1024) and idx not in prepared:
                rc=getattr(self.lib, f"prepare_inst_{idx}")()
                if rc:
                    raise RuntimeError(f"CUDA error {rc} enabling opt-in shared memory")
                prepared.add(idx)
            self.symbols[m["id"]]=f"inst_{idx}"
            attrs = m["attrs"]
            ranks = attrs.get("norm_cluster", 1) if m["kind"] == "norm" else 1
            if attrs.get("fabric") == "cluster":
                ranks = attrs["cta_ranks"]
            if attrs.get("cluster_merge"):
                chunk = attrs.get("z", 4) * attrs.get("t", 16)
                ranks = (context + chunk - 1) // chunk
            if ranks > 1:
                from inst_cluster import inspect
                self.cluster_info[m["id"]]=inspect(self.lib,f"inspect_inst_{idx}",ranks)
            fn=getattr(self.lib,f"launch_{idx}")
            fn.argtypes=[ctypes.POINTER(ctypes.c_void_p),ctypes.c_void_p]
            fn.restype=ctypes.c_int
            names = m["inputs"]+m["outputs"]+[("weight_packets",r["consumer"]) for r in m.get("early_loads",[])]
            if "decode.position" in m.get("state_inputs", ()):
                names.append("decode.position")
            if m.get("profile_tiles"):
                names.append(("cycles", m["id"]))
            self.bindings[m["id"]]=(fn,tuple(m.get("ports", names)),m["kind"],attrs)
    def run(self,macro,buffers,stream):
        fn,names,k,attrs=self.bindings[macro["id"]]
        tensors=[buffers[n] for n in names]
        if not all(t.is_cuda and t.is_contiguous() and t.device==tensors[0].device for t in tensors):
            raise ValueError(f"{k} needs contiguous tensors on one CUDA device")
        ptr=[t.data_ptr() for t in tensors]
        if k=="rope" and ptr[3:5]!=ptr[6:8] or k in ("attn_scores","attn_chunk","attn_row") and attrs.get("fused_rope") and ptr[3:5]!=ptr[5:7]:
            raise ValueError("K/V outputs must alias their preceding cache versions")
        args=(ctypes.c_void_p*len(ptr))(*ptr)
        rc=fn(args,stream)
        if rc:
            raise RuntimeError(f"{macro['id']} launch failed with CUDA error {rc}")


def upstream_sources():
    directory = ROOT / "build/warp_factory/donors"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return acquire_sources(directory)


def compile_many(macros,model,batch,context):
    """Build from the declared ordered instruction lists, sharing code across layers."""
    macros=list(macros)
    directory=ROOT/"build/warp_factory/inst-donors"
    directory.mkdir(parents=True,exist_ok=True)
    blocks={}
    ids=[]
    for m in macros:
        code=emit(m,model,batch,context)
        ids.append(blocks.setdefault(code,len(blocks)))
    src='#include "../inst_cluster.cuh"\n#include "pointwise.cuh"\n#include "attention.cuh"\n#include "../inst_tile.cuh"\n'
    for block,i in blocks.items():
        src+=block.replace("KERNEL",f"inst_{i}").replace("LAUNCH",f"launch_{i}")
    flags=["-O3","-std=c++17","-arch=sm_90a","-shared","-Xcompiler=-fPIC"]
    key=hashlib.sha256(src.encode()+b"".join((HERE/n).read_bytes() for n in ("pointwise.cuh","norm.cuh","attention.cuh","../inst_tile.cuh","../inst_cluster.cuh"))
                       +subprocess.check_output(["nvcc","--version"])
                       +str(flags).encode()+(HEADERS_SHA256+CCCL_SHA256).encode()).hexdigest()[:24]
    source=directory/(key+".cu")
    so=source.with_suffix(".so")
    with source.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not so.exists():
            upstream = upstream_sources()
            cccl=upstream/f"cccl-{CCCL_REV}"
            source.write_text(src)
            includes=[HERE,upstream/"include",cccl/"libcudacxx/include",cccl/"cub",cccl/"thrust"]
            with TemporaryDirectory(dir=directory) as tmp:
                output=Path(tmp)/so.name
                subprocess.run(["nvcc",*flags,*[f"-I{p}" for p in includes],str(source),"-o",str(output)],check=True)
                os.replace(output,so)
    return Library(macros,ids,so,source,context)
