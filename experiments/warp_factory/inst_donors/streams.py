"""Vectorized lowerings for independent, isomorphic lane programs.

The binding permits rematerializing an immutable query in each reader and
coalescing consecutive 1 KiB transfers issued by one warp. A live KV row is
produced separately and is never part of the bulk transaction.
"""

from dataclasses import replace
from itertools import groupby


def launch(program, plan, grid, block, lines):
    args = ", ".join(f"{kind} p{i}" for i, kind in enumerate(program.ports))
    n = len(program.ports)
    code = [f"__global__ void __launch_bounds__({plan['threads']}) KERNEL({args}) {{"]
    if lines[0] == "cudaGridDependencySynchronize();":
        code.append(lines.pop(0))
    if plan["trigger"]:
        code.append("cudaTriggerProgrammaticLaunchCompletion();")
    code.extend(lines)
    code.append("}")
    code.append(f"""
    extern "C" int LAUNCH(void** ptr,cudaStream_t stream) {{
        void* args[{n}]; for(int i=0;i<{n};i++) args[i]=ptr+i;
        cudaLaunchConfig_t cfg{{}};
        cfg.gridDim=dim3({grid}); cfg.blockDim=dim3({block}); cfg.stream=stream;
    """)
    if plan["acquire"]:
        code.append("""cudaLaunchAttribute attr{};
            attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;
            attr.val.programmaticStreamSerializationAllowed=1;
            cfg.attrs=&attr; cfg.numAttrs=1;""")
    code.append("return cudaLaunchKernelExC(&cfg,(const void*)KERNEL,args); }")
    return "\n".join(code) + "\n"


def transfers(owners):
    # Contiguous tensor subviews with the same issue warp can be transferred
    # with one instruction. Different owners submit independent transactions.
    for port in (3, 4):
        for w, rows in groupby(range(4), key=lambda z: owners[2 * z + port - 3]):
            rows = list(rows)
            yield port, w, rows[0] * 8, len(rows) * 8


def max_depth(program):
    # Static allocation per CTA, including both generations of mbarriers.
    size = sum(v.shared for v in contracts(program) if v.view >= 0)
    return min(program.steps, (48 * 1024) // (size + 16))


def scan(program, plan, capacity, splits, choice, *, profile=False):
    owner = dict(plan["ops"])
    slots = choice["slots"]
    members = [owner[i] for i in range(11, 23, 3)]
    if (
        sorted(members) != [0, 1, 2, 3]
        or any(owner[i + j] != owner[i] for i in range(11, 23, 3) for j in (1, 2))
        or owner[23] != owner[24]
        or owner[8] not in members
        or (choice.get("collective") and owner[23] not in members)
    ):
        raise ValueError("Incompatible lane layout for vector folding")
    if type(slots) is not int or not 1 <= slots <= max_depth(program):
        raise ValueError("Invalid static transfer depth")
    warps = plan["threads"] // 32
    z = (
        "warp"
        if members == [0, 1, 2, 3]
        else "(" + ":".join([f"warp=={w}?{i}" for i, w in enumerate(members)] + ["0"]) + ")"
    )
    copies = list(transfers(owner))
    joined = all(w >= 4 for _, w, _, _ in copies) and all(
        {w for p, w, *_ in copies if p == port} == {owner[port + 6]} for port in (3, 4)
    )
    wait = "cudaGridDependencySynchronize();" if plan["acquire"] else ""
    flat = choice.get("flat", False)
    part, kv, warp, y = (
        ("blockIdx.y", "blockIdx.x", "(threadIdx.y/4)", "threadIdx.y%4")
        if flat
        else ("blockIdx.x/8", "blockIdx.x%8", "threadIdx.z", "threadIdx.y")
    )

    def timed(index, code, witness=""):
        if not profile:
            return code
        return f"""{{
            unsigned long long tic=clock64();
            {code}
            {witness}
            cycles[{index}]+=clock64()-tic;
            ++observations[{index}];
        }}"""

    lines = [
        f"""
    using A=Attention<32,8,64,{capacity},8,4,4,8,{splits}>;
    constexpr int slots={slots}, step={splits * 32};
    int pos=*p9, part={part}, kv={kv}, warp={warp};
    int lane=({y})*8+threadIdx.x, z={z};
    int begin=part*32;
    if(begin>pos) {{ {wait} return; }}
    A a(kv,part,0,pos+1,{y},z);
    __shared__ A::Storage sm[slots];
    __shared__ wf_tile::Channel<slots,4,{len(copies)}> ch;
    if(!warp && !lane) ch.init();
    __syncthreads();
    auto issue=[&](int it) {{
        int start=begin+it*step;
        int slot=it%slots;
    """
    ]
    if profile:
        lines.insert(0, "unsigned long long cycles[4]={}, observations[4]={};")
        program = replace(program, ports=[*program.ports, "unsigned long long*"])
    append = []
    for i, field, expr, dest in (
        (9, "k", "rotate<64>(p0+(32+kv)*64,p1,p2,d)", 5),
        (10, "v", "p0[(40+kv)*64+d]", 6),
    ):
        append.append(f"""
            if(warp=={owner[i]}) {{
                #pragma unroll
                for(int d=lane;d<64;d+=32) {{
                    BF val={expr};
                    sm[slot].kv.{field}[(pos-first)*64+d]=val;
                    p{dest}[a.base+pos*64+d]=val;
                }}
            }}""")
    if joined:
        # Once a slot is acquired, its issuer may fill the locally owned
        # bytes before arriving at the same transaction completion barrier.
        lines.append("if(start+32>pos) { int first=start;")
        lines.extend(append)
        lines.append("__syncwarp(); }")
    for port, w, offset, length in copies:
        name = "k" if port == 3 else "v"
        if length == 32:
            lines.append(f"""if(warp=={w}) {{
                ch.bulk<4096>(it,lane,sm[slot].kv.{name},p{port}+a.base+size_t(start)*64,
                              min(32,pos-start)*128,128);
            }}""")
            continue
        lines.append(f"""
        if(warp=={w}) {{
            int n=max(0,min({length},pos-(start+{offset})));
            ch.bulk<{length * 128}>(it,lane,sm[slot].kv.{name}+{offset * 64},
                p{port}+a.base+(n?(start+{offset})*64:0),n*128,
                (pos>=start+{offset} && pos<start+{offset + length})?128:0);
        }}""")
    independent = joined or all(w >= 4 for _, w, _, _ in copies) and max(owner[9], owner[10]) < 4
    lines.append("};")
    if independent:
        early = "begin+32>pos"
        wait_after = f"!it && !({early})" if joined else "!it"
        if joined and wait:
            lines.append(f"if(warp>=4 && {early}) {{ {wait} }}")
        lines.append(f"""if(warp>=4) {{
            for(int it=0;begin+it*step<=pos;++it) {{
                ch.acquire(it);
                issue(it);
                if({wait_after}) {{ {wait} }}
            }}
        }} else {{""")
    else:
        lines.append("""#pragma unroll
        for(int j=0;j<slots;j++) if(begin+j*step<=pos) issue(j);""")
    lines += [
        wait,
        """
        if(warp<4) a.rope_q(p0,p1,p2);
        for(int it=0,first=begin; first<=pos; ++it,first+=step) {
            int slot=it%slots;
        """,
    ]
    if choice.get("late"):
        lines.append("if(warp<4) " + timed(0, "ch.consume(it);"))
    if not joined:
        lines.append("if(first+32>pos) {")
    barrier = 'asm volatile("barrier.sync 1,128;":::"memory");' if independent else "__syncthreads();"
    if not joined and independent and not choice.get("late") and slots < program.steps:
        # The reservation excludes the append from the DMA, but does not
        # retire the previous readers. Join them before any local overwrite.
        lines.append("if(it>=slots) " + barrier)
    if not joined:
        lines.extend(append)
        lines.extend([barrier, "}"])
    lines.append("if(warp<4) {")
    if not choice.get("late"):
        lines.append(timed(0, "ch.consume(it);"))
    if choice.get("short"):
        lines.append("if(first+8*z<=pos) {")
    lines.extend(
        [
            timed(1, "a.qk(sm[slot]);", 'asm volatile(""::"f"(a.scores[7]):"memory");'),
            timed(2, "a.online(first);", 'asm volatile(""::"f"(a.st.d):"memory");'),
            timed(3, "a.pv(sm[slot]);", 'asm volatile(""::"f"(a.st.o[7]):"memory");'),
        ]
    )
    if choice.get("short"):
        lines.append("}")
    lines.append("}")
    if independent:
        guard = "if(first+slots*step<=pos) " if choice.get("last_use") else ""
        lines.append(guard + "ch.release(it,lane); }")
    elif slots < program.steps:
        lines.append("""if(first+slots*step<=pos) {
            __syncthreads();
            issue(it+slots);
        }""")
    if choice.get("collective"):
        lines.append(f"""
        }}
        __syncthreads();
        if(warp>=4) return;
        a.merge_z(sm[0]);
        if(warp=={owner[23]}) a.publish(p7,p8);
        """)
    else:
        lines.append(f"""
        }}
        __syncthreads();
        if(warp<4) {{
            int row=z*4+a.y;
            a.st.o.store(sm[0].states.o+row*64+a.x*8);
            if(!a.x) {{sm[0].states.md[row*2]=a.st.m;sm[0].states.md[row*2+1]=a.st.d;}}
        }}
        __syncthreads();
        if(warp=={owner[23]}) {{
            A::State result;
            #pragma unroll
            for(int j=0;j<4;++j) {{
                int row=j*4+a.y;
                A::Vector o; o.load(sm[0].states.o+row*64+a.x*8);
                result.merge(o,sm[0].states.md[row*2],sm[0].states.md[row*2+1]);
            }}
            a.st=result;
            a.publish(p7,p8);
        }}
    """)
    if profile:
        lines.append("""if(warp<4 && !lane) {
            auto dst=p11+((part*8+kv)*4+warp)*8;
            #pragma unroll
            for(int j=0;j<4;j++) {dst[j]=cycles[j];dst[j+4]=observations[j];}
        }""")
    plan.update(shared_bytes=slots * (8192 + 16), transactions=len(copies), rematerialize={8: members})
    if choice.get("flat"):
        return launch(program, plan, f"8,{splits}", f"8,{warps * 4}", lines)
    return launch(program, plan, 8 * splits, f"8,4,{warps}", lines)


def gather(program, plan, splits, stripes):
    owner = dict(plan["ops"])
    start = 25
    final = owner[start + stripes]
    if any(owner[i] != final for i in (start + stripes + 1, start + stripes + 2)):
        raise ValueError("Final output needs a contiguous register chain")
    warps = plan["threads"] // 32
    lines = [
        "cudaGridDependencySynchronize();" if plan["acquire"] else "",
        f"""
        [[maybe_unused]] int pos=*p9, lane=threadIdx.x, warp=threadIdx.y, head=blockIdx.x;
        flashinfer::state_t<2> st;
        __shared__ float o[{stripes}][64], md[{stripes}][2];
    """,
    ]
    for n in (4, 8):
        if n < splits:
            lines.append(f"""if(pos<{32 * n}) {{
                if(warp=={final}) {{
                    merge_global<{splits},64,32,{n}>(st,p7,p8,head);
                    normalize<1,32,64,32,false>(st,p10,head);
                }}
                return;
            }}""")
    if all(owner[start + j] == j for j in range(stripes)) and final == 0 and warps == stripes:
        lines[1] = lines[1].split("__shared__")[0]
        lines.append(f"""merge_stripes<{splits},64,{splits},{stripes}>(st,p7,p8,head);
            if(!warp) normalize<1,32,64,32,false>(st,p10,head);""")
        plan.update(shared_bytes=stripes * 264)
        return launch(program, plan, 32, f"32,{warps}", lines)
    tasks = [[j for j in range(stripes) if owner[start + j] == w] for w in range(warps)]
    for k in range(max(map(len, tasks))):
        rows = [(w, js[k]) for w, js in enumerate(tasks) if k < len(js)]
        idx = (
            "warp"
            if len(rows) == warps and all(w == j for w, j in rows)
            else ":".join([f"warp=={w}?{j}" for w, j in rows] + ["-1"])
        )
        lines.append(f"""{{
            int j={idx};
            if(j>=0) {{
                flashinfer::state_t<2> v;
                #pragma unroll
                for(int r=0;r<{splits};r+={stripes}) {{
                    int i=head*{splits}+r+j;
                    flashinfer::vec_t<float,2> x;
                    x.load(p7+i*64+lane*2);
                    v.merge(x,p8[2*i],p8[2*i+1]);
                }}
                v.o.store(o[j]+lane*2);
                if(!lane) {{md[j][0]=v.m;md[j][1]=v.d;}}
            }}
        }}""")
    lines.append(f"""__syncthreads();
        if(warp=={final}) {{
            st.o.load(o[0]+lane*2); st.m=md[0][0]; st.d=md[0][1];
            #pragma unroll
            for(int j=1;j<{stripes};++j) {{
                flashinfer::vec_t<float,2> v; v.load(o[j]+lane*2);
                st.merge(v,md[j][0],md[j][1]);
            }}
            normalize<1,32,64,32,false>(st,p10,head);
        }}""")
    plan.update(shared_bytes=stripes * 264)
    return launch(program, plan, 32, f"32,{warps}", lines)


def lower(program, layout, choice):
    flags = {"short", "late", "collective", "flat", "bounded", "last_use"}
    if (
        not isinstance(choice, dict)
        or "slots" not in choice
        or set(choice) - flags - {"slots"}
        or any(type(choice[k]) is not bool for k in flags.intersection(choice))
    ):
        raise ValueError("Unknown or invalid stream implementation")
    a, b = layout["macros"]
    if [i for i, _ in a["ops"]] != list(range(25)) or [i for i, _ in b["ops"]] != list(
        range(25, len(program.graph))
    ):
        raise ValueError("Unexpected tile domains")
    capacity, splits, stripes = program.extent
    code = scan(program, a, capacity, splits, choice)
    if not choice.get("bounded"):
        code = code.replace(f"__launch_bounds__({a['threads']}) ", "")
    final = gather(program, b, splits, stripes)
    # The array lowering changes local operand formats. Replace the scalar
    # lane-buffer plan rather than reporting barriers that no longer exist.
    for group in (a, b):
        for field in ("sync", "sync_when", "reuse", "shared"):
            group.pop(field, None)
    a["execution"] = dict(choice)
    a["sync"] = ["transaction completion", "slot retirement", "CTA reduction"]
    b["sync"] = ["CTA reduction"]
    resources = contracts(program)
    for edge in layout["edges"]:
        src = edge["src"]
        if edge["data"] and resources[src].space != "register":
            edge["transport"] = resources[src].space
    return code, final


def contracts(program, bulk=True):
    """SM90 cost priors. Cycles are estimates, not hardware counters.

    ISA-level service counts use the independent instructions in a lane
    slice. Distinguish a replicated BF16 vector from a shared tensor view.
    """
    from inst_resources import Variant as V

    _, splits, stripes = program.extent
    data = "bf16[8,8]"
    query = "f32[8]"
    tail = "bf16[8]"
    moments = "f32[10]"
    partial = "f32[4]"
    v = []
    for i in range(8):
        if bulk:
            v.append(
                V(
                    (),
                    data,
                    (("tma", 4), ("issue", 2)),
                    350,
                    9,
                    shared=1024,
                    traffic=1024,
                    space="shared",
                    view=i % 2,
                )
            )
        else:
            v.append(V((), data, (("ldst", 8), ("issue", 8)), 360, 10, traffic=1024))
    v.append(
        V(
            (),
            query,
            (("fp32", 24), ("issue", 18), ("ldst", 8)),
            98,
            19,
            space="replicate" if bulk else "register",
            traffic=768,
            persist=8,
        )
    )
    for latency, cycles in ((72, 12), (34, 4)):
        v.append(
            V(
                (),
                tail,
                (("ldst", 4), ("fp32", cycles)),
                latency,
                10,
                space="shared" if bulk else "register",
                traffic=256,
            )
        )
    for _ in range(4):
        v += [
            V(
                (data, query, tail),
                query,
                (("fp32", 64), ("shuffle", 24), ("ldst", 8), ("issue", 80)),
                146,
                42,
            ),
            V((query,), "f32[11]", (("sfu", 18), ("fp32", 34), ("issue", 40)), 94, 14, persist=2),
            V(
                (data, "f32[11]", tail),
                moments,
                (("ldst", 8), ("fp32", 72), ("issue", 80)),
                106,
                40,
                space="shared" if bulk else "register",
                persist=8,
                shared=1056 if bulk else 0,
            ),
        ]
    v += [
        V((moments,) * 4, moments, (("fp32", 76), ("sfu", 16), ("ldst", 10)), 160, 32),
        V((moments,), "", (("ldst", 4),), 22, 5, traffic=1056, space="global"),
    ]
    for _ in range(stripes):
        n = splits // stripes
        v.append(
            V(
                (),
                partial,
                (("ldst", n * 2), ("fp32", n * 7), ("sfu", 4 * n)),
                340 + 24 * n,
                32,
                shared=264 if bulk else 0,
                traffic=264 * n,
                space="shared" if bulk else "register",
            )
        )
    v += [
        V((partial,) * stripes, partial, (("fp32", 7 * stripes), ("sfu", 4 * stripes)), 24 * stripes, 24),
        V((partial,), "bf16[2]", (("sfu", 4), ("fp32", 3)), 19, 6),
        V(("bf16[2]",), "", (("ldst", 1),), 8, 2, space="global", traffic=128),
    ]
    return v
