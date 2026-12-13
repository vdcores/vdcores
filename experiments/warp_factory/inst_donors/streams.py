"""Vectorized lowerings for independent, isomorphic lane programs.

The binding permits rematerializing an immutable query in each reader and
coalescing consecutive transfers issued by one warp. A live KV row is
produced separately and is never part of the bulk transaction.
"""

from dataclasses import replace
from itertools import groupby


def launch(program, plan, grid, block, lines):
    args = ", ".join(f"{kind} p{i}" for i, kind in enumerate(program.ports))
    n = len(program.ports)
    code = [f"__global__ void __launch_bounds__({plan['threads']}) KERNEL({args}) {{"]
    if program.entry:
        code.append(program.entry)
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
    if plan.get("shared_bytes", 0) > 48 * 1024:
        dynamic = plan["dynamic_bytes"]
        code.append(f"cfg.dynamicSmemBytes={dynamic};")
        code.append("return cudaLaunchKernelExC(&cfg,(const void*)KERNEL,args); }")
        code.append(
            f'extern "C" int prepare_KERNEL() {{return cudaFuncSetAttribute(KERNEL,cudaFuncAttributeMaxDynamicSharedMemorySize,{dynamic});}}'
        )
        return "\n".join(code) + "\n"
    code.append("return cudaLaunchKernelExC(&cfg,(const void*)KERNEL,args); }")
    return "\n".join(code) + "\n"


def transfers(owners, strips, depth):
    # Contiguous tensor subviews with the same issue warp can be transferred
    # with one instruction. Different owners submit independent transactions.
    for port in (3, 4):
        for w, rows in groupby(range(strips), key=lambda z: owners[2 * z + port - 3]):
            rows = list(rows)
            yield port, w, rows[0] * depth, len(rows) * depth


def max_depth(program):
    # SM90 opt-in allocation, including both generations of mbarriers.
    size = sum(v.shared for v in contracts(program) if v.view >= 0)
    return min(program.steps, (227 * 1024) // (size + 16))


def scan(program, plan, capacity, splits, choice, *, profile=False):
    owner = dict(plan["ops"])
    slots = choice["slots"]
    dim, x, strips, depth = program.geometry
    tile = strips * depth
    heads = 32 // x
    planes = 4 // heads
    width = planes * strips
    vector = dim // x
    q = 2 * strips
    chains = range(q + 3, q + 3 + width * 3, 3)
    reduce = chains.stop
    members = [owner[i] for i in chains]
    if (
        sorted(members) != list(range(width))
        or any(owner[i + j] != owner[i] for i in chains for j in (1, 2))
        or owner[reduce] != owner[reduce + 1]
        or owner[q] not in members
        or (choice.get("collective") and owner[reduce] not in members)
    ):
        raise ValueError("Incompatible lane layout for vector folding")
    if type(slots) is not int or not 1 <= slots <= max_depth(program):
        raise ValueError("Invalid transfer depth")
    warps = plan["threads"] // 32
    index = (
        "warp"
        if members == list(range(width))
        else "(" + ":".join([f"warp=={w}?{i}" for i, w in enumerate(members)] + ["0"]) + ")"
    )
    copies = list(transfers(owner, strips, depth))
    joined = all(w >= width for _, w, _, _ in copies) and all(
        {w for p, w, *_ in copies if p == port} == {owner[q + port - 2]} for port in (3, 4)
    )
    wait = "cudaGridDependencySynchronize();" if plan["acquire"] else ""
    flat = choice.get("flat", False)
    part, kv, warp, y = (
        ("blockIdx.y", "blockIdx.x", f"(threadIdx.y/{heads})", f"threadIdx.y%{heads}")
        if flat
        else ("blockIdx.x/8", "blockIdx.x%8", "threadIdx.z", "threadIdx.y")
    )
    span = program.tiles.get("span", 1)
    if type(span) is not int or span < 1 or splits % span:
        raise ValueError("Tile order requires equal split groups")
    if span > 1:
        linear = "(blockIdx.y*8+blockIdx.x)" if flat else "blockIdx.x"
        part = f"{linear}/{8 * span}*{span}+{linear}%{span}"
        kv = f"{linear}/{span}%8"
    logical_y = y if planes == 1 else f"({y})+({index})%{planes}*{heads}"
    z = index if planes == 1 else f"({index})/{planes}"
    local = choice.get("local_async", False)
    if local and (
        planes != 1
        or not choice.get("short")
        or warps != width
        or not 2 <= slots <= 8
        or any(owner[2 * j + k] != members[j] for j in range(strips) for k in range(2))
    ):
        raise ValueError("Local asynchronous copies require a unique co-located reader for each view")
    shared = slots * (tile * dim * 4 + (0 if local else 16))
    private = program.tiles.get("private", False)
    peer = program.tiles.get("peer")
    if peer is not None and (
        planes != 2 or type(peer) is not int or not 0 <= peer < warps or peer == owner[reduce]
    ):
        raise ValueError("Expected two distinct owners for two independent output planes")
    if private:
        shared += strips * 4 * (dim + 2) * 4
        if shared > 227 * 1024 or choice.get("collective"):
            raise ValueError("Out-of-place reduction does not fit")
    scratch = "__shared__ A::Storage sm[slots];"
    if shared > 48 * 1024:
        plan["dynamic_bytes"] = slots * tile * dim * 4
        scratch = (
            "extern __shared__ __align__(16) char tiles[]; auto* sm=reinterpret_cast<A::Storage*>(tiles);"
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

    init = (
        ""
        if local
        else f"""__shared__ wf_tile::Channel<slots,{width},{len(copies)}> ch;
    if(!warp && !lane) ch.init();
    __syncthreads();"""
    )
    lines = [
        f"""
    using A=Attention<32,8,{dim},{capacity},{x},4,{strips},{depth},{splits}>;
    constexpr int slots={slots}, step={splits * tile};
    int pos=*p9, part={part}, kv={kv}, warp={warp};
    int lane=({y})*{x}+threadIdx.x, z={z};
    int begin=part*{tile};
    if(begin>pos) {{ {wait} return; }}
    A a(kv,part,0,pos+1,{logical_y},z);
    {scratch}
    {init}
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
        (q + 1, "k", f"rotate<{dim}>(p0+(32+kv)*{dim},p1,p2,d)", 5),
        (q + 2, "v", f"p0[(40+kv)*{dim}+d]", 6),
    ):
        append.append(f"""
            if(warp=={owner[i]}) {{
                #pragma unroll
                for(int d=lane;d<{dim};d+=32) {{
                    BF val={expr};
                    sm[slot].kv.{field}[(pos-first)*{dim}+d]=val;
                    p{dest}[a.base+pos*{dim}+d]=val;
                }}
            }}""")
    if joined:
        # Once a slot is acquired, its issuer may fill the locally owned
        # bytes before arriving at the same transaction completion barrier.
        lines.append(f"if(start+{tile}>pos) {{ int first=start;")
        lines.extend(append)
        lines.append("__syncwarp(); }")
    if local:
        # No other warp touches this slice, except for the reserved
        # append. Keep one group per generation, including empty tails.
        lines.append(f"""
        int first=start+z*{depth};
        if(first<=pos) {{
            int n=min({depth},pos-first)*{dim * 2};
            int idx=z*{depth * dim};
            wf_tile::copy<{depth * dim * 2},32,true>(sm[slot].kv.k+idx,p3+a.base+size_t(first)*{dim},lane,n,{dim * 2});
            wf_tile::copy<{depth * dim * 2},32,true>(sm[slot].kv.v+idx,p4+a.base+size_t(first)*{dim},lane,n,{dim * 2});
        }}
        flashinfer::cp_async::commit_group();
        """)
    for port, w, offset, length in [] if local else copies:
        name = "k" if port == 3 else "v"
        if length == tile:
            lines.append(f"""if(warp=={w}) {{
                ch.bulk<{tile * dim * 2}>(it,lane,sm[slot].kv.{name},p{port}+a.base+size_t(start)*{dim},
                              min({tile},pos-start)*{dim * 2},{dim * 2});
            }}""")
            continue
        lines.append(f"""
        if(warp=={w}) {{
            int n=max(0,min({length},pos-(start+{offset})));
            ch.bulk<{length * dim * 2}>(it,lane,sm[slot].kv.{name}+{offset * dim},
                p{port}+a.base+(n?(start+{offset})*{dim}:0),n*{dim * 2},
                (pos>=start+{offset} && pos<start+{offset + length})?{dim * 2}:0);
        }}""")
    independent = (
        joined or all(w >= width for _, w, _, _ in copies) and max(owner[q + 1], owner[q + 2]) < width
    )
    lines.append("};")
    if local:
        lines.append("""#pragma unroll
        for(int j=0;j<slots-1;++j) issue(j);""")
    elif independent:
        early = f"begin+{tile}>pos"
        wait_after = f"!it && !({early})" if joined else "!it"
        if joined and wait:
            lines.append(f"if(warp>={width} && {early}) {{ {wait} }}")
        lines.append(f"""if(warp>={width}) {{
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
        f"""
        if(warp<{width}) a.rope_q(p0,p1,p2);
        for(int it=0,first=begin; first<=pos; ++it,first+=step) {{
            int slot=it%slots;
        """,
    ]
    if local:
        lines.append(timed(0, "flashinfer::cp_async::wait_group<slots-2>(); __syncwarp();"))
        lines.append("issue(it+slots-1);")
    elif choice.get("late"):
        lines.append(f"if(warp<{width}) " + timed(0, "ch.consume(it);"))
    if not joined:
        lines.append(f"if(first+{tile}>pos) {{")
    barrier = (
        f'asm volatile("barrier.sync 1,{width * 32};":::"memory");' if independent else "__syncthreads();"
    )
    if (local or (not joined and independent and not choice.get("late"))) and slots < program.steps:
        # The reservation excludes the append from the DMA, but does not
        # retire the previous readers. Join them before any local overwrite.
        lines.append("if(it>=slots) " + barrier)
    if not joined:
        lines.extend(append)
        lines.extend([barrier, "}"])
    lines.append(f"if(warp<{width}) {{")
    if not local and not choice.get("late"):
        lines.append(timed(0, "ch.consume(it);"))
    if choice.get("short"):
        lines.append(f"if(first+{depth}*z<=pos) {{")
    lines.extend(
        [
            timed(1, "a.qk(sm[slot]);", f'asm volatile(""::"f"(a.scores[{depth - 1}]):"memory");'),
            timed(2, "a.online(first);", 'asm volatile(""::"f"(a.st.d):"memory");'),
            timed(3, "a.pv(sm[slot]);", f'asm volatile(""::"f"(a.st.o[{vector - 1}]):"memory");'),
        ]
    )
    if choice.get("short"):
        lines.append("}")
    lines.append("}")
    if independent:
        guard = "if(first+slots*step<=pos) " if choice.get("last_use") else ""
        lines.append(guard + "ch.release(it,lane); }")
    elif not local and slots < program.steps:
        lines.append("""if(first+slots*step<=pos) {
            __syncthreads();
            issue(it+slots);
        }""")
    if choice.get("collective") and planes == 1:
        lines.append(f"""
        }}
        __syncthreads();
        if(warp>={width}) return;
        a.merge_z(sm[0]);
        if(warp=={owner[reduce]}) a.publish(p7,p8);
        """)
    else:
        # Reuse requires all readers to retire. A distinct allocation
        # removes that dependency at the cost of additional shared memory.
        retire = "__syncthreads();"
        state = "sm[0].states"
        if private:
            retire = f"__shared__ struct __align__(16) {{ float o[{strips * 4 * dim}], md[{strips * 8}]; }} result;"
            state = "result"
        writers = f"warp=={owner[reduce]}"
        loop = f"#pragma unroll\n            for(int h=0;h<4;h+={heads}) {{"
        if peer is not None:
            writers += f" || warp=={peer}"
            loop = f"{{ int h=warp=={peer}?{heads}:0;"
            plan["plane_owners"] = [owner[reduce], peer]
        lines.append(f"""
        }}
        {retire}
        if(warp<{width}) {{
            int row=z*4+a.y;
            a.st.o.store({state}.o+row*{dim}+a.x*{vector});
            if(!a.x) {{{state}.md[row*2]=a.st.m;{state}.md[row*2+1]=a.st.d;}}
        }}
        __syncthreads();
        if({writers}) {{
            {loop}
                A writer(kv,part,0,pos+1,({y})+h,0);
                #pragma unroll
                for(int j=0;j<{strips};++j) {{
                    int row=j*4+writer.y;
                    A::Vector o; o.load({state}.o+row*{dim}+a.x*{vector});
                    writer.st.merge(o,{state}.md[row*2],{state}.md[row*2+1]);
                }}
                writer.publish(p7,p8);
            }}
        }}
    """)
    if profile:
        lines.append(f"""if(warp<{width} && !lane) {{
            auto dst=p11+((part*8+kv)*{width}+warp)*8;
            #pragma unroll
            for(int j=0;j<4;j++) {{dst[j]=cycles[j];dst[j+4]=observations[j];}}
        }}""")
    plan.update(
        shared_bytes=shared, transactions=(2 * strips if local else len(copies)), rematerialize={q: members}
    )
    if choice.get("flat"):
        return launch(program, plan, f"8,{splits}", f"{x},{warps * heads}", lines)
    return launch(program, plan, 8 * splits, f"{x},{heads},{warps}", lines)


def fold_state(width, dst, count, stride, index, outputs, moments, dim):
    """Two passes over FP32 state. All weights use the same maximum.

    The state has an unnormalized numerator, max in base two, and mass.
    Clamp the difference when a whole stripe is empty, as in state.cuh.
    """
    return f"""
        {dst}.d=0.f;
        #pragma unroll
        for(int u=0;u<{count};++u) {{
            int i={index}+u*{stride};
            {dst}.m=max({dst}.m,{moments}[2*i]);
        }}
        #pragma unroll
        for(int u=0;u<{count};++u) {{
            int i={index}+u*{stride};
            float scale=flashinfer::math::ptx_exp2(max({moments}[2*i]-{dst}.m,-flashinfer::math::inf));
            flashinfer::vec_t<float,{width}> x;
            x.load({outputs}+i*{dim}+lane*{width});
            {dst}.d+={moments}[2*i+1]*scale;
            #pragma unroll
            for(int k=0;k<{width};++k) {dst}.o[k]+=x[k]*scale;
        }}
    """


def gather(program, plan, splits, stripes):
    owner = dict(plan["ops"])
    dim, _, z, depth = program.geometry
    levels = program.frontiers or (stripes,)
    rows = sum(levels)
    start = len(program.graph) - rows - 3
    width = dim // 32
    root = start + rows
    final = owner[root]
    if any(owner[i] != final for i in (root + 1, root + 2)):
        raise ValueError("Final output needs a contiguous register chain")
    warps = plan["threads"] // 32
    lines = [
        "cudaGridDependencySynchronize();" if plan["acquire"] else "",
        f"""
        [[maybe_unused]] int pos=*p9, lane=threadIdx.x, warp=threadIdx.y, head=blockIdx.x;
        flashinfer::state_t<{width}> st;
        __shared__ float o[{rows}][{dim}], md[{rows}][2];
    """,
    ]
    for n in (4, 8):
        if n < splits:
            lines.append(f"""if(pos<{z * depth * n}) {{
                if(warp=={final}) {{
                    merge_global<{splits},{dim},32,{n}>(st,p7,p8,head);
                    normalize<1,32,{dim},32,false>(st,p10,head);
                }}
                return;
            }}""")
    if (
        not program.rescale
        and len(levels) == 1
        and all(owner[start + j] == j for j in range(stripes))
        and final == 0
        and warps == stripes
    ):
        lines[1] = lines[1].split("__shared__")[0]
        lines.append(f"""merge_stripes<{splits},{dim},{splits},{stripes}>(st,p7,p8,head);
            if(!warp) normalize<1,32,{dim},32,false>(st,p10,head);""")
        plan.update(shared_bytes=stripes * (dim + 2) * 4)
        return launch(program, plan, 32, f"32,{warps}", lines)
    tasks = [[j for j in range(stripes) if owner[start + j] == w] for w in range(warps)]
    for k in range(max(map(len, tasks))):
        batch = [(w, js[k]) for w, js in enumerate(tasks) if k < len(js)]
        idx = (
            "warp"
            if len(batch) == warps and all(w == j for w, j in batch)
            else ":".join([f"warp=={w}?{j}" for w, j in batch] + ["-1"])
        )
        if program.rescale:
            gather_code = fold_state(
                width, "v", splits // stripes, stripes, f"head*{splits}+j", "p7", "p8", dim
            )
        else:
            gather_code = f"""
                #pragma unroll
                for(int r=0;r<{splits};r+={stripes}) {{
                    int i=head*{splits}+r+j;
                    flashinfer::vec_t<float,{width}> x;
                    x.load(p7+i*{dim}+lane*{width});
                    v.merge(x,p8[2*i],p8[2*i+1]);
                }}
            """
        lines.append(f"""{{
            int j={idx};
            if(j>=0) {{
                flashinfer::state_t<{width}> v;
                {gather_code}
                v.o.store(o[j]+lane*{width});
                if(!lane) {{md[j][0]=v.m;md[j][1]=v.d;}}
            }}
        }}""")
    # Each level owns distinct scratch so early writes cannot clobber
    # another warp's inputs. Owners may run several independent folds.
    offset = 0
    for n, next_n in zip(levels[:-1], levels[1:], strict=True):
        lines.append("__syncthreads();")
        fan = n // next_n
        for j in range(next_n):
            dst = offset + n + j
            op = start + dst
            src = offset + j * fan
            if program.graph[op].inputs != tuple(range(start + src, start + src + fan)):
                raise ValueError("Reduction operands differ from their bound frontier")
            lines.append(f"""if(warp=={owner[op]}) {{
                flashinfer::state_t<{width}> u;
                u.o.load(o[{src}]+lane*{width}); u.m=md[{src}][0]; u.d=md[{src}][1];
                #pragma unroll
                for(int j={src + 1};j<{src + fan};++j) {{
                    flashinfer::vec_t<float,{width}> v; v.load(o[j]+lane*{width});
                    u.merge(v,md[j][0],md[j][1]);
                }}
                u.o.store(o[{dst}]+lane*{width});
                if(!lane) {{md[{dst}][0]=u.m;md[{dst}][1]=u.d;}}
            }}""")
        offset += n
    if program.rescale:
        root_code = fold_state(width, "st", levels[-1], 1, offset, "(&o[0][0])", "(&md[0][0])", dim)
    else:
        root_code = f"""
            st.o.load(o[{offset}]+lane*{width}); st.m=md[{offset}][0]; st.d=md[{offset}][1];
            #pragma unroll
            for(int j={offset + 1};j<{rows};++j) {{
                flashinfer::vec_t<float,{width}> v; v.load(o[j]+lane*{width});
                st.merge(v,md[j][0],md[j][1]);
            }}
        """
    lines.append(f"""__syncthreads();
        if(warp=={final}) {{
            {root_code}
            normalize<1,32,{dim},32,false>(st,p10,head);
        }}""")
    plan.update(shared_bytes=rows * (dim + 2) * 4)
    return launch(program, plan, 32, f"32,{warps}", lines)


def lower(program, layout, choice):
    flags = {"short", "late", "collective", "flat", "bounded", "last_use", "local_async"}
    if (
        not isinstance(choice, dict)
        or "slots" not in choice
        or set(choice) - flags - {"slots"}
        or any(type(choice[k]) is not bool for k in flags.intersection(choice))
    ):
        raise ValueError("Unknown or invalid stream implementation")
    a, *rest = layout["macros"]
    cut = len(program.graph) - sum(program.frontiers or (program.extent[2],)) - 3
    if not rest or "ctas" in a or [i for i, _ in a["ops"]] != list(range(cut)):
        raise ValueError("Expected a vectorized scan or a lane implementation")
    b = rest[0]
    capacity, splits, stripes = program.extent
    code = scan(program, a, capacity, splits, choice)
    if not choice.get("bounded"):
        code = code.replace(f"__launch_bounds__({a['threads']}) ", "")
    if program.tiles:
        from inst_donors.shards import compact, regular
        from inst_fragments import emit

        if len(rest) == 1 and regular(program, b):
            if program.tiles.get("native"):
                if program.tiles["parts"] != 1 or program.tiles.get("trim"):
                    raise ValueError("Original vector layout requires one tile per row")
                outputs = [gather(program, b, splits, stripes)]
            else:
                outputs = [compact(program, b)]
        else:
            outputs = [emit(program, layout, j + 1) for j in range(len(rest))]
    else:
        if len(rest) != 1 or [i for i, _ in b["ops"]] != list(range(cut, len(program.graph))):
            raise ValueError("Unexpected tile domains")
        outputs = [gather(program, b, splits, stripes)]
    # The array lowering changes local operand formats. Replace the scalar
    # lane-buffer plan rather than reporting barriers that no longer exist.
    for group in (a,) if program.tiles else (a, b):
        for field in ("sync", "sync_when", "reuse", "shared"):
            group.pop(field, None)
    a["execution"] = dict(choice)
    a["sync"] = (
        ["warp wait_group", "append rendezvous", "CTA reduction"]
        if choice.get("local_async")
        else ["transaction completion", "slot retirement", "CTA reduction"]
    )
    if not program.tiles:
        b["sync"] = ["CTA reduction"] * (len(program.frontiers) or 1)
    resources = contracts(program)
    for edge in layout["edges"]:
        src = edge["src"]
        if edge["data"] and (not program.tiles or src < cut) and resources[src].space != "register":
            edge["transport"] = resources[src].space
    return code, *outputs


def contracts(program, bulk=True):
    """SM90 cost priors. Cycles are estimates, not hardware counters.

    ISA-level service counts use the independent instructions in a lane
    slice. Distinguish a replicated BF16 vector from a shared tensor view.
    """
    from inst_resources import Variant as V

    _, splits, stripes = program.extent
    dim, x, z, t = program.geometry
    if x == 16 and not bulk and not program.tiles.get("lanes"):
        raise ValueError("Scalar lane lowering is not available for this geometry")
    vector = dim // x
    width = x * z * 4 // 32
    size = t * dim * 2
    partial_bytes = 4 * (dim + 2)
    result = f"f32[{(vector + 2) * x // 8}]"
    prob = f"f32[{t + 3}]"
    scores = f"f32[{t}]"
    data = f"bf16[{t},{vector}]"
    query = f"f32[{vector * (1 if bulk else x // 8)}]"
    tail = f"bf16[{vector}]"
    moments = f"f32[{vector + 2}]"
    cols = dim // program.tiles.get("parts", 1)
    partial = f"f32[{cols // 32 + 2}]"
    stored = f"f32[{cols // 32}]" if program.tiles else f"bf16[{cols // 32}]"
    v = []
    for i in range(2 * z):
        if bulk:
            v.append(
                V(
                    (),
                    data,
                    (("tma", 4), ("issue", 2)),
                    350,
                    9,
                    shared=size,
                    traffic=size,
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
            persist=vector,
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
                traffic=dim * 4,
            )
        )
    for _ in range(width):
        v += [
            V(
                (data, query, tail),
                scores,
                (
                    ("fp32", t * vector),
                    ("shuffle", t * (x.bit_length() - 1)),
                    ("ldst", t),
                    ("issue", t * (vector + 2)),
                ),
                82 + t * vector,
                42,
            ),
            V(
                (scores,),
                prob,
                (("sfu", 2 * t + 2), ("fp32", 4 * t + 2), ("issue", 5 * t)),
                46 + 6 * t,
                6 + t,
                persist=2,
            ),
            V(
                (data, prob, tail),
                moments,
                (("ldst", t), ("fp32", (t + 1) * vector), ("issue", t * (vector + 2))),
                42 + t * vector,
                40,
                space="shared" if bulk else "register",
                persist=vector,
                shared=partial_bytes * 32 // x if bulk else 0,
            ),
        ]
    v += [
        V(
            (moments,) * width,
            result,
            (("fp32", 19 * width), ("sfu", 4 * width), ("ldst", width * 2 + 2)),
            40 * width,
            32,
        ),
        V((result,), "", (("ldst", 4),), 22, 5, traffic=4 * partial_bytes, space="global"),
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
                shared=partial_bytes if bulk else 0,
                traffic=partial_bytes * n,
                space="shared" if bulk else "register",
            )
        )
    for index in range(len(v), len(program.graph) - 2):
        n = len(program.graph[index].inputs)
        shared = bulk and index < len(program.graph) - 3
        v.append(
            V(
                (partial,) * n,
                partial,
                (("fp32", 7 * n), ("sfu", 4 * n)),
                24 * n,
                24,
                shared=partial_bytes if shared else 0,
                space="shared" if shared else "register",
            )
        )
    v += [
        V((partial,), stored, (("sfu", 4), ("fp32", 3)), 19, 6),
        V((stored,), "", (("ldst", 1),), 8, 2, space="global", traffic=2 * dim),
    ]
    if program.rescale:
        # Intermediate levels keep the paired FlashInfer fold. Only the
        # leaves and final combine use independent rescaling.
        first = len(v) - 3 - sum(program.frontiers)
        for i in [*range(first, first + stripes), len(v) - 3]:
            n = splits // stripes if i < first + stripes else program.frontiers[-1]
            v[i] = replace(
                v[i],
                service=(("fp32", (dim // 32 + 2) * n), ("sfu", n), ("ldst", 3 * n)),
                registers=24 + 2 * n,
                latency=(340 if i < first + stripes else 32) + 8 * n,
            )
    return v
