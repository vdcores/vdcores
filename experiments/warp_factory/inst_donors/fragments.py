"""Instruction bindings for a four-query-head GQA split.

This module supplies lane arithmetic and array addressing only. In particular,
there are no templates for which actions share a warp or cross a grid.
"""

from inst_donors.shards import bind as retile
from inst_fragments import Program, stages
from inst_ir import value


def lane_scan(capacity, splits, geometry):
    """Lower each lane fragment independently, including replicated head planes."""
    dim, x, z, t = geometry
    vec = dim // x
    heads = 32 // x
    planes = 4 // heads
    tile = z * t
    stride = tile * splits
    p = Program(
        ["BF*"] * 7 + ["float*", "float*", "const int*", "BF*"],
        splits * 8,
        f"""[[maybe_unused]] int pos=*p9, part=blockIdx.x/8, kv=blockIdx.x%8;
                [[maybe_unused]] int x=lane%{x}, y=lane/{x}, head=kv*4+y, d=x*{vec};
                [[maybe_unused]] size_t offset=size_t(kv)*{capacity}*{dim};
                [[maybe_unused]] constexpr int stride={stride};""",
        f"part*{tile}+it*stride<=pos",
        (capacity + stride - 1) // stride,
        last=f"part*{tile}+(it+1)*stride>pos",
    )
    rows = []
    for strip in range(z):
        pair = []
        for port in (3, 4):
            pair.append(
                p.add(
                    "read.prefix",
                    [],
                    "BF",
                    vec * t,
                    f"""
                #pragma unroll
                for(int j=0;j<{t};++j) {{
                    int token=part*{tile}+it*stride+{t * strip}+j;
                    flashinfer::vec_t<BF,{vec}> row;
                    if(token<pos) row.load(p{port}+offset+token*{dim}+d);
                    else row.fill(BF(0.f));
                    #pragma unroll
                    for(int k=0;k<{vec};++k) RESULT.v[j*{vec}+k]=row[k];
                }}""",
                )
            )
        rows.append(pair)
    q = p.add(
        "rope_q",
        [],
        "float",
        vec * planes,
        f"""
        #pragma unroll
        for(int h=0;h<{planes};++h) {{
            #pragma unroll
            for(int k=0;k<{vec};++k)
                RESULT.v[h*{vec}+k]=float(rotate<{dim}>(p0+(head+h*{heads})*{dim},p1,p2,d+k));
        }}""",
        acquire=True,
        cadence="first",
    )
    tail = []
    for port, expr in ((5, f"rotate<{dim}>(p0+(32+kv)*{dim},p1,p2,d+k)"), (6, f"p0[(40+kv)*{dim}+d+k]")):
        # Only one head group writes. Other lanes supply the unpublished row directly.
        tail.append(
            p.add(
                "write.append",
                [],
                "BF",
                vec,
                f"""
            bool last=part==(pos%stride)/{tile};
            #pragma unroll
            for(int k=0;k<{vec};++k) {{
                BF v=last?{expr}:BF(0.f);
                RESULT.v[k]=v;
                if(last && !y) p{port}[offset+pos*{dim}+d+k]=v;
            }}""",
                acquire=True,
                cadence="first",
            )
        )
    parts = []
    for strip, (keys, vals) in enumerate(rows):
        first = f"part*{tile}+it*stride+{strip * t}"
        for h in range(planes):
            score = p.add(
                "attn_qk",
                [keys, q, tail[0]],
                "float",
                t,
                f"""
            #pragma unroll
            for(int j=0;j<{t};++j) {{
                float sum=0.f;
                #pragma unroll
                for(int k=0;k<{vec};++k) {{
                    BF b=({first}+j==pos)?ARG2_.v[k]:ARG0_.v[{vec}*j+k];
                    sum+=ARG1_.v[{h * vec}+k]*float(b);
                }}
                #pragma unroll
                for(int s={x // 2};s;s/=2) sum+=flashinfer::math::shfl_xor_sync(sum,s);
                RESULT.v[j]=sum;
            }}""",
            )
            # Two separate recurrence states allow the online and PV instructions
            # to occupy different warps, CTAs or launches.
            prob = p.add(
                "attn_online",
                [score],
                "float",
                t + 3,
                f"""
            float prev=STATE.st.m;
            #pragma unroll
            for(int j=0;j<{t};++j) STATE.scores[j]=ARG0_.v[j];
            STATE.online({first});
            #pragma unroll
            for(int j=0;j<{t};++j) RESULT.v[j]=STATE.scores[j];
            RESULT.v[{t}]=STATE.st.m; RESULT.v[{t + 1}]=STATE.st.d;
            RESULT.v[{t + 2}]=flashinfer::math::ptx_exp2(prev-max(STATE.st.m,-cuda::std::numeric_limits<float>::max()));
            """,
                init=f"Attention<32,8,{dim},{capacity},{x},4,1,{t},{splits}> STATE(kv,part,0,pos+1,y+{heads * h},0);",
            )
            parts.append(
                p.add(
                    "attn_pv",
                    [vals, prob, tail[1]],
                    "float",
                    vec + 2,
                    f"""
            #pragma unroll
            for(int k=0;k<{vec};++k) STATE[k]*=ARG1_.v[{t + 2}];
            #pragma unroll
            for(int j=0;j<{t};++j) {{
                #pragma unroll
                for(int k=0;k<{vec};++k) {{
                    BF v=({first}+j==pos)?ARG2_.v[k]:ARG0_.v[{vec}*j+k];
                    STATE[k]+=ARG1_.v[j]*float(v);
                }}
            }}
            #pragma unroll
            for(int k=0;k<{vec};++k) RESULT.v[k]=STATE[k];
            RESULT.v[{vec}]=ARG1_.v[{t}]; RESULT.v[{vec + 1}]=ARG1_.v[{t + 1}];
            """,
                    init=f"float STATE[{vec}]={{}};",
                )
            )
    merge = []
    publish = []
    for h in range(planes):
        base = h * (vec + 2)
        merge.append(f"{{ flashinfer::state_t<{vec}> st; flashinfer::vec_t<float,{vec}> o;")
        for j in range(h, len(parts), planes):
            merge.append(f"""
                #pragma unroll
                for(int k=0;k<{vec};++k) o[k]=ARG{j}_.v[k];
                st.merge(o,ARG{j}_.v[{vec}],ARG{j}_.v[{vec + 1}]);""")
        merge.append(f"""
            #pragma unroll
            for(int k=0;k<{vec};++k) RESULT.v[{base}+k]=st.o[k];
            RESULT.v[{base + vec}]=st.m; RESULT.v[{base + vec + 1}]=st.d; }}""")
        publish.append(f"""
            {{ int row=(head+{heads * h})*{splits}+part;
            #pragma unroll
            for(int k=0;k<{vec};++k) p7[row*{dim}+d+k]=ARG0_.v[{base}+k];
            if(!x) {{p8[row*2]=ARG0_.v[{base + vec}];p8[row*2+1]=ARG0_.v[{base + vec + 1}];}} }}""")
    combined = p.add("state.reduce", parts, "float", (vec + 2) * planes, "\n".join(merge), cadence="last")
    p.add("state.write", [combined], "float", 0, "\n".join(publish), cadence="last")
    return p


def gqa(capacity, splits, stripes=8):
    # Each logical iteration visits 32 positions. The four 8-position rows
    # have distinct running state. A lane covers eight BF16 head dimensions.
    if type(capacity) is not int or type(splits) is not int or min(capacity, splits) < 1:
        raise ValueError("Invalid split extent")
    if type(stripes) is not int or stripes <= 0 or splits % stripes:
        raise ValueError("Invalid split reduction order")
    p = lane_scan(capacity, splits, (64, 8, 4, 8))
    published = len(p.graph) - 1
    # The final gather changes the grid from (split, KV head) to query
    # head. Stripes specify the FP32 association, never a physical warp ID.
    # For short prefixes preserve the donor's sequential 4/8-part order.
    short = " : ".join(f"pos<{32 * j} ? {j}" for j in (4, 8) if j < splits)
    parts = f"{short} : 0" if short else "0"
    pieces = []
    for stripe in range(stripes):
        pieces.append(
            p.add(
                "state.gather",
                [],
                "float",
                4,
                f"""
            flashinfer::state_t<2> st;
            const int direct = {parts};
            #pragma unroll
            for(int j=0;j<{max(8, splits // stripes)};++j) {{
                if(direct ? ({stripe}==0 && j<direct) : j<{splits // stripes}) {{
                    int row=blockIdx.x*{splits}+(direct ? j : j*{stripes}+{stripe});
                    flashinfer::vec_t<float,2> o;
                    o.load(p7+row*64+lane*2);
                    st.merge(o,p8[2*row],p8[2*row+1]);
                }}
            }}
            RESULT.v[0]=st.o[0]; RESULT.v[1]=st.o[1];
            RESULT.v[2]=st.m; RESULT.v[3]=st.d;
            """,
                grid_after=(published,),
                blocks=32,
            )
        )
    combine = [
        f"const int direct={parts};",
        "flashinfer::state_t<2> st; flashinfer::vec_t<float,2> o;",
        "st.o[0]=ARG0_.v[0]; st.o[1]=ARG0_.v[1]; st.m=ARG0_.v[2]; st.d=ARG0_.v[3];",
        "if(!direct) {",
    ]
    for i in range(1, stripes):
        combine += [f"o[0]=ARG{i}_.v[0]; o[1]=ARG{i}_.v[1];", f"st.merge(o,ARG{i}_.v[2],ARG{i}_.v[3]);"]
    combine += ["}", "RESULT.v[0]=st.o[0]; RESULT.v[1]=st.o[1];", "RESULT.v[2]=st.m; RESULT.v[3]=st.d;"]
    total = p.add("state.merge", pieces, "float", 4, "\n".join(combine), blocks=32)
    normal = p.add(
        "state.normalize",
        [total],
        "BF",
        2,
        """
        flashinfer::state_t<2> st;
        st.o[0]=ARG0_.v[0]; st.o[1]=ARG0_.v[1]; st.m=ARG0_.v[2]; st.d=ARG0_.v[3];
        st.normalize();
        RESULT.v[0]=BF(st.o[0]); RESULT.v[1]=BF(st.o[1]);
        """,
        blocks=32,
    )
    p.add(
        "write",
        [normal],
        "BF",
        0,
        """
        p10[blockIdx.x*64+lane*2]=ARG0_.v[0];
        p10[blockIdx.x*64+lane*2+1]=ARG0_.v[1];""",
        blocks=32,
    )
    from inst_donors.streams import lower

    p.extent = (capacity, splits, stripes)
    p.geometry = (64, 8, 4, 8)
    p.specialize = lower
    p.retile = retile
    return p


def vector_program(capacity, region, dim):
    """Separate the Z strips from the independent head groups in each strip.

    Coefficient order is fixed by the input layout. A strip supplies one or
    more warps, each processing 32/X heads. The integer operands define the
    reuse of a shared strip without assigning any physical owners.
    """
    from inst_donors.streams import lower

    x, y, z, t, splits, stripes = (region[k] for k in ("x", "y", "z", "t", "splits", "merge_warps"))
    if (dim, x, y, z, t) == (64, 8, 4, 4, 8) and not region.get("radix") and not region.get("rescale"):
        return gqa(capacity, splits, stripes)
    from inst_reduction import Reduction

    reduction = Reduction(z, t, splits, stripes, region.get("radix", 0), region.get("rescale", False))
    reduction.bind(region, dim, capacity)
    span = z * t * splits
    p = Program(
        ["BF*"] * 7 + ["float*", "float*", "const int*", "BF*"],
        8 * splits,
        steps=(capacity + span - 1) // span,
        extent=(capacity, splits, stripes),
        geometry=(dim, x, z, t),
        frontiers=reduction.levels(),
        rescale=reduction.rescale,
        specialize=lower,
        retile=retile,
    )
    width = dim // x
    prefix = [[p.add("read.prefix", [], "BF", t * width, None) for _ in range(2)] for _ in range(z)]
    q = p.add("rope_q", [], "float", width, None, acquire=True, cadence="first")
    tails = [p.add("write.append", [], "BF", width, None, acquire=True, cadence="first") for _ in range(2)]
    parts = []
    for k, v in prefix:
        for _ in range(x * y // 32):
            score = p.add("attn_qk", [k, q, tails[0]], "float", t, None)
            prob = p.add("attn_online", [score], "float", t + 3, None)
            parts.append(p.add("attn_pv", [v, prob, tails[1]], "float", width + 2, None))
    total = p.add("state.reduce", parts, "float", (width + 2) * (x * y // 32), None, cadence="last")
    done = p.add("state.write", [total], "float", 0, None, cadence="last")
    pieces = [
        p.add(
            "state.gather.rescale" if p.rescale else "state.gather",
            [],
            "float",
            dim // 32 + 2,
            None,
            grid_after=(done,),
            blocks=32,
        )
        for _ in range(stripes)
    ]
    root = len(p.graph) + sum(p.frontiers[1:])

    def merge(operands):
        name = "state.merge.rescale" if p.rescale and len(p.graph) == root else "state.merge"
        return p.add(name, operands, "float", dim // 32 + 2, None, blocks=32)

    agg = reduction.fold(pieces, merge)
    norm = p.add("state.normalize", [agg], "BF", dim // 32, None, blocks=32)
    p.add("write", [norm], "BF", 0, None, blocks=32)
    return p


def bind(ir, capacity, region):
    """Extract live ports from unpartitioned SSA. Follow operands, ignoring order."""
    shape = ir["model"]
    if (shape["heads"], shape["kv_heads"]) != (32, 8):
        raise ValueError("The GQA binding needs 32 query heads and eight KV heads")
    ops = ir["instructions"]
    definitions = {v: op for op in ops for v in op["outputs"]}
    users = {v: op for op in ops for v in op["inputs"]}
    sites = {}
    for pv in ops:
        if pv["op"] != "attn_pv":
            continue
        online, append = (definitions[v] for v in pv["inputs"])
        qk = definitions[online["inputs"][0]]
        query, key = (definitions[v] for v in qk["inputs"])
        if (
            key is not append
            or query["inputs"] != append["inputs"][:3]
            or (online["op"], append["op"], qk["op"], query["op"])
            != ("attn_online", "rope_kv", "attn_qk", "rope_q")
        ):
            raise ValueError("Unsupported attention operands")
        inputs = append["inputs"]
        merge = users[pv["outputs"][0]]
        final = users[merge["outputs"][0]]
        if (merge["op"], final["op"]) != ("attn_merge", "attn_normalize"):
            raise ValueError("Unsupported state reduction")
        outputs = [*append["outputs"], *final["outputs"]]
        partials = [pv["outputs"][0], online["outputs"][1]]
        names = {v for item in (query, append, qk, online, pv, merge, final) for v in item["outputs"]}
        sites[pv["outputs"][0]] = (inputs, outputs, partials, names)
    if len(sites) != shape["layers"]:
        raise ValueError("Missing layer bindings")
    return vector_program(capacity, region, shape["head_dim"]), sites


def install(plan, binding, region):
    """Splice by SSA outputs. Only the two external handoffs survive the splice."""
    program, sites = binding
    prefix = region["mapping"].get("prefix")
    original = {}
    count = 0
    if prefix:
        count = prefix["layers"]
        if type(count) is not int or not 0 < count < len(sites):
            raise ValueError("Layer cut must be inside the decoder")
        original = prefix["region"]
        if "mapping" in original:
            reference = vector_program(plan["context"], original, plan["model"]["head_dim"])
    old = plan["macros"]
    owner = {v: i for i, m in enumerate(old) for op in m["insts"] for v in op["outputs"]}
    spans = {}
    for inputs, outputs, partials, names in sites.values():
        indices = {owner[v] for v in names}
        a, b = min(indices), max(indices)
        provided = {v for m in old[a : b + 1] for op in m["insts"] for v in op["outputs"]}
        if provided != names or any(
            v in names and v not in outputs for m in old[b + 1 :] for v in m["inputs"]
        ):
            raise ValueError("The surrounding decoder needs a different external fragment ABI")
        spans[a] = b, inputs, outputs, partials
    expanded, translated, replaced = [], {}, set()
    protected = set(sorted(spans)[:count])
    i = 0
    while i < len(old):
        m = old[i]
        start = len(expanded)
        if i in spans and (i not in protected or "mapping" in original):
            selected, body = (original, reference) if i in protected else (region, program)
            mapping = selected["mapping"]
            end, inputs, outputs, partials = spans[i]
            if old[end]["attrs"].get("out_layout", "row") != "row":
                raise ValueError("Expected a row-major interface to the following consumer")
            scratch = f"$fragments.{start}"
            ports = [*inputs, *outputs[:2], *partials, "decode.position", outputs[-1]]
            groups, size, layout = stages(
                body,
                mapping,
                ports,
                scratch,
                acquire=m["attrs"].get("acquire", False),
                trigger=old[end]["attrs"].get("trigger", False),
            )
            for name in partials:
                plan["values"][name]["shape"][2] = selected["splits"]
            if size:
                plan["values"][scratch] = value([size // 4], "i32")
            for j, group in enumerate(groups):
                group["state_inputs"] = group["ports"]
                if j:
                    group["incoming"] = [{"source": start + j - 1, "transport": mapping["links"][j - 1]}]
            groups[0]["inputs"] = inputs
            groups[-1]["outputs"] = outputs
            groups[-1]["partials"] = partials
            groups[-1]["attrs"]["neutral_partials"] = True
            plan["prefix_layout" if i in protected else "fragment_layout"] = layout
            replaced.update(range(i, end + 1))
        else:
            end, groups = i, [m]
        groups[0]["incoming"] = [dict(e, source=translated[e["source"]][1]) for e in m["incoming"]]
        for k in range(i, end + 1):
            translated[k] = start, start + len(groups) - 1
        for group in groups:
            group["id"] = len(expanded)
            expanded.append(group)
        i = end + 1

    # Internal transfers are fully described by fragment_layout.edges. An
    # old in-register edge may now cross an arbitrary number of launches.
    transfers = []
    for edge in plan["transfers"]:
        a, b = edge.get("from_macro"), edge.get("to_macro")
        if a in replaced and b in replaced and translated[a] == translated[b]:
            continue
        if a is not None:
            edge["from_macro"] = translated[a][1]
        if b is not None:
            edge["to_macro"] = translated[b][0]
        transfers.append(edge)
    plan.update(macros=expanded, transfers=transfers)
