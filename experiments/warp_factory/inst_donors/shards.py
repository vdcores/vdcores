"""Repartition a state vector along its independent output coordinates.

A state slice carries its own two scalar moments. The order of every
FP32 fold is unchanged. The per-lane bodies also work when the scheduler
separates stripe, combine, normalize and store across CTA or launch cuts.
"""

from dataclasses import replace


def bind(p, tiles):
    dim, _, z, t = p.geometry
    _, splits, stripes = p.extent
    flags = {"trim", "native", "private", "lanes"}
    if (
        not isinstance(tiles, dict)
        or set(tiles) - flags - {"span", "parts", "peer"}
        or any(type(tiles[k]) is not bool for k in flags.intersection(tiles))
        or (tiles.get("lanes") and set(tiles) - {"parts", "lanes"})
    ):
        raise ValueError("Invalid tile options")
    parts = tiles.get("parts")
    if type(parts) is not int or parts <= 0 or dim % (32 * parts):
        raise ValueError("Every CTA must own complete lane vectors")
    if p.rescale or len(p.frontiers) > 1:
        raise ValueError("This binding preserves a flat ordered reduction")
    width = dim // (32 * parts)
    start = len(p.graph) - stripes - 3
    p = replace(p, graph=p.graph.copy(), actions=p.actions.copy(), tiles=tiles)
    if tiles.get("lanes"):
        from inst_donors.fragments import lane_scan

        scan = lane_scan(p.extent[0], splits, p.geometry)
        if len(scan.graph) != start:
            raise ValueError("Unmatched lane ABI")
        p.graph[:start], p.actions[:start] = scan.graph, scan.actions
        p.preamble, p.repeat, p.last = scan.preamble, scan.repeat, scan.last
    direct = "0"
    for k in (8, 4):
        if k < splits:
            direct = f"(*p9<{z * t * k}?{k}:{direct})"
    column = f"(blockIdx.x%{parts}*{32 * width}+lane*{width})"
    row = f"(blockIdx.x/{parts})"
    state = f"flashinfer::state_t<{width}> st;"
    publish = f"""
        for(int k=0;k<{width};++k) RESULT.v[k]=st.o[k];
        RESULT.v[{width}]=st.m; RESULT.v[{width + 1}]=st.d;
    """

    def body(i, count, code):
        p.graph[i] = replace(p.graph[i], size=4 * count)
        p.actions[i] = dict(p.actions[i], count=count, dtype="float", code=code, blocks=32 * parts)

    for j in range(stripes):
        body(
            start + j,
            width + 2,
            f"""
            {state}
            int direct={direct};
            #pragma unroll
            for(int u=0;u<{max(8, splits // stripes)};++u) {{
                if(direct ? ({j}==0 && u<direct) : u<{splits // stripes}) {{
                    int r={row}*{splits}+(direct ? u : u*{stripes}+{j});
                    flashinfer::vec_t<float,{width}> x;
                    x.load(p7+r*{dim}+{column});
                    st.merge(x,p8[2*r],p8[2*r+1]);
                }}
            }}
            {publish}""",
        )
    restore = f"""{state}
        for(int k=0;k<{width};++k) st.o[k]=ARG0_.v[k];
        st.m=ARG0_.v[{width}]; st.d=ARG0_.v[{width + 1}];"""
    combine = [restore, f"if(!{direct}) {{"]
    for j in range(1, stripes):
        combine.append(f"""
            flashinfer::vec_t<float,{width}> x{j};
            for(int k=0;k<{width};++k) x{j}[k]=ARG{j}_.v[k];
            st.merge(x{j},ARG{j}_.v[{width}],ARG{j}_.v[{width + 1}]);""")
    body(start + stripes, width + 2, "\n".join(combine + ["}", publish]))
    body(
        start + stripes + 1,
        width,
        restore
        + f"""
        st.normalize();
        for(int k=0;k<{width};++k) RESULT.v[k]=st.o[k];""",
    )
    body(
        start + stripes + 2,
        0,
        f"""
        for(int k=0;k<{width};++k) p10[{row}*{dim}+{column}+k]=BF(ARG0_.v[k]);""",
    )
    return p


def regular(p, b):
    """Recognize lane-isomorphic operations that can share one instruction stream."""
    stripes = p.extent[2]
    first = len(p.graph) - stripes - 3
    return (
        not b.get("ctas")
        and [i for i, _ in b["ops"]] == list(range(first, len(p.graph)))
        and [w for _, w in b["ops"]] == [*range(stripes), 0, 0, 0]
    )


def compact(p, plan):
    """Vectorize contiguous warp owners without reassociating the fold."""
    from inst_donors.streams import launch

    dim, _, z, t = p.geometry
    _, splits, stripes = p.extent
    parts = p.tiles["parts"]
    width = dim // (32 * parts)
    size = width * 32
    skip = p.tiles.get("trim", False)
    direct = "0"
    for k in (8, 4):
        if k < splits:
            direct = f"(pos<{z * t * k}?{k}:{direct})"
    rows = splits // stripes
    read = f"""
        flashinfer::vec_t<float,{width}> x;
        x.load(p7+idx*{dim}+col);
        st.merge(x,p8[2*idx],p8[2*idx+1]);"""
    # Equal-stride leaves are load-coalesced by the common warp index.
    lines = [
        "cudaGridDependencySynchronize();" if plan["acquire"] else "",
        f"""
        int w=threadIdx.y, lane=threadIdx.x, head=blockIdx.x/{parts}, pos=*p9;
        int col=(blockIdx.x%{parts})*{size}+lane*{width};
        flashinfer::state_t<{width}> st;
        __shared__ float o[{stripes}][{size}], md[{stripes}][2];
        int direct={direct};
        if(direct) {{
            if(!w) {{
                #pragma unroll
                for(int j=0;j<8;++j) if(j<direct) {{
                    int idx=head*{splits}+j;
                    {read}
                }}
            }}
        }} else {{
            #pragma unroll
            for(int j=0;j<{rows};++j) {{
                int stripe=w+j*{stripes};
                if({"stripe*" + str(z * t) + "<=pos" if skip else "true"}) {{
                    int idx=head*{splits}+stripe;
                    {read}
                }}
            }}
            st.o.store(o[w]+lane*{width});
            if(!lane) {{ md[w][0]=st.m; md[w][1]=st.d; }}
            __syncthreads();
            if(!w) {{
                #pragma unroll
                for(int j=1;j<{stripes};++j) {{
                    flashinfer::vec_t<float,{width}> x;
                    x.load(o[j]+lane*{width});
                    st.merge(x,md[j][0],md[j][1]);
                }}
            }}
        }}
        if(!w) {{ st.normalize(); st.o.cast_store(p10+head*{dim}+col); }}
    """,
    ]
    plan.update(shared_bytes=stripes * (size + 2) * 4, sync=["CTA reduction"])
    return launch(p, plan, 32 * parts, f"32,{stripes}", lines)
