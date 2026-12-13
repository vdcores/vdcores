"""Multi-CTA lowering for the lane-fragment ABI.

Each block row owns one rank of a logical tile. DSM stays within one
cluster. Nonlocal edges on a cooperative grid use global scratch and grid
barriers. No block polls a peer which may have yet to become resident.
"""


def emit(program, mapping, stage):
    p = mapping["macros"][stage]
    n, threads = p["ranks"], p["threads"]
    clustered = p["fabric"] == "cluster"
    shared = p["shared_bytes"]
    dynamic = shared if shared > 48 * 1024 else 0
    count = len(program.ports) + bool(mapping["stride"])
    args = [f"{kind} p{i}" for i, kind in enumerate(program.ports)]
    if mapping["stride"]:
        args.append("char* spill")
    code = [f"__global__ void __launch_bounds__({threads}) KERNEL({', '.join(args)}) {{"]
    if p["trigger"]:
        code.append("cudaTriggerProgrammaticLaunchCompletion();")
    # All ranks, including inactive tail ranks, discharge dependencies.
    if p["acquire"]:
        code.append("cudaGridDependencySynchronize();")
    group = "this_cluster" if clustered else "this_grid"
    code += [
        f"auto team=cooperative_groups::{group}();",
        "[[maybe_unused]] int warp=threadIdx.x/32, lane=threadIdx.x%32, cta=blockIdx.y;",
    ]
    if dynamic:
        code.append("extern __shared__ __align__(16) char sm[];")
    elif shared:
        code.append(f"__shared__ __align__(16) char sm[{shared}];")
    here, ranks = dict(p["ops"]), p["ctas"]
    used = set(here).union(*(program.graph[i].inputs for i in here))
    for i in sorted(used):
        a = program.actions[i]
        if program.graph[i].size:
            code.append(f"struct alignas(4) V{i} {{ {a['dtype']} v[{a['count']}]; }};")
    # Cooperative grids can have fewer resident teams than logical tiles.
    # Use a uniform trip count for grid.sync, even with ragged tile loops.
    code += [
        f"for(unsigned wave=0;wave<{program.blocks};wave+=gridDim.x) {{",
        f"int task=wave+blockIdx.x; bool live=task<{program.blocks};",
        f"int logical=live ? task : 0; [[maybe_unused]] constexpr int tiles={program.blocks};",
    ]

    def logical(s):
        return s.replace("blockIdx.x", "logical").replace("gridDim.x", "tiles")

    code.append(logical(program.preamble))
    for i in here:
        if program.graph[i].size:
            code.append(f"V{i} r{i};")
        init = program.actions[i]["init"]
        if init:
            code.append(logical(init).replace("STATE", f"state{i}"))
    if clustered:
        code.append(f"for(int it=0; {logical(program.repeat)}; ++it) {{")
    else:
        code.append(f"for(int it=0; it<{program.steps}; ++it) {{")
    code.append(f"bool valid=live && ({logical(program.repeat)});")

    def global_ptr(i):
        it = "0" if program.graph[i].cadence == "first" else "it"
        return f"spill+(size_t({it})*tiles+logical)*{mapping['stride']}+{mapping['spill'][i]}"

    completions = {j for op in program.graph for j in (*op.after, *op.grid_after)}
    for pos, (i, w) in enumerate(p["ops"]):
        if pos in p.get("remote_sync", ()):
            code.append("team.sync();")
        elif pos in p["sync"]:
            code.append("__syncthreads();")
        op = program.graph[i]
        guard = {"first": "!it", "last": logical(program.last), "each": "true"}[op.cadence]
        code.append(f"if(valid && cta=={ranks[i]} && warp>={w} && warp<{w + op.width} && ({guard})) {{")
        code.append(f"[[maybe_unused]] int rank=threadIdx.x-{32 * w};")
        body = logical(program.actions[i]["code"]).replace("RESULT", f"r{i}").replace("STATE", f"state{i}")
        for j, src in enumerate(op.inputs):
            if src in here and ranks[src] == ranks[i] and here[src] == w:
                var = f"r{src}"
            else:
                if src not in here or (not clustered and ranks[src] != ranks[i]):
                    ptr = global_ptr(src)
                else:
                    ptr = f"sm+{p['shared'][src]}"
                    if ranks[src] != ranks[i]:
                        ptr = f"team.map_shared_rank({ptr},{ranks[src]})"
                var = f"a{j}"
                code.append(f"V{src} {var}=reinterpret_cast<V{src}*>({ptr})[rank];")
            body = body.replace(f"ARG{j}_", var)
        if op.after:
            code.append("__syncwarp();")
        code.append(body)
        if i in completions and op.size:
            code.append(
                f'for(int u=0;u<{op.size // 4};++u) asm volatile(""::"r"(reinterpret_cast<unsigned*>(&r{i})[u]):"memory");'
            )
        if i in p["shared"]:
            code.append(f"reinterpret_cast<V{i}*>(sm+{p['shared'][i]})[rank]=r{i};")
        if i in mapping["spill"]:
            code.append(f"reinterpret_cast<V{i}*>({global_ptr(i)})[rank]=r{i};")
        code.append("}")
    # Retire all remote reads before overwriting storage or exiting a rank.
    code += ["team.sync();", "}}}"]
    if dynamic:
        code.append(
            f'extern "C" int prepare_KERNEL() {{return cudaFuncSetAttribute(KERNEL,cudaFuncAttributeMaxDynamicSharedMemorySize,{dynamic});}}'
        )
    if clustered:
        code.append(
            f'extern "C" int inspect_KERNEL(int* m,int* a) {{return wf_cluster::inspect((const void*)KERNEL,dim3({program.blocks},{n}),dim3({threads}),{n},m,a,false,{dynamic});}}'
        )
    code += [
        'extern "C" int LAUNCH(void** ptr,cudaStream_t stream) {',
        f"void* args[{count}]; for(int j=0;j<{count};++j) args[j]=ptr+j;",
        f"int tiles={program.blocks}; cudaLaunchAttribute attr[2]={{}};",
    ]
    if clustered:
        code += ["attr[0].id=cudaLaunchAttributeClusterDimension;", f"attr[0].val.clusterDim={{1,{n},1}};"]
    else:
        code += [
            "int sm,device,live; auto rc=cudaGetDevice(&device); if(rc) return rc;",
            "rc=cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,device); if(rc) return rc;",
            f"rc=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&live,KERNEL,{threads},{dynamic}); if(rc) return rc;",
            f"if(tiles>live*sm/{n}) tiles=live*sm/{n}; if(!tiles) return cudaErrorCooperativeLaunchTooLarge;",
            "attr[0].id=cudaLaunchAttributeCooperative; attr[0].val.cooperative=1;",
        ]
    code += [
        "attr[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;",
        "attr[1].val.programmaticStreamSerializationAllowed=1;",
        f"cudaLaunchConfig_t cfg{{}}; cfg.gridDim=dim3(tiles,{n}); cfg.blockDim=dim3({threads});",
        f"cfg.stream=stream; cfg.dynamicSmemBytes={dynamic}; cfg.attrs=attr; cfg.numAttrs={1 + int(p['acquire'])};",
        "return cudaLaunchKernelExC(&cfg,(const void*)KERNEL,args); }",
    ]
    return "\n".join(code) + "\n"
