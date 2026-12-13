"""Hopper placement primitives shared by the cycle compiler and CUDA emitters.

A sampled SM ID can be sparse or change on preemption. Only optional
cache hints use it directly. Required tiles use a snapshot permutation or unique epoch claims.
"""

# Opt-in on SM90. With this reservation a second worker cannot co-reside.
RESERVE = 120 * 1024


def prefetch(
    pointer,
    size,
    chunk,
    workers,
    *,
    route="cta",
    warp=0,
    late=False,
    tid="threadIdx.x",
    block="blockIdx.y*gridDim.x+blockIdx.x",
    blocks="gridDim.x*gridDim.y",
):
    """Issue immutable, byte-bounded L2 bulk hints from one selected warp."""
    if any(type(x) is not int for x in (size, chunk, workers, warp)) or type(late) is not bool:
        raise ValueError("Invalid packet coordinates")
    if not (
        0 < size <= 2**31 - 1
        and 0 < chunk <= 65536
        and not (size % 16 or chunk % 16)
        and 0 <= workers <= 2**31 - 1
        and 0 <= warp < 32
        and route in ("cta", "sm", "even", "odd")
    ):
        raise ValueError("Invalid packet prefetch")
    route_code = ""
    if route != "cta":
        route_code = 'unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));'
        if route == "sm":
            # Each SM requests its own stripe, including on the next token.
            # Missing or duplicate hints do not affect operand availability.
            route_code += "\n stripe=sm%issuers;"
        else:
            route_code += f"\n if((sm&1u)!={int(route == 'odd')}) stripe=issuers;"
    return f"""
    if(({tid})=={32 * warp}) {{
        int blocks_={blocks}, slot_={block};
        int issuers={f"min({workers},blocks_)" if workers else "blocks_"};
        int stripe={"blocks_-1-slot_" if late else "slot_"};
        if(stripe<issuers) {{
            {route_code}
            if(stripe<issuers) for(size_t off=size_t(stripe)*{chunk};off<{size};off+=size_t(issuers)*{chunk}) {{
                int n=min({chunk},int({size}-off));
                asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;" :: "l"(reinterpret_cast<const char*>({pointer})+off),"r"(n):"memory");
            }}
        }}
    }}"""


def reservation(spec):
    # The shared variants use only the static storage of the task.
    return RESERVE if spec.residency in ("resident", "ranked") else 0


def worker(s, key, args, formals, body, tile_rank, groups):
    """Lower any compatible single-tile CTA body into resident SM workers."""
    ranked = s.residency.startswith("ranked")
    claim = s.residency in ("claim", "claim_id")
    assign = "owner=blockIdx.x;"
    if claim:
        # One serial graph stream owns the workspace. The incoming wait
        # precedes the claim, so the next use cannot overtake this launch.
        # Each grid has N workers claiming N slots. A failed probe means
        # that slot is already owned. No CTA waits for another to run.
        assign = f"""
        auto epoch=reinterpret_cast<unsigned long long*>(placement+2*gridDim.x);
        unsigned round=1u+unsigned(atomicAdd(epoch,1ULL)/gridDim.x);
        auto slots=placement+2*gridDim.x+2;
        unsigned pos={"(2u*sm)%gridDim.x" if s.residency == "claim" else "blockIdx.x"};
        for(unsigned k=0;k<gridDim.x;++k) {{
            if(atomicExch(&slots[pos],round)!=round) {{owner=pos; break;}}
            if(++pos==gridDim.x) pos=0;
        }}
        """
    hint = (
        prefetch(
            "successor_weight",
            s.successor_bytes,
            s.successor_chunk,
            s.successor_workers,
            route=s.hint_route,
            warp=s.hint_warp,
            late=s.hint_tail,
            block="owner",
        )
        if s.successor_bytes
        else ""
    )
    ranking = (
        """
        cooperative_groups::this_grid().sync();
        // Order by (sampled SM, block ID). One warp reads the snapshot.
        if(threadIdx.x<32) {
            int less=0;
            for(int i=threadIdx.x;i<gridDim.x;i+=32) {
                unsigned other=placement[i];
                less+=(other<here || (other==here && i<blockIdx.x));
            }
            unsigned rank=__reduce_add_sync(0xffffffffu,less);
            if(!threadIdx.x) owner=rank;
        }
        __syncthreads();
    """
        if ranked
        else ""
    )
    # PDL release/acquire are per grid, including workers with no final tile.
    trigger = "cudaTriggerProgrammaticLaunchCompletion();" if s.trigger else ""
    wait = "cudaGridDependencySynchronize();" if s.acquire else ""
    return f"""
__device__ __forceinline__ void task_{key}({args},int work) {{
    int group=0, split=0, first=0, end={s.packets};
    int tile={tile_rank("work")},warp=threadIdx.x/32,lane=threadIdx.x%32;
    {body}
}}
__global__ void dense_{key}({args},unsigned* placement) {{
    {trigger}
    {wait}
    __shared__ unsigned owner;
    {"__shared__ unsigned here;" if ranked else ""}
    if(!threadIdx.x) {{
        unsigned sm;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
        placement[blockIdx.x]=sm;
        {"here=sm;" if ranked else ""}
        {assign}
    }}
    __syncthreads();
    {ranking}
    if(!threadIdx.x) placement[gridDim.x+blockIdx.x]=owner;
    {hint if s.hint_phase == "entry" else ""}
    for(int work=owner;work<{groups};work+=gridDim.x) {{
        task_{key}({formals},work);
        __syncthreads();
    }}
    {hint if s.hint_phase == "worker_tail" else ""}
}}
"""


def launch(s, key, threads, arguments):
    if s.residency in ("claim", "claim_id"):
        wait = (
            "cudaLaunchAttribute a{}; a.id=cudaLaunchAttributeProgrammaticStreamSerialization; a.val.programmaticStreamSerializationAllowed=1; cfg.attrs=&a; cfg.numAttrs=1;"
            if s.acquire
            else ""
        )
        return f"""
        cudaLaunchConfig_t cfg{{}};
        cfg.gridDim=grid; cfg.blockDim=dim3({threads}); cfg.stream=stream;
        {wait}
        return cudaLaunchKernelEx(&cfg,dense_{key},{arguments},placement);
        """
    attr = (
        "attr[1].id=cudaLaunchAttributeProgrammaticStreamSerialization; attr[1].val.programmaticStreamSerializationAllowed=1;"
        if s.acquire
        else ""
    )
    return f"""
    cudaLaunchAttribute attr[2]={{}};
    attr[0].id=cudaLaunchAttributeCooperative;
    attr[0].val.cooperative=1;
    {attr}
    cudaLaunchConfig_t cfg{{}}; cfg.gridDim=grid; cfg.blockDim=dim3({threads});
    cfg.attrs=attr; cfg.numAttrs={1 + int(s.acquire)}; cfg.stream=stream;
    cfg.dynamicSmemBytes={reservation(s)};
    return cudaLaunchKernelEx(&cfg,dense_{key},{arguments},placement);
    """
