"""Form same-tile macro stages from data and completion edges and emit their worker loop."""

from graphlib import TopologicalSorter
from math import ceil

from inst_donors.lower import pointwise_instructions


def candidate(graph, ids, inputs, outputs, width, rule):
    from inst_compiler import Choice, macro

    size = rule.get("ops_per_stage", 1)
    banks, workers = rule["banks"], rule["workers"]
    if size < 1 or banks not in (1, 2, 4, 8) or workers < 1:
        raise ValueError("Invalid lane queue stage size, bank count or worker count")
    if len(ids) <= size:
        return None
    predecessors = {i: set() for i in ids}
    for edge in graph.edges:
        before, after = edge["producer"], edge["consumer"]
        if before in predecessors and after in predecessors:
            if edge["mapping"] != "same_tile":
                return None
            predecessors[after].add(before)
    order = tuple(TopologicalSorter(predecessors).static_order())
    chunks = [order[i : i + size] for i in range(0, len(order), size)]
    owner = {n: j for j, chunk in enumerate(chunks) for n in chunk}
    parents = [
        {owner[u] for n in chunk for u in predecessors[n] if owner[u] != j}
        for j, chunk in enumerate(chunks)
    ]
    # Roots have no publication to wait for and can be claimed immediately.
    order = sorted(range(len(chunks)), key=lambda j: bool(parents[j]))
    ranks = {j: i for i, j in enumerate(order)}
    roots = sum(not p for p in parents)
    if roots == len(chunks):
        return None
    stages = [
        macro(
            "pointwise", [graph.ops[n] for n in chunks[j]], *graph.boundary(chunks[j]), width=width
        )
        for j in order
    ]
    links = [
        dict(
            source=ranks[u],
            destination=ranks[v],
            transport="ready_queue",
            mapping="same_tile",
            banks=banks,
        )
        for v in order
        for u in sorted(parents[v])
    ]
    attrs = dict(
        width=width,
        workers=workers,
        banks=banks,
        roots=roots,
        transport="ready_queue",
        home_bank=rule.get("home_bank", "cta"),
        producer_sm_residues=rule.get("producer_sm_residues", 0),
        trace=rule.get("trace", False),
    )
    group = macro("ready_group", [graph.ops[n] for n in ids], inputs, outputs, **attrs)
    group.update(stages=stages, connections=links)
    key = f"lane/ready_queue/{','.join(i['op'] for i in group['insts'])}/cut{size}"
    return Choice(len(ids), key, rule["cost_us"], [group])


def emit(group, batch):
    a, stages = group["attrs"], group["stages"]
    count, roots = len(stages), a["roots"]
    elements = batch * a["width"]
    tiles = ceil(elements / 1024)
    names = group["inputs"] + group["outputs"]
    temps = list(dict.fromkeys(n for stage in stages for n in stage["outputs"] if n not in names))
    ptr = {n: f"arg{i}" for i, n in enumerate(names + temps)}
    params = ", ".join(f"BF* {v}" for v in ptr.values())
    children = [[] for stage in stages]
    fanin = [0] * count
    for edge in group["connections"]:
        children[edge["source"]].append(edge["destination"])
        fanin[edge["destination"]] += 1
    bodies = []
    for i, stage in enumerate(stages):
        local = [f"BF* p{j}={ptr[n]};" for j, n in enumerate(stage["inputs"] + stage["outputs"])]
        body = "\n".join(local + pointwise_instructions(stage))
        publish = []
        for j in children[i]:
            code = f"state->queues.push({j - roots + 1}, tile);"
            if fanin[j] > 1:
                code = (
                    f"if (wf_ready::Atomic(state->arrived[{j}][tile]).fetch_add("
                    f"1,cuda::memory_order_acq_rel)=={fanin[j] - 1}) " + code
                )
            publish.append(code)
        bodies.append(f"""case {i}: {{
            if (base<{elements}) {{
                {body}
            }}
            __syncthreads();
            if (!threadIdx.x) {{
                {("wf_ready::stamp(trace,job,1);" if a["trace"] else "")}
                {" ".join(publish)}
            }}
            break;
        }}""")
    # cudaLaunchKernel takes addresses of host-side argument slots.
    nargs = len(ptr) + 2
    source = f"""
struct State {{
    wf_ready::Queues<{tiles},{a["banks"]},{count - roots},{roots}> queues;
    unsigned arrived[{count}][{tiles}];
}};
extern "C" size_t workspace() {{ return sizeof(State); }}
__global__ void execute({params}, State* state, unsigned long long* trace) {{
    __shared__ int next, last;
    {"cudaTriggerProgrammaticLaunchCompletion();" if a.get("trigger") else ""}
    for (;;) {{
        if (!threadIdx.x) next=state->queues.next<{str(a.get("home_bank")=="sm").lower()},{a.get("producer_sm_residues",0)}>();
        __syncthreads();
        int job=next;
        if (job<0) break;
        int tile=job%{tiles}, base=(tile*128+threadIdx.x)*8;
        {"if (!threadIdx.x) wf_ready::stamp(trace,job,0);" if a["trace"] else ""}
        switch (job/{tiles}) {{
            {chr(10).join(bodies)}
        }}
        __syncthreads();
    }}
    wf_ready::finish(state,threadIdx.x,128,last);
}}
extern "C" int launch(void** ptr,cudaStream_t stream) {{
    void* args[{nargs}];
    for (int i=0;i<{nargs};++i) args[i]=ptr+i;
    return cudaLaunchKernel((const void*)execute,dim3({min(tiles * roots, a["workers"])}),dim3(128),args,0,stream);
}}
"""
    return source, [elements] * len(temps), tiles * count
