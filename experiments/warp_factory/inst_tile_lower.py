"""CUDA realization of a placed CTA-local tile loop.

Bindings supply only operand addresses, tail bounds and arithmetic fragments.
The same program can issue copies cooperatively or on disjoint warps.
"""

from inst_composition import place, protocol


def emit_loop(loop, plan, *, bindings, arithmetic, start, end, stride, setup=(), acquire=False, profile=False,
              predicates=None):
    if place(loop, plan["choice"]) != plan:
        raise ValueError("Stale warp placement or tile dependency")
    choice = plan["choice"]
    slots, producers, method = (choice[k] for k in ("slots", "producer_warps", "copy"))
    consumers = plan["compute_warps"]
    workers = consumers*32
    wait = "cudaGridDependencySynchronize();" if acquire else ""
    # For a late issue, acquire before the first copy. Only immutable reads
    # are eligible for motion through the incoming launch edge.
    before = []
    if choice.get("issue") in ("late", "after_setup") and acquire:
        before = [wait]
        acquire, wait = False, ""
    lines = before + [f"int first={start};", f"if(first>={end}) {{ {wait} return; }}",
             "int wf_tid=threadIdx.x+blockDim.x*(threadIdx.y+blockDim.y*threadIdx.z);"]
    if choice.get("issue") == "after_setup":
        if not setup:
            raise ValueError("No independent setup to cross")
        # Dedicated writers rendezvous with consumers at port initialization.
        # Co-placed copies cannot pass the loads in setup.
        lines += [f"if(wf_tid<{workers}) {{", *setup, 'asm volatile("":::"memory");', "}"]
        setup = ()
    actions = plan["insts"]
    moves = plan["moves"]

    def issue(index, slot):
        body = []
        # Co-iterate compatible copies. One vector index and one bounds
        # predicate serve all destinations assigned to the same warps.
        spans = [bindings[actions[m]["outputs"][0]](index, slot) for m in moves]
        sizes = [loop["values"][actions[m]["outputs"][0]]["bytes"] for m in moves]
        if (method == "async" and not producers and len(set(sizes)) == 1
                and len({s[2:] for s in spans}) == 1):
            size = sizes[0]
            valid, reserved = spans[0][2:]
            vector_loop = f"for(int j=wf_tid*8;j<{size//2};j+={workers*8}) {{"
            body += ["{ using namespace flashinfer::cp_async;", f"if(({valid})=={size}) {{",
                     "#pragma unroll", vector_loop]
            for src, dst, *_ in spans:
                body.append(f"load<128,PrefetchMode::kPrefetch>({dst}+j,({src})+j);")
            body += ["}", "} else {", "#pragma unroll", vector_loop,
                     f"bool live=2*j<({valid});", f"if(!live && 2*j<({valid})+{reserved}) continue;"]
            for src, dst, *_ in spans:
                body.append("pred_load<128,PrefetchMode::kPrefetch,SharedMemFillMode::kFillZero>"
                            f"({dst}+j,({src})+(live?j:0),live);")
            return body + ["}", "}", "commit_group(); }"]
        for m in moves:
            op = actions[m]
            src, dst, valid, reserved = bindings[op["outputs"][0]](index, slot)
            size = loop["values"][op["outputs"][0]]["bytes"]
            lo, hi = op["warps"][0], op["warps"][-1]+1
            if producers > 1:
                body.append(f"if(wf_tid>={lo*32} && wf_tid<{hi*32}) {{")
            if method == "bulk":
                body.append(f"port.bulk<{size}>(it,wf_tid%32,{dst},{src},{valid},{reserved});")
            else:
                threads = (hi-lo)*32
                tid = f"(wf_tid-{lo*32})" if producers else "wf_tid"
                body.append(f"wf_tile::copy<{size},{threads},{str(method=='async').lower()}>"
                            f"({dst},{src},{tid},{valid},{reserved});")
            if producers > 1:
                body.append("}")
        if method == "async":
            body.append("flashinfer::cp_async::commit_group();")
        return body

    def compute(i):
        op = actions[i]
        body = [arithmetic(op, "sm[slot]")]
        if i in plan["local_barriers"]:
            body.append(f'asm volatile("bar.sync 1, {workers};":::"memory");')
        if "predicate" in op:
            return [f"if({predicates[op['predicate']]}) {{", *body, "}"]
        return body

    if producers:
        arrivals = len(moves) if method == "bulk" else producers
        port = (f"wf_tile::Named<{slots},{plan['threads']}> port;" if protocol(choice) == "named"
                else f"__shared__ wf_tile::Channel<{slots},{consumers},{arrivals}> port;")
        lines += [port,
                  "if(!wf_tid) port.init();", "__syncthreads();",
                  f"if(wf_tid>={workers}) {{",
                  f"for(int it=0;first<{end};first+={stride},++it) {{",
                  f"int slot=it%{slots};", "port.acquire(it);"]
        lines += issue("first", "slot")
        if acquire:
            lines.append(f"if(!it) {wait}")
        if method == "async":
            lines.append("flashinfer::cp_async::wait_group<0>();")
        if method != "bulk":
            lines.append("port.publish(it,wf_tid%32);")
        lines += ["}", "} else {"]
    else:
        for j in range(max(slots-1, 1)):
            idx = f"(first+{j*stride})"
            lines += [f"if({idx}<{end}) {{", *issue(idx, str(j)), "}"]
            if slots > 2:
                lines.append("else flashinfer::cp_async::commit_group();")
    lines += [wait, *setup]
    if profile:
        lines.append("unsigned long long begin=clock64(),waiting=0;")
    lines += [f"for(int it=0;first<{end};first+={stride},++it) {{", f"int slot=it%{slots};"]
    if profile:
        lines.append("auto before=clock64();")
    if not producers and slots == 1:
        lines += ["if(it) {", *issue("first", "slot"), "}"]
    boundary = 0 if producers else plan["first_read"]
    for i in range(boundary):
        if i not in moves:
            lines += compute(i)
    if producers:
        lines.append("port.consume(it);")
    else:
        if method == "async":
            lines.append(f"flashinfer::cp_async::wait_group<{slots-2}>();")
        lines.append("__syncthreads();")
    if profile:
        lines.append("waiting+=clock64()-before;")
    if not producers and slots > 1:
        lines += [f"int next=first+{(slots-1)*stride};",
                  f"if(next<{end}) {{", *issue("next", f"(slot+{slots-1})%{slots}"), "}"]
        if slots > 2:
            lines.append("else flashinfer::cp_async::commit_group();")
    for i in range(boundary, len(actions)):
        if i not in moves:
            lines += compute(i)
        if i == plan["last_read"]:
            if producers:
                guard = f"if(first+{slots*stride}<{end}) " if protocol(choice) == "named" else ""
                lines.append(guard+"port.release(it,wf_tid%32);")
            elif slots == 1:
                lines.append("__syncthreads();")
    lines.append("}")
    if profile:
        lines += ["auto elapsed=clock64()-begin;", "if(!(wf_tid%32)) {",
                  f"int offset=2*((blockIdx.y*gridDim.x+blockIdx.x)*{consumers}+wf_tid/32);",
                  "cycles[offset]=waiting; cycles[offset+1]=elapsed;", "}"]
    if producers:
        lines.append("}")
    lines.append("__syncthreads();")
    return lines
