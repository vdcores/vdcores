"""Split CUTLASS producer/consumer pipeline operations over a shared operand ring."""

if __package__:
    from .inst_progress import PROGRESS_POLICIES
else:
    from inst_progress import PROGRESS_POLICIES

PRODUCER = (
    "packet.producer.begin",
    "packet.slot.acquire",
    "packet.expect.bytes",
    "packet.copy.async",
    "packet.producer.end",
)
CONSUMER = ("packet.wait.ready", "packet.read.shared", "packet.release")


def preload_anchor(seq, point):
    if point == "entry":
        return None
    names = {"pdl.acquire"}
    if point == "input_ready":
        names.update(("cta.broadcast", "norm.apply.register"))
    return next((op for op in reversed(seq) if op["op"] in names), None)


def place_hint(s, seq, make):
    """Move a consumer's L2 hint, preserving execution order in the SSA."""
    result = [i for i in seq if i["op"] != "load.weight.prefetch"]
    for i in result:
        if i["op"] == "pdl.acquire":
            i["inputs"].remove("prefetched")
    anchor = preload_anchor(result, s.a_prefill_at)
    start = result.index(anchor) + 1 if anchor else int(result[0]["op"] == "pdl.trigger")
    hint = make("load.weight.prefetch", ["weight", *(anchor["outputs"] if anchor else [])],
                ["prefetched"])
    consumer = next(i for i in result[start:] if i["op"] in ("norm_load", "loop.k.begin"))
    consumer["inputs"].append("prefetched")
    result.insert(start, hint)
    return result


def specialize(s, seq, make):
    tiles = 4 if s.atom == "wgmma_rs" else 1
    warps = tiles * s.k_groups
    loader = {"first_warp": warps, "warp_count": 1, "collective_threads": 32}
    compute = {"first_warp": 0, "warp_count": warps, "collective_threads": 32}
    group = {"first_warp": 0, "warp_count": warps + 1, "collective_threads": 32}
    result = []
    for op in seq:
        name = op["op"]
        if name == "weight.prime.register":
            op = dict(
                make("packet.hint", ["weight"], ["first_packet"]), execution=loader
            )
        if name == "load.weight.prefetch":
            op = dict(make("packet.hint", ["weight"], ["prefetched"]), execution=loader)
        if name == "loop.k.begin":
            # All activation producers have finished their CTA-wide barriers.
            # Each phase of the producer loop runs concurrently with its consumer.
            ready = next(
                (
                    x["outputs"][0]
                    for x in reversed(result)
                    if x["op"] in ("activation.publish", "cta.broadcast", "pdl.acquire")
                ),
                None,
            )
            result.append(
                dict(
                    make(
                        "packet.init",
                        [ready] if ready else [],
                        ["ring", "ready_channel", "empty_channel"],
                    ),
                    execution=group,
                )
            )
            chain = (
                "ring",
                "phase_index",
                "empty_slot",
                "transaction",
                "issued",
                "producer_path",
            )
            for j, producer in enumerate(PRODUCER):
                inputs = [chain[j]]
                if producer == "packet.copy.async":
                    inputs.extend(["weight", "ready_channel"])
                if producer == "packet.slot.acquire":
                    inputs.append("empty_channel")
                result.append(
                    dict(make(producer, inputs, [chain[j + 1]]), execution=loader)
                )
            op = dict(op, inputs=[*op["inputs"], "ready_channel"])
        if name == "load.weight.packet":
            result.extend(
                [
                    dict(
                        make(
                            "packet.wait.ready",
                            ["ready_channel", "iter"],
                            ["ready_slot"],
                        ),
                        execution=compute,
                    ),
                    dict(
                        make("packet.read.shared", ["ready_slot"], ["loaded"]),
                        execution=compute,
                    ),
                    dict(
                        make(
                            "packet.release", ["loaded", "empty_channel"], op["outputs"]
                        ),
                        execution=compute,
                    ),
                ]
            )
        else:
            result.append(op)
    if s.a_prefill:
        # Immutable packets can cross the PDL acquire. No producer blocks on an
        # empty slot in the prologue. The cyclic producer resumes at a_prefill.
        result = [i for i in result if i["op"] not in ("packet.hint", "packet.init")]
        start = int(result[0]["op"] == "pdl.trigger")
        anchor = preload_anchor(result, s.a_prefill_at)
        if anchor:
            start = result.index(anchor) + 1
        if s.a_prefill_at != "entry":
            for inst in result:
                if inst["op"] == "pdl.acquire":
                    inst["inputs"] = ["activation"]
        prefill = [
            dict(
                make("packet.init", anchor["outputs"] if anchor else [],
                     ["ring", "ready_channel", "empty_channel"]),
                execution=group,
            )
        ]
        issued = "ring"
        for q in range(s.a_prefill):
            tx = f"prefill_tx{q}"
            prefill += [
                dict(
                    make("packet.prefill.expect", [issued], [tx], packet=q),
                    execution=loader,
                ),
                dict(
                    make(
                        "packet.prefill.copy", [tx, "weight"], [f"prefill{q}"], packet=q
                    ),
                    execution=loader,
                ),
            ]
            issued = f"prefill{q}"
        for pos, i in enumerate(result):
            i["inputs"] = [
                issued if n in ("first_packet", "prefetched") else n
                for n in i["inputs"]
            ]
            if pos >= start and i["op"] == "norm_load":
                i["inputs"].append(issued)
            if i["op"] == "packet.producer.begin":
                i["inputs"].append(issued)
                if ready:
                    i["inputs"].append(ready)
        result[start:start] = prefill
    for inst in result:
        op = inst["op"]
        if op in (
            "packet.slot.acquire",
            "packet.release",
            "packet.copy.async",
            "packet.wait.ready",
        ):
            channel = (
                "empty" if op in ("packet.slot.acquire", "packet.release") else "ready"
            )
            inst["attrs"].update(
                channel=channel,
                slots=s.a_stages,
                memory="cta.shared",
                iteration_distance=s.a_stages if channel == "empty" else 0,
            )
    return result


def lower(s, i):
    t = 4 if s.atom == "wgmma_rs" else 1
    w, slots = s.k_groups, s.a_stages
    place = f"StripePlacement<{s.warps},{w}>"

    def source(wave):
        return (f"weight+(packet_address<{s.tile_group},{s.packets}>(tile-group+lane,"
                f"{place}::packet({wave}))*{s.warps}+{place}::rank({wave},0))*96")

    op = i["op"]
    owner = f"threadIdx.x >= {32 * t * w}"
    if op == "packet.hint":
        return (
            f"if({owner} && lane<{t}) {{auto src={source('first')}; cute::SM90_BULK_COPY_G2S::PREFETCH::copy(src,{w * 96 * 16});}}"
        )
    if op == "packet.init":
        grants = s.packet_order is not None and s.packet_order != "progress_hint"
        requests = s.packet_order in PROGRESS_POLICIES
        extra = ("__shared__ uint64_t grants[2];" if grants else "") + (
            "__shared__ uint64_t requests[2];" if requests else "")
        init = ("cute::initialize_barrier(grants[s],1);" if grants else "") + (
            f"cute::initialize_barrier(requests[s],{w});" if requests else "")
        return (
            f"__shared__ __align__(128) uint4 ring_slots[{t}][{slots}][{w * 96}]; "
            f"__shared__ uint64_t ready_bar[{t}][{slots}], empty_bar[{t}][{slots}]; {extra}"
            f"if(threadIdx.x<{t * slots}){{int r=threadIdx.x/{slots}, s=threadIdx.x%{slots}; "
            f"cute::initialize_barrier(ready_bar[r][s],1); cute::initialize_barrier(empty_bar[r][s],{w}); {init}}} "
            'asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); __syncthreads();'
        )
    if op in ("packet.prefill.expect", "packet.prefill.copy"):
        q = i["attrs"]["packet"]
        begin = f"if({owner} && lane<{t})"
        if op == "packet.prefill.expect":
            return (
                begin
                + f"cute::set_barrier_transaction_bytes(ready_bar[lane][{q}],{w * 1536});"
            )
        return (
            begin
            + f"{{auto src={source(f'first+{q}')}; "
            f"cute::SM90_BULK_COPY_G2S::copy(src,&ready_bar[lane][{q}],ring_slots[lane][{q}],{w * 1536});}}"
        )
    if op == "packet.producer.begin":
        observe = ("\n#ifdef WF_OBSERVE_CHOICES\nunsigned hits[4]={};\n#endif\n"
                   if s.packet_order in PROGRESS_POLICIES else "")
        return (
            f"if({owner}) {{{observe} if(lane<{t}) for(int q=first+{s.a_prefill};q<end;++q) {{int step=q-first, "
            f"slot=step%{slots}, phase=(step/{slots})%2;"
        )
    if op == "packet.slot.acquire":
        return f"if(step>={slots}) cute::wait_barrier(empty_bar[lane][slot],phase^1);"
    if op == "packet.expect.bytes":
        return (
            f"cute::set_barrier_transaction_bytes(ready_bar[lane][slot],{w * 96 * 16});"
        )
    if op == "packet.copy.async":
        issue = (f"auto src={source('q')}; "
                 f"cute::SM90_BULK_COPY_G2S::copy(src,&ready_bar[lane][slot],ring_slots[lane][slot],{w * 96 * 16});")
        if not s.packet_order:
            return issue
        admission = i["admission"]
        choice = "true" if admission["favor_consumer"] else "false"
        decide = ("cute::wait_barrier(ready_bar[lane][prev],prev_phase);"
                  if s.packet_order in ("full_then_issue", "progress_on_full") else "")
        if s.packet_order in PROGRESS_POLICIES:
            # One elected loader samples both conditions without suspending.
            full = "true" if s.packet_order == "progress_on_full" else "wf_test_phase(ready_bar[lane][prev],prev_phase)"
            decide += ("bool requested=wf_test_phase(requests[prev],prev_phase); "
                      f"bool full={full};\n"
                      "#ifdef WF_OBSERVE_CHOICES\nWF_OBSERVE_CHOICES(requested,full);\n#endif\n")
            choice = f"requested && full && {choice}"
        if s.packet_order == "progress_hint":
            return (f"if(step>0) {{int prev=(step-1)%2, prev_phase=((step-1)/2)%2; "
                    + decide + f"if({choice}) cute::wait_barrier(empty_bar[lane][prev],prev_phase); }} " + issue)
        return (f"if(step==0) {{{issue}}} else {{int prev=(step-1)%2, prev_phase=((step-1)/2)%2; "
                + decide + f"bool consumer_first={choice}; if(consumer_first) {{"
                "cute::arrive_barrier(grants[prev]); cute::wait_barrier(empty_bar[lane][prev],prev_phase); }"
                + issue + " if(!consumer_first) cute::arrive_barrier(grants[prev]); }")
    if op == "packet.producer.end":
        observe = ("\n#ifdef WF_OBSERVE_CHOICES\nif(!lane) wf_record(hits);\n#endif\n"
                   if s.packet_order in PROGRESS_POLICIES else "")
        return "}" + observe + " return; }"
    if op == "packet.wait.ready":
        request = ("__syncwarp(); if(!lane) cute::arrive_barrier(requests[slot]);"
                   if s.packet_order in PROGRESS_POLICIES else "")
        wait = ("cute::wait_barrier(grants[slot],((iter-first)/2)%2);"
                if s.packet_order and s.packet_order != "progress_hint" else "")
        grant = f"if(iter+1<end) {{{request} {wait}}}" if s.packet_order else ""
        return f"int slot=(iter-first)%{slots}; {grant} cute::wait_barrier(ready_bar[group][slot],((iter-first)/{slots})%2);"
    if op == "packet.read.shared":
        return (
            f"const auto* addr=ring_slots[group][slot]+warp*96+lane; "
            f"packed_packet::Quartet loaded{{PacketPipe<{w}>::read(addr),PacketPipe<{w}>::read(addr+32),"
            f"PacketPipe<{w}>::read(addr+64)}};"
        )
    if op == "packet.release":
        return f"__syncwarp(); if(!lane)cute::arrive_barrier(empty_bar[group][slot]); auto {i['outputs'][0]}=loaded;"
    return None


def preload(s, seq, make):
    """Move bounded, immutable first-packet slices across activation readiness."""
    issuer = {"first_warp": s.preload_issuer, "warp_count": 1, "collective_threads": 32}
    ops = [
        dict(make("preload.init", outputs=["preload_bar"]), execution=issuer),
        dict(make("preload.expect", ["preload_bar"], ["preload_tx"]), execution=issuer),
        dict(
            make(
                "preload.issue",
                ["weight", "preload_tx"],
                ["pending_a"],
                warps=s.preload_warps,
            ),
            execution=issuer,
        ),
    ]
    start = int(seq[0]["op"] == "pdl.trigger")
    # Keep barrier initialization and its expected byte count at entry. Only
    # the immutable-weight transfer moves when timing this bounded preload.
    anchor = preload_anchor(seq, s.a_prefill_at)
    pending = ops[-1]
    result = seq[:start] + (ops[:-1] if anchor else ops)
    issued = anchor is None
    for op in seq[start:]:
        at_anchor = op is anchor
        name = op["op"]
        if name == "load.weight.prefetch":
            continue
        if name == "pdl.acquire":
            before_wait = "pending_a" if issued else "preload_tx"
            op = make("pdl.acquire", ["activation", before_wait], ["ready"])
        if name == "norm_load":
            op = dict(op, inputs=[*op["inputs"], "pending_a" if issued else "preload_tx"])
        if name == "loop.k.begin":
            dep = next(
                (
                    i["outputs"][0]
                    for i in reversed(result)
                    if i["op"]
                    in ("cta.broadcast", "norm.apply.register", "pdl.acquire")
                ),
                "activation",
            )
            result.append(make("preload.handoff", ["pending_a", dep], ["published_a"]))
            result.append(
                dict(
                    make("preload.wait", ["published_a"], ["ready_a"]),
                    execution={
                        "first_warp": 0,
                        "warp_count": s.preload_warps,
                        "collective_threads": 32,
                    },
                )
            )
            op = dict(op, inputs=[*op["inputs"], "ready_a"])
        if name == "load.weight.packet" and op["attrs"]["packet"] == 0:
            op = make(
                "preload.select", ["ready_a", "weight", "iter"], op["outputs"], packet=0
            )
        result.append(op)
        if at_anchor:
            pending["inputs"].extend(op["outputs"])
            result.append(pending)
            issued = True
    return result


def lower_preload(s, i):
    op = i["op"]
    w = s.preload_warps
    elected = "threadIdx.x==" + str(32 * i.get("execution", {}).get("first_warp", 0))
    if op == "preload.init":
        return (
            f"__shared__ __align__(128) uint4 first_a[{w * 96}]; __shared__ uint64_t preload_bar;"
            f' if({elected}){{cute::initialize_barrier(preload_bar); asm volatile("fence.proxy.async.shared::cta;" ::: "memory");}}'
        )
    if op == "preload.expect":
        return (
            f"if({elected})cute::set_barrier_transaction_bytes(preload_bar,{w * 1536});"
        )
    if op == "preload.issue":
        return (
            f"if({elected}){{auto src=weight+packet_address<{s.tile_group},{s.packets}>(tile,first)*{s.warps * 96}; "
            f"cute::SM90_BULK_COPY_G2S::copy(src,&preload_bar,first_a,{w * 1536});}}"
        )
    if op == "preload.handoff":
        return "" if s.norm_ranks else "__syncthreads();"
    if op == "preload.wait":
        return f"if(warp<{w})cute::wait_barrier(preload_bar,0);"
    if op == "preload.select":
        return (
            f"packed_packet::Quartet {i['outputs'][0]}; if(iter==first && warp<{w}) {{auto p=first_a+warp*96+lane; "
            f"{i['outputs'][0]}={{p[0],p[32],p[64]}};}} else {i['outputs'][0]}="
            f"load_packet<{s.warps},{s.tile_group},{s.packets}>(weight,tile,iter,warp,lane);"
        )
    return None
