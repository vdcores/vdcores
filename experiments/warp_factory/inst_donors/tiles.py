"""Bind FlashInfer's linear decode operands to the repeated instruction IR."""

from inst_component_sources import FLASHINFER
from inst_composition import place, scratch_bytes
from inst_tile_lower import emit_loop


def tile_program(macro, region, dim):
    x, y, z, t = (region[k] for k in "xyzt")
    size = z*t*dim*2
    values, ops = {}, []
    # The immutable prefix and the current append are disjoint slices of
    # each cache input. Only the former may be issued before the QKV wait.
    for key in ("k", "v"):
        values[key] = dict(space="global", dtype="bf16", immutable=True, external=True)
        values[key+".tile"] = dict(space="shared", dtype="bf16", bytes=size)
        ops.append(dict(op="copy.global.shared", inputs=[key], outputs=[key+".tile"],
                        effect="copy", implementations=["sync", "async", "bulk"],
                        source=FLASHINFER+"attention/decode.cuh#L565-L597"))
    if not macro["attrs"].get("fused_rope"):
        for key in ("k", "v"):
            values[key+".new"] = dict(space="global", dtype="bf16", external=True)
            values[key+".append"] = dict(space="shared", dtype="bf16")
        ops.append(dict(op="load.append", inputs=["k.new", "v.new"], outputs=["k.append", "v.append"],
                        predicate="append"))
    # Bind the actual computational order chosen by the SSA cover.
    formals = {"rope_kv": (["joined", "cos", "sin"], ["k.append", "v.append"]),
               "attn_qk": (["q", "k.tile", "k.append"], ["score"]),
               "attn_online": (["score"], ["prob"]),
               "attn_pv": (["prob", "v.tile", "v.append"], ["partial"])}
    for inst in macro["insts"]:
        if inst["op"] not in formals:
            continue
        inputs, outputs = formals[inst["op"]]
        for key in inputs:
            values.setdefault(key, dict(space="register", dtype="bf16", external=True))
        for key in outputs:
            values[key] = dict(space="shared" if key.endswith(".append") else "register", dtype="bf16" if key.endswith(".append") else "fp32")
        action = dict(op=inst["op"], inputs=inputs, outputs=outputs)
        if inst["op"] == "rope_kv":
            action["predicate"] = "append"
        ops.append(action)
    return dict(values=values, instructions=ops, compute_warps=x*y*z//32,
                widths=[x*h*z//32 for h in range(1,5) if 4%h==0 and x*h*z%32==0],
                slot_bytes=max(2*size, 4*z*y*(dim+2)))


def bind_tiles(macro, regions, dim):
    programs = []
    for r in regions:
        loop = tile_program(macro, r, dim)
        slots = r.get("stages", 1)
        default = dict(slots=slots, producer_warps=0, copy="async" if slots > 1 else "sync")
        plan = place(loop, r.get("placement", default))
        # A movable prefix is disjoint from the row written by the rotary
        # instructions. Expose both legal placements to the common planner.
        active = "local" if macro["attrs"]["fused_rope"] else "publish"
        if plan["choice"].get("cut", "local") != active:
            raise ValueError("The scan placement and rotary cut disagree")
        frontiers = dict(cuts=["local", "publish"],
                         issues=["early", "late", "after_setup"] if macro["attrs"].get("acquire")
                         else ["early", "after_setup"])
        programs.append(dict(loop=loop, plan=plan, frontiers=frontiers))
    if len({p["plan"]["threads"] for p in programs}) != 1:
        raise ValueError("Kernel-dispatched regions must use the same physical block")
    macro["tile_loops"] = programs


def lower_tiles(program, dim, stride, acquire, profile):
    loop, plan = program["loop"], program["plan"]

    def address(key, pointer):
        return lambda i, s: (f"{pointer}+a.base+size_t({i})*{dim}", f"sm[{s}].kv.{key}",
                             f"min(int(A::tile),pos-({i}))*{2*dim}", 2*dim)

    def arithmetic(inst, sm):
        return {"load.append": f"""for(int j=a.tid;j<{dim};j+={plan['compute_warps']*32}) {{
                    auto dst=(pos-first)*{dim}+j;
                    auto src=a.base+size_t(pos)*{dim}+j;
                    {sm}.kv.k[dst]=p1[src]; {sm}.kv.v[dst]=p2[src];
                }}""",
                "rope_kv": f"a.rope_kv({sm},p0,p1,p2,p5,p6,first);",
                "attn_qk": f"a.qk({sm});", "attn_online": "a.online(first);",
                "attn_pv": f"a.pv({sm});"}[inst["op"]]

    published = any(i["op"] == "load.append" for i in plan["insts"])
    k, v, out = ("p1", "p2", 3) if published else ("p3", "p4", 7)
    lines = emit_loop(loop, plan, bindings={"k.tile": address("k", k), "v.tile": address("v", v)},
                      arithmetic=arithmetic, start="part*A::tile", end="(pos+1)", stride=stride,
                      setup=["a.load_q(p0);" if published else "a.rope_q(p0,p1,p2);"], acquire=acquire, profile=profile,
                      predicates={"append": "first+A::tile>pos"})
    if plan["choice"]["producer_warps"]:
        lines.append(f"if(wf_tid>={plan['compute_warps']*32}) return;")
    return lines + ["a.merge_z(sm[0]);", f"if(!a.z) a.publish(p{out},p{out+1});"]


def bind_pointwise(macro, batch, schedule):
    """Expose a vector SSA island to the same placer, retaining its direct path."""
    attrs = macro["attrs"]
    if (attrs.get("acquire") or macro.get("early_loads") or attrs.get("publish_tokens")
            or attrs.get("await_tokens") or attrs.get("await_sources") or not macro["outputs"]):
        return
    # A warp consumes 32 eight-element vectors. Use an SM-sized grid for
    # repeated tiles. The ordinary one-pass implementation stays available.
    n = batch * attrs["width"]
    blocks = 132
    if n <= 256*blocks or n % 8:
        return
    ops, values = [], {}
    for j, name in enumerate(macro["inputs"]):
        src, dst = f"$input.{j}", f"$tile.{j}"
        values[src] = dict(space="global", dtype="bf16", immutable=True, external=True)
        values[dst] = dict(space="shared", dtype="bf16", bytes=512)
        ops.append(dict(op="copy.global.shared", effect="copy", inputs=[src], outputs=[dst],
                        implementations=["sync", "async", "bulk"]))
        ops.append(dict(op="load.fragment", inputs=[dst], outputs=[name], index=j))
    ops += [dict(op=i["op"], inputs=i["inputs"], outputs=i["outputs"]) for i in macro["insts"]]
    for op in ops:
        for name in op["outputs"]:
            values.setdefault(name, dict(space="register", dtype="bf16"))
    for j, name in enumerate(macro["outputs"]):
        ops.append(dict(op="store.fragment", inputs=[name], outputs=[], index=j+len(macro["inputs"])))
    loop = dict(values=values, instructions=ops, compute_warps=1, slot_bytes=512*len(macro["inputs"]))
    key = f"tile-{macro['id']}"
    macro["tile_site"] = dict(loop=loop, key=key, blocks=blocks, elements=n, tiles_per_cta=n/(256*blocks))
    if key in schedule:
        if schedule[key].get("cut", "local") != "local" or schedule[key].get("issue", "early") != "early":
            raise ValueError("This vector region has no external prefetch frontier")
        macro["tile_loops"] = [dict(loop=loop, plan=place(loop, schedule[key]))]


def lower_pointwise(macro):
    site = macro["tile_site"]
    program, = macro["tile_loops"]
    plan = program["plan"]
    blocks, n = site["blocks"], site["elements"]
    slots = plan["choice"]["slots"]
    names = {v: f"r{j}" for j, v in enumerate(site["loop"]["values"])}
    bindings = {}
    for j in range(len(macro["inputs"])):
        bindings[f"$tile.{j}"] = lambda i, s, j=j: (
            f"p{j}+({i})", f"sm[{s}][{j}]", f"2*min(256,{n}-({i}))", 0)

    def arithmetic(op, sm):
        kind = op["op"]
        inputs = [names[v] for v in op["inputs"]]
        if kind == "store.fragment":
            return f"if(first+8*wf_tid<{n}) {inputs[0]}.store(p{op['index']}+first+8*wf_tid);"
        dst = names[op["outputs"][0]]
        declare = f"flashinfer::vec_t<BF,8> {dst};"
        if kind == "load.fragment":
            return f"{declare} {dst}.load({sm}[{op['index']}]+8*wf_tid);"
        if kind not in ("silu", "mul", "residual_add"):
            raise ValueError("Unsupported vector instruction")
        args = ",".join(f"{src}[j]" for src in inputs)
        return f"{declare}\n#pragma unroll\nfor(int j=0;j<8;++j) {dst}[j]=wf_inst::{kind}({args});"

    code = [f"__shared__ __align__(16) BF sm[{slots}][{len(bindings)}][256];"]
    if scratch_bytes(macro):
        code = [f"extern __shared__ __align__(16) BF sm[][{len(bindings)}][256];"]
    code += emit_loop(site["loop"], plan, bindings=bindings, arithmetic=arithmetic,
                      start="blockIdx.x*256", end=str(n), stride=blocks*256)
    return f"dim3({blocks})", f"dim3({plan['threads']})", code
