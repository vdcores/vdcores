"""Emit CUDA from an instruction mapping. Arithmetic is supplied by the binding.

Every operation returns a lane fragment. Changing an owner never changes the
arithmetic. Collective instructions occupy an aligned set of consecutive warps.
"""

import itertools
from dataclasses import dataclass, field, replace

from inst_mapping import Instruction, compile_mapping


@dataclass
class Program:
    ports: list
    blocks: int
    preamble: str = ""
    repeat: str = "it<1"
    steps: int = 1
    last: str = "true"
    graph: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    extent: tuple = ()
    specialize: object = None
    geometry: tuple = ()
    frontiers: tuple = ()
    rescale: bool = False
    retile: object = None
    tiles: dict = field(default_factory=dict)
    entry: str = ""

    def add(
        self,
        name,
        args,
        dtype,
        count,
        code,
        *,
        init="",
        acquire=False,
        width=1,
        cadence="each",
        grid_after=(),
        after=(),
        blocks=None,
    ):
        size = count * {"float": 4, "BF": 2}[dtype]
        self.graph.append(
            Instruction(
                tuple(args),
                size,
                width=width,
                acquire=acquire,
                cadence=cadence,
                after=tuple(after),
                grid_after=tuple(grid_after),
            )
        )
        self.actions.append(
            {"op": name, "dtype": dtype, "count": count, "code": code, "init": init, "blocks": blocks}
        )
        return len(self.graph) - 1


def emit(program, mapping, stage):
    plan = mapping["macros"][stage]
    # A grid dependency can change the tile index space. A scalar grid
    # has one iteration per CTA and may itself be repartitioned freely.
    extents = {program.actions[i]["blocks"] for i, _ in plan["ops"]}
    if len(extents) != 1:
        raise ValueError("Mismatched tile spaces need an explicit grid transfer")
    (blocks,) = extents
    if blocks is not None:
        program = replace(program, blocks=blocks, repeat="it<1", steps=1, last="true")
    if "ctas" in plan:
        from inst_distributed import emit as distributed

        return distributed(program, mapping, stage)
    args = ", ".join(f"{kind} p{i}" for i, kind in enumerate(program.ports))
    if mapping["stride"]:
        args += ", char* spill"
    shared = plan["shared_bytes"]
    dynamic = shared if shared > 48 * 1024 else 0
    lines = [
        f"__global__ void __launch_bounds__({plan['threads']}) KERNEL({args}) {{",
        "const int warp=threadIdx.x/32, lane=threadIdx.x%32;",
        program.preamble,
    ]
    if dynamic:
        lines.append("extern __shared__ __align__(16) char sm[];")
    elif shared:
        lines.append(f"__shared__ __align__(16) char sm[{shared}];")
    here = dict(plan["ops"])
    used = set(here)
    for i in here:
        used.update(program.graph[i].inputs)
    for i in sorted(used):
        op, action = program.graph[i], program.actions[i]
        if op.size:
            lines.append(f"struct alignas(4) V{i} {{ {action['dtype']} v[{action['count']}]; }};")
    # Compile the entire sequence owned by a warp as one lexical region.
    # Otherwise independent fragments live simultaneously in the register
    # allocator across many separate if(warp==...) blocks. Split ranges at
    # collective endpoints only. Each region reaches the same counted barriers.
    ends = {0, plan["threads"] // 32}
    for i, w in plan["ops"]:
        ends.update((w, w + program.graph[i].width))
    ends = sorted(ends)
    barrier = f'asm volatile("barrier.sync 1,{plan["threads"]};":::"memory");'
    completions = {src for node in program.graph for src in (*node.after, *node.grid_after)}
    for lo, hi in itertools.pairwise(ends):
        lines.append(f"if(warp>={lo} && warp<{hi}) {{")
        owned = {i for i, w in plan["ops"] if w <= lo < w + program.graph[i].width}
        for i in sorted(owned):
            if program.graph[i].cadence == "first" and program.graph[i].size:
                lines.append(f"V{i} r{i};")
            init = program.actions[i]["init"]
            if init:
                lines.append(init.replace("STATE", f"state{i}"))
        lines.append(f"for(int it=0; {program.repeat}; ++it) {{")
        if mapping["stride"]:
            lines.append(
                f"[[maybe_unused]] char* tile=spill+(size_t(it)*gridDim.x+blockIdx.x)*{mapping['stride']};"
            )
        for pos, (i, w) in enumerate(plan["ops"]):
            if plan["acquire"] and pos == plan["wait"]:
                lines.append("if(!it) cudaGridDependencySynchronize();")
            if pos in plan["sync"]:
                guard = {"each": "", "first": "if(!it)", "last": f"if({program.last})"}
                lines.append(guard[plan["sync_when"][pos]] + barrier)
            if i not in owned:
                continue
            op, action = program.graph[i], program.actions[i]
            if op.size and op.cadence != "first":
                lines.append(f"V{i} r{i};")
            if op.cadence == "first":
                lines.append("if(!it)")
            elif op.cadence == "last":
                lines.append(f"if({program.last})")
            lines.append(f"{{ [[maybe_unused]] int rank=threadIdx.x-{w * 32};")
            code = action["code"].replace("RESULT", f"r{i}").replace("STATE", f"state{i}")
            for j, src in enumerate(op.inputs):
                var = f"r{src}"
                if src not in here or here[src] != w:
                    buf, off = ("sm", plan["shared"][src]) if src in here else ("tile", mapping["spill"][src])
                    if src not in here and program.graph[src].cadence == "first":
                        buf = f"spill+blockIdx.x*size_t({mapping['stride']})"
                    var = f"a{j}"
                    lines.append(f"V{src} {var}=reinterpret_cast<V{src}*>({buf}+{off})[rank];")
                code = code.replace(f"ARG{j}_", var)
            if op.after:
                lines.append("__syncwarp();")
            lines.append(code)
            if i in completions and op.size:
                # Make even a pure, otherwise dead result observable before
                # its completion token is published.
                lines.append(
                    f"for(int n=0;n<{op.size // 4};++n) "
                    f'asm volatile(""::"r"(reinterpret_cast<unsigned*>(&r{i})[n]):"memory");'
                )
            for buf, slots in [("sm", plan["shared"]), ("tile", mapping["spill"])]:
                if i in slots:
                    lines.append(f"reinterpret_cast<V{i}*>({buf}+{slots[i]})[rank]=r{i};")
            lines.append("}")
        if plan["reuse"] and program.steps > 1:
            lines.append(barrier)
        lines.append("}}")
    if plan["acquire"]:
        # Even idle blocks and independent launches must discharge the incoming edge.
        if plan["wait"] == len(plan["ops"]):
            lines.append("cudaGridDependencySynchronize();")
        else:
            lines.append(f"{{int it=0; if(!({program.repeat})) cudaGridDependencySynchronize();}}")
    if program.entry:
        lines.insert(1, program.entry)
    if plan["trigger"]:
        lines.insert(1, "cudaTriggerProgrammaticLaunchCompletion();")
    lines.append("}")
    if dynamic:
        lines.append(
            f'extern "C" int prepare_KERNEL() {{return cudaFuncSetAttribute(KERNEL,cudaFuncAttributeMaxDynamicSharedMemorySize,{dynamic});}}'
        )
    n = len(program.ports) + bool(mapping["stride"])
    lines += [
        'extern "C" int LAUNCH(void** ptr,cudaStream_t stream) {',
        f"void* args[{n}]; for(int j=0;j<{n};++j) args[j]=ptr+j;",
        "cudaLaunchConfig_t cfg{};",
        f"cfg.gridDim=dim3({program.blocks}); cfg.blockDim=dim3({plan['threads']});",
        f"cfg.stream=stream; cfg.dynamicSmemBytes={dynamic};",
    ]
    if plan["acquire"]:
        lines += [
            "cudaLaunchAttribute attr{}; attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;",
            "attr.val.programmaticStreamSerializationAllowed=1; cfg.attrs=&attr; cfg.numAttrs=1;",
        ]
    return "\n".join(lines + ["return cudaLaunchKernelExC(&cfg,(const void*)KERNEL,args);", "}"]) + "\n"


def stages(program, schedule, ports, scratch, *, acquire=False, trigger=False):
    if "tiles" in schedule:
        if not program.retile:
            raise ValueError("This binding does not support tile variants")
        program = program.retile(program, schedule["tiles"])
    plan = compile_mapping(program.graph, schedule, acquire=acquire, trigger=trigger)
    size = plan["stride"] * max(
        [program.blocks * program.steps] + [a["blocks"] or 0 for a in program.actions]
    )
    codes = None
    if "execution" not in schedule and any(a["code"] is None for a in program.actions):
        raise ValueError("This lane geometry requires a vectorized execution plan")
    if "execution" in schedule:
        if not program.tiles and any("ctas" in g for g in plan["macros"]):
            raise ValueError("A distributed mapping requires lane bodies")
        if program.specialize is None:
            raise ValueError("No specialized implementation for this binding")
        codes = program.specialize(program, plan, schedule["execution"])
    if program.tiles and "execution" in schedule and plan["stride"]:
        # The scan publishes external states. Only the new tile domains spill.
        if any(program.actions[i]["blocks"] is None for i in plan["spill"]):
            raise ValueError("Scan spills require a lane binding")
        size = plan["stride"] * max(program.actions[i]["blocks"] for i in plan["spill"])
    if size:
        ports = [*ports, scratch]
    result = []
    for j, group in enumerate(plan["macros"]):
        # Keep provenance only on the result, for inspecting the lowered code.
        actions = [
            {
                "op": program.actions[i]["op"],
                "pc": i,
                "warp": w,
                "width": program.graph[i].width,
                "operands": list(program.graph[i].inputs),
            }
            for i, w in group["ops"]
        ]
        attrs = {
            "acquire": group["acquire"],
            "trigger": group["trigger"],
            "threads": group["threads"],
            "shared_bytes": group["shared_bytes"],
            "phase": j,
        }
        if codes is None and group["shared_bytes"] > 48 * 1024:
            group["dynamic_bytes"] = group["shared_bytes"]
        if "ctas" in group:
            attrs["fabric"] = group["fabric"]
            attrs["cta_ranks"] = group["ranks"]
            for action in actions:
                action["cta"] = group["ctas"][action["pc"]]
        result.append(
            {
                "kind": "fragment",
                "attrs": attrs,
                "insts": actions,
                "ports": ports,
                "inputs": [],
                "outputs": [],
                "incoming": [],
                "code": codes[j] if codes is not None else emit(program, plan, j),
            }
        )
    return result, size, plan


def vector_program(ir):
    """Decompose lane-wise BF16 expressions without consulting a macro cover."""
    from inst_dependencies import dependencies
    from inst_ir import validate

    validate(ir)
    values = ir["values"]
    if not values or any(
        v["dtype"] != "bf16"
        or len(v["shape"]) != 2
        or "alias_of" in v
        or v["role"] not in ("input", "weight", "temp")
        or any(type(d) is not int or d <= 0 for d in v["shape"])
        for v in values.values()
    ):
        raise ValueError("Expected dense, unaliased BF16 matrices")
    shapes = {tuple(v["shape"]) for v in values.values()}
    rows, cols = next(iter(shapes))
    n = rows * cols
    if n % 8 or len(shapes) != 1:
        raise ValueError("Expected full BF16 vectors of equal extents")
    sources = [name for name, v in values.items() if v["role"] in ("weight", "input")]
    outputs = list(ir["outputs"].values())
    p = Program(["BF*"] * (len(sources) + len(outputs)), (n + 255) // 256, "int base=blockIdx.x*256+lane*8;")
    defs, operations = {}, []
    for j, key in enumerate(sources):
        defs[key] = p.add(
            "read", [], "BF", 8, f"for(int j=0;j<8;j++) RESULT.v[j]=base<{n}?p{j}[base+j]:BF(0.f);"
        )
    for op in ir["instructions"]:
        kind = op["op"]
        if kind not in ("silu", "mul", "residual_add"):
            raise ValueError("No lane binding for this instruction")
        if len(op["inputs"]) != (1 if kind == "silu" else 2) or len(op["outputs"]) != 1:
            raise ValueError("Invalid vector instruction arity")
        inputs = [defs[x] for x in op["inputs"]]
        args = ",".join(f"ARG{j}_.v[k]" for j in range(len(inputs)))
        (dst,) = op["outputs"]
        defs[dst] = p.add(kind, inputs, "BF", 8, f"for(int k=0;k<8;k++) RESULT.v[k]=wf_inst::{kind}({args});")
        operations.append(defs[dst])
    for edge in dependencies(ir):
        if edge["explicit"]:
            src, dst = (operations[edge[k]] for k in ("producer", "consumer"))
            key = "grid_after" if edge["mapping"] == "whole_grid" else "after"
            p.graph[dst] = replace(p.graph[dst], **{key: (*getattr(p.graph[dst], key), src)})
    for j, key in enumerate(outputs):
        p.add(
            "write",
            [defs[key]],
            "BF",
            0,
            f"if(base<{n}) for(int k=0;k<8;k++) p{j + len(sources)}[base+k]=ARG0_.v[k];",
        )
    return p, sources + outputs


def vector_plan(ir, schedule):
    """Compile before any macro cover. Source names are used only for operand binding."""
    import hashlib
    import json

    from inst_ir import value

    program, ports = vector_program(ir)
    scratch = "$spill"
    if scratch in ir["values"]:
        raise ValueError("Reserved spill buffer name")
    groups, size, plan = stages(program, schedule, ports, scratch)
    values = dict(ir["values"])
    if size:
        values[scratch] = value([size // 4], "i32")
    for i, m in enumerate(groups):
        m.update(
            id=i,
            state_inputs=m["ports"],
            incoming=[{"source": i - 1, "transport": schedule["links"][i - 1]}] if i else [],
        )
    return {
        "version": 1,
        "values": values,
        "outputs": ir["outputs"],
        "macros": groups,
        "model": ir.get("model", {}),
        "batch": ir["batch"],
        "context": ir["context"],
        "instruction_count": len(program.graph),
        "program_sha256": hashlib.sha256(json.dumps(ir, sort_keys=True).encode()).hexdigest(),
        "mapping": plan,
        "schedule": schedule,
    }
