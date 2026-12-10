"""Compile VDCores compute streams into direct calls to the existing warp bodies.

The memory VM, dynamic slots, barriers and load/store warps keep their ordinary
semantics. Block IDs with identical programs share one emitted control path.
"""
import ctypes as C
import hashlib
import os
import tempfile
from itertools import groupby
from difflib import SequenceMatcher
from pathlib import Path
import re
import subprocess


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PARAMS = ("int sm_id, int tid, uint32_t &pc, uint32_t *count, bool &finish, "
          "void *smem, uint64_t *scratch, MInst *stores, M &m2c, S &c2m, uint64_t *events")
ARGS = "sm_id, tid, pc, count, finish, smem, scratch, stores, m2c, c2m, events"


def align(rows):
    """Common action sequence with a CTA predicate on each slot."""
    slots = []
    for row_id, row in enumerate(rows):
        opcodes = [a for a, _ in slots]
        merged = []
        for tag, a, b, c, d in SequenceMatcher(None, opcodes, row, autojunk=False).get_opcodes():
            if tag == "equal":
                merged.extend((action, ids | {row_id}) for action, ids in slots[a:b])
            else:
                merged.extend(slots[a:b])
                merged.extend((action, {row_id}) for action in row[c:d])
        slots = merged
    for i, row in enumerate(rows):
        if [a for a, ids in slots if i in ids] != list(row):
            raise ValueError("Merged sequence failed to reproduce a CTA's actions")
    return slots


def predicate(owners, size):
    terms = []
    for _, runs in groupby(enumerate(sorted(owners)), key=lambda item: item[1] - item[0]):
        values = [value for _, value in runs]
        lo, hi = values[0], values[-1]
        if lo == 0 and hi == size - 1:
            return ""
        if lo == hi:
            terms.append(f"sm_id == {lo}")
        elif lo == 0:
            terms.append(f"sm_id <= {hi}")
        elif hi == size - 1:
            terms.append(f"sm_id >= {lo}")
        else:
            terms.append(f"(sm_id >= {lo} && sm_id <= {hi})")
    return " || ".join(terms)


def merged_schedule(rows, actions):
    phases = [[], [], []]
    loop = None
    for row in rows:
        ends = [i for i, a in enumerate(row) if actions[a][0] == "OP_LOOPC"]
        if len(ends) != 1:
            raise ValueError("Merged lowering requires one common non-nested loop")
        stop = ends[0]
        trip, start, reg = actions[row[stop]][1]
        if start > stop or trip < 1 or reg >= 4 or loop not in (None, (trip, reg)):
            raise ValueError("Incompatible structured loop")
        loop = (trip, reg)
        for part, section in zip(phases, [row[:start], row[start:stop], row[stop+1:]]):
            part.append(section)

    result = []
    trip, reg = loop
    for i, phase in enumerate(phases):
        if i == 1:
            result += ["    const uint32_t loop_start = pc;", "    #pragma unroll 1", f"    for (count[{reg}] = 0; count[{reg}] < {trip}; ++count[{reg}]) {{"]
        # Collapse adjacent identical calls. This prevents 16 identical lm_head
        # calls from multiplying the instruction-cache footprint.
        for item, occurrences in groupby(align(phase)):
            action, owners = item
            pred = predicate(owners, len(rows))
            if pred:
                result.append(f"    if ({pred}) {{")
            repeat = sum(1 for _ in occurrences)
            if repeat > 1:
                result += ["    #pragma unroll 1", f"    for (int n = 0; n < {repeat}; ++n) {{"]
            result += ["        ++pc;", f"        action_{action}({ARGS});"]
            if repeat > 1:
                result.append("    }")
            if pred:
                result.append("    }")
        if i == 1:
            result += [f"        pc = count[{reg}] + 1 < {trip} ? loop_start : pc + 1;",
                       "        __sync_compute_group(128);", "    }", f"    count[{reg}] = 0;"]
    return result


def generate(program, merged=False):
    actions, classes, owners = {}, {}, []
    for row in program:
        seq = []
        for op, args in row:
            if not re.fullmatch(r"OP_[A-Za-z0-9_]+", op) or len(args) > 3:
                raise ValueError(f"Invalid instruction: {op}")
            if any(type(v) is not int or not 0 <= v <= 65535 for v in args):
                raise ValueError(f"Invalid operands for {op}")
            item = (op, tuple(args))
            seq.append(actions.setdefault(item, len(actions)))
        if not row or row[-1][0] != "OP_TERMINATEC" or any(op == "OP_TERMINATEC" for op, _ in row[:-1]):
            raise ValueError("Each CTA requires a terminating compute stream")
        owners.append(classes.setdefault(tuple(seq), len(classes)))

    call_style = "__forceinline__" if merged else "__noinline__"
    out = ["// Generated from the placed per-CTA instruction streams."]
    for (op, args), index in actions.items():
        if op == "OP_LOOPC":
            continue
        literals = ", ".join(str(x) for x in args)
        out += ["template<class M, class S>",
                f"__device__ {call_style} void action_{index}({PARAMS}) {{",
                f"    constexpr CInst inst{{{op}, {{{literals}}}}};",
                f"    dae_compute_handler_{op}(sm_id, tid, pc, count, finish, inst, smem,",
                "                         scratch, stores, m2c, c2m, events);", "}"]

    by_id = list(actions)
    for seq, index in (() if merged else classes.items()):
        out += ["template<class M, class S>",
                f"__device__ __forceinline__ void program_{index}({PARAMS}) {{"]
        targets = {by_id[x][1][1] for x in seq if by_id[x][0] == "OP_LOOPC"}
        for pc, action in enumerate(seq):
            if pc in targets:
                out.append(f"pc_{pc}:")
            op, args = by_id[action]
            if op == "OP_LOOPC":
                trip, target, reg = args
                if reg >= 4 or target > pc or trip < 1:
                    raise ValueError(f"Unsupported compute loop at {pc}")
                out += [f"    ++count[{reg}];", "    __sync_compute_group(128);",
                        f"    if (count[{reg}] < {trip}) goto pc_{target};",
                        f"    count[{reg}] = 0;"]
            else:
                # Some handlers read their post-increment PC or profile it.
                out += [f"    pc = {pc + 1};", f"    action_{action}({ARGS});"]
                if op == "OP_TERMINATEC":
                    out.append("    return;")
        out.append("}")
    out += ["template<class M, class S>",
            "__device__ __forceinline__ void run_compute_program(int sm_id, int tid, void *smem,",
            "    uint64_t *scratch, MInst *stores, M &m2c, S &c2m, uint64_t *events) {",
            "    uint32_t pc = 0, count[numComputeLoopCounters]{};", "    bool finish = false;"]
    if merged:
        sequences = list(classes)
        out.extend(merged_schedule([sequences[i] for i in owners], by_id))
        return "\n".join([*out, "}"]) + "\n"
    end = 0
    for group, members in groupby(owners):
        end += sum(1 for _ in members)
        out.append(f"    if (sm_id < {end}) return program_{group}({ARGS});")
    out.append("}")
    return "\n".join(out) + "\n"


def build_library(output, program=None, merged=False):
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    args = ["nvcc", "-O3", "-std=c++20", "-arch=sm_90a", "-use_fast_math", "-lineinfo",
            "-DNDEBUG", "-shared", "-Xcompiler=-fPIC", "-Xptxas=-v",
            f"-I{ROOT / 'include'}", f"-I{ROOT / 'include/dae'}", f"-I{ROOT / 'build/generated'}"]
    source = HERE / "bridge.cu"
    digest = hashlib.sha256(subprocess.check_output(["nvcc", "--version"]))
    digest.update(repr(args).encode())
    for path in [source, *sorted((ROOT / "include").rglob("*.cuh*")),
                 *sorted((ROOT / "build/generated/dae").glob("*.inc"))]:
        digest.update(path.read_bytes())
    generated = generate(program, merged) if program is not None else None
    if generated is not None:
        digest.update(generated.encode())
    output = output.with_name(f"{output.stem}-{digest.hexdigest()[:20]}.so")
    if output.exists():
        return output
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        if generated is not None:
            header = Path(tmp) / "compute.cuh"
            header.write_text(generated)
            args.append(f'-DDAE_COMPUTE_PROGRAM="{header}"')
        binary = Path(tmp) / "kernel.so"
        subprocess.run([*args, str(source), "-o", str(binary)], check=True)
        os.replace(binary, output)
    return output


class TimedKernel:
    def __init__(self, library):
        self.library = C.CDLL(str(library))
        self.kernel = self.library.measure_kernel
        self.kernel.argtypes = [C.c_int, C.c_int, *([C.c_void_p] * 6), C.POINTER(C.c_float)]
        self.kernel.restype = C.c_int
        self.milliseconds = None

    def __call__(self, blocks, smem, cinsts, minsts, tma, bars, profile, stream):
        ms = C.c_float()
        pointers = [t.data_ptr() for t in (cinsts, minsts, tma, bars, profile)]
        status = self.kernel(blocks, smem, *pointers, stream, C.byref(ms))
        if status:
            raise RuntimeError(f"CUDA error {status} measuring composed kernel")
        self.milliseconds = ms.value
        return 0
