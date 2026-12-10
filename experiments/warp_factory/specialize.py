"""Compile VDCores compute streams into direct calls to the existing warp bodies.

The memory VM, dynamic slots, barriers and load/store warps keep their ordinary
semantics. Block IDs with identical programs share one emitted control path.
"""
import ctypes as C
import hashlib
import os
import tempfile
from itertools import groupby
from pathlib import Path
import re
import subprocess


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PARAMS = ("int sm_id, int tid, uint32_t &pc, uint32_t *count, bool &finish, "
          "void *smem, uint64_t *scratch, MInst *stores, M &m2c, S &c2m, uint64_t *events")
ARGS = "sm_id, tid, pc, count, finish, smem, scratch, stores, m2c, c2m, events"


def generate(program):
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
        if not row or row[-1][0] != "OP_TERMINATEC":
            raise ValueError("Each CTA requires a terminating compute stream")
        owners.append(classes.setdefault(tuple(seq), len(classes)))

    out = ["// Generated from the placed per-CTA instruction streams."]
    for (op, args), index in actions.items():
        if op == "OP_LOOPC":
            continue
        literals = ", ".join(str(x) for x in args)
        out += ["template<class M, class S>",
                f"__device__ __noinline__ void action_{index}({PARAMS}) {{",
                f"    constexpr CInst inst{{{op}, {{{literals}}}}};",
                f"    dae_compute_handler_{op}(sm_id, tid, pc, count, finish, inst, smem,",
                "                         scratch, stores, m2c, c2m, events);", "}"]

    by_id = list(actions)
    for seq, index in classes.items():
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
    end = 0
    for group, members in groupby(owners):
        end += sum(1 for _ in members)
        out.append(f"    if (sm_id < {end}) return program_{group}({ARGS});")
    out.append("}")
    return "\n".join(out) + "\n"


def build_library(output, program=None):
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
    generated = generate(program) if program is not None else None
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
