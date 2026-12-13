"""Replicate the warp DAG across proposed positions with ordered recurrent updates.

Each lane of the verification window has independent transient operands. Only
the rows that mutate the same recurrent tile run serially. Rejected positions
in the append-only KV store are unreachable and overwritten before any read.
"""

import ctypes as C
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import torch

from .cuda import Args, compile_cuda, flow_version, substitute, virtual_actions
from .runtime import compile_graph

PROJECTIONS = {
    "mv2048": (2048, 1),
    "mv2048_stage": (2048, 1),
    "mv4096x2": (2048, 2),
    "mv4096_stage": (2048, 2),
    "mv8192x8": (1024, 8),
}


def code(width, names):
    # One tile per (row, position). Adjacent CTAs reuse immutable packets.
    # Use the same scalar order as the single-token kernels.
    src = "#include <cuda/atomic>\n" + virtual_actions()
    src += "\n" + Path(__file__).with_name("index.cuh").read_text().replace(
        "gridDim.x", f"(gridDim.x/{width})"
    )
    # Convert in-place state updates into functional outputs. Cache rows
    # beyond the first four use causal addressing and can stay in place.
    src = substitute(src, "*state = t;", "a.get<float4>(10)[i * 32 + lane] = t;")
    src = substitute(
        src,
        "ring[(p & 3) * 8192 + i] = a.get(0)[i];",
        """
        for(int z=0;z<4;z++)a.get(10)[z*8192+i]=z==(p&3)?a.get(0)[i]:ring[z*8192+i];""",
    )
    src = substitute(
        src,
        "history[p % 12 * 8192 + i] = a.get(1)[i];",
        """
        for(int j=0;j<12;j++)a.get(10)[j*8192+i]=j==p%12?a.get(1)[i]:history[j*8192+i];""",
    )
    src = substitute(
        src,
        "cache[p % 4 * 128 + tid] = B(x);",
        """
        for(int j=0;j<4;j++)a.get(10)[j*128+tid]=j==p%4?B(x):cache[j*128+tid];""",
    )
    src = substitute(
        src, "cache[(4 + p / 4) * 128 + tid]", "a.get(11)[(4 + p / 4) * 128 + tid]"
    )
    src += "\nstruct Window { Args values[" + str(width) + "]; };\n"
    src += f"#define WINDOW {width}\n" + Path(__file__).with_suffix(".cuh").read_text()
    for i, (name, serial, striped, share) in enumerate(names):
        src += f"__global__ void tile{i}(Window w){{\n"
        if name == "history":
            src += "history_run(w);"
        elif name == "up_mix" and share > 1:
            src += f"mix_run<{width // share}>(w);"
        elif share > 1:
            cols, split = PROJECTIONS[name]
            src += f"project_run<{cols},{split},{width // share}>(w);"
        elif serial:
            src += f"""#pragma unroll 1
                for(int j=0;j<{width};++j){{
                    Args a=w.values[j];a.k=blockIdx.x;
                    if(j)a.flags&=~3;
                    run_{name}(a);
                    __syncthreads();
                }}"""
        else:
            if striped:
                src += f"int j=blockIdx.x%{width},row=blockIdx.x/{width};"
            else:
                src += f"int n=gridDim.x/{width},j=blockIdx.x/n,row=blockIdx.x%n;"
            src += f"Args a=w.values[j];a.k=row;run_{name}(a);"
        src += "}\n"
        src += f'extern "C" const void* ptr{i}(){{return (void*)tile{i};}}\n'
    src += Path(__file__).with_name("launch.cuh").read_text()
    return src


@lru_cache(None)
def library(width, names):
    path = compile_cuda(code(width, names))
    mod = C.CDLL(str(path))
    mod.issue.argtypes = [
        C.c_void_p,
        C.c_int,
        C.c_int,
        C.c_int,
        C.c_int,
        C.POINTER(C.c_void_p),
        C.c_void_p,
        C.POINTER(C.c_int),
    ]
    result = {}
    for i, spec in enumerate(names):
        ptr = getattr(mod, f"ptr{i}")
        ptr.restype = C.c_void_p
        result[spec] = ptr()
    return mod, result


def fit_projection(rows, split, requested, resident, sms):
    """Keep a feasible CTA or repack whole row teams by measured residency."""
    if requested % split == 0 and resident(requested):
        return requested
    candidates = []
    for w in range(split, 33, split):
        capacity = resident(w) * sms
        if not capacity:
            continue
        per_cta = w // split
        blocks = (rows + per_cta - 1) // per_cta
        coverage = min(rows, capacity * per_cta)
        candidates.append((-coverage, blocks, blocks * per_cta - rows, w))
    if not candidates:
        raise ValueError("No resident row team for the compiled projection")
    return min(candidates)[-1]


@lru_cache(None)
def residency(mod, fn, threads):
    info = (C.c_int * 4)()
    rc = mod.issue(fn, 1, threads, 0, 0, None, None, info)
    if rc:
        raise RuntimeError(f"Window occupancy lookup failed {rc}")
    return tuple(info)


class Window:
    def __init__(
        self,
        m,
        width,
        policy,
        striped=True,
        share=None,
        states=None,
        *,
        layout=None,
        search=False,
    ):
        if width not in (1, 2, 3, 4, 6, 8):
            raise ValueError("Unsupported window")
        self.model = m
        self.width = width
        policy = {k: v for k, v in policy.items() if k != "flow"}
        if m.capacity > 2051 and not policy.get("index_lanes"):
            raise ValueError("Need live-key selection")
        calls = compile_graph(m, policy)[:-2]
        self.storage = []
        views = {}
        size = 0
        self.states = []
        for k, t in m.state.items():
            if k.endswith(".kv") or k in ("position", "history"):
                continue
            if k.endswith(".index_cache"):
                t = t[:4]
            self.states.append((t, size))
            size += t.nbytes
        self.rows = (
            states
            if states is not None
            else torch.empty(width + 1, size, device="cuda", dtype=torch.uint8)
        )
        if self.rows.size(0) <= width or self.rows.size(1) != size:
            raise ValueError("Invalid recurrent storage")
        prev = {}
        for t, offset in self.states:
            prev[t.data_ptr()] = self.rows[:, offset : offset + t.nbytes]
        self.positions = torch.zeros(width, 2, device="cuda", dtype=torch.int)
        self.order = torch.arange(width, device="cuda", dtype=torch.int)
        # Scratch aliases (notably low/coeff and PLE slices) follow the
        # original storage offsets rather than receiving private allocations.
        for k, t in m.buf.items():
            if k in m.weights or k in m.state or k == "trig":
                continue
            if t.data_ptr() in views:
                continue
            pitch = (t.numel() + 127) // 128 * 128
            dst = t.new_empty((width, pitch))[:, : t.numel()].view(width, *t.shape)
            self.storage.append(dst)
            if k == "index_work":
                dst.zero_()
            if k == "logits":
                self.logits = dst
            views[t.data_ptr()] = dst
        self.output = torch.empty(width, device="cuda", dtype=torch.long)

        def addr(t, j):
            base = t.untyped_storage().data_ptr()
            if base in views:
                return views[base][j].data_ptr() + t.data_ptr() - base
            if t is m.buf["position"]:
                return self.positions[j].data_ptr()
            return t.data_ptr()

        layout = layout or {}
        specs = []
        for c in calls:
            order = any(t.data_ptr() in prev for t in c.operands) and c.name not in (
                "group_scores",
                "index4",
                "index8",
                "index16",
                "index32",
            )
            if order and c.name not in ("conv", "delta", "ple_add", "pool"):
                raise ValueError(c.name)
            copies = (
                (share or {}).get(c.n, 1)
                if c.name
                in ("mv2048", "mv2048_stage", "mv4096x2", "mv4096_stage", "mv8192x8")
                else 1
            )
            name = c.name
            if name == "conv" and layout.get("gather"):
                name = "history"
            if name == "up_mix":
                copies = layout.get("mix", 1)
            if not 1 <= copies <= width or width % copies:
                raise ValueError("Incomplete register reuse group")
            specs.append((name, order, striped and not order, copies))
        variants = set(specs)
        if search:
            # Compile all register ownership choices together during search.
            for name, ordered, interleave, _ in specs:
                if name in ("up_mix", "mv4096x2", "mv4096_stage"):
                    for f in range(1, width + 1):
                        if not width % f:
                            variants.add((name, ordered, interleave, f))
                elif name in ("history", "conv"):
                    variants.update(
                        (op, ordered, interleave, 1) for op in ("history", "conv")
                    )
        mod, fn = library(width, tuple(sorted(variants)))
        launches = []
        sms = torch.cuda.get_device_properties(0).multi_processor_count
        self.resized = []
        for c, spec in zip(calls, specs, strict=True):
            grid, threads = c.grid, c.threads
            # A new register lifetime can invalidate even a legal scalar
            # CTA. Query the actual verifier function before capture.
            regs, _, _, active = residency(mod, fn[spec], threads)
            if not active:
                if spec[0] not in PROJECTIONS or not c.n:
                    raise ValueError(f"No resident CTA for {spec} at {threads} threads, {regs} registers")
                split = PROJECTIONS[spec[0]][1]
                def active_blocks(w, ptr=fn[spec]):
                    return residency(mod, ptr, w * 32)[-1]

                warps = fit_projection(c.n, split, threads // 32, active_blocks, sms)
                self.resized.append(dict(pc=c.first, rows=c.n, registers=regs, before=threads // 32, after=warps))
                grid = (c.n * split + warps - 1) // warps
                threads = 32 * warps
            data = (Args * width)()
            for j, a in enumerate(data):
                for k, t in enumerate(c.operands):
                    a.p[k] = addr(t, j)
                    if spec[1] and t.data_ptr() in prev:
                        a.p[k] = prev[t.data_ptr()][j].data_ptr()
                        a.p[10] = prev[t.data_ptr()][j + 1].data_ptr()
                        a.p[11] = t.data_ptr()
                a.n, a.s, a.flags = c.n, c.s, c.flags
            params = (C.c_void_p * 1)(C.addressof(data))
            launches.append(
                (
                    fn[spec],
                    grid * (1 if spec[1] and spec[0] != "history" else width // spec[3]),
                    threads,
                    c.flags & 1,
                    params,
                    data,
                )
            )

        def launch():
            for spec, (f, blocks, threads, pdl, params, _) in zip(specs, launches, strict=True):
                rc = mod.issue(
                    f, blocks, threads, 0, pdl, params, m.stream.cuda_stream, None
                )
                if rc:
                    raise RuntimeError(f"Window launch {spec} failed {rc} with {blocks} CTAs of {threads} threads")
            torch.argmax(self.logits, dim=1, out=self.output)

        m.reset([42])
        self.reset()
        self.positions[:, 0].copy_(self.order)
        m.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(m.stream):
            launch()
        m.stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=m.stream):
            launch()

    def reset(self):
        for t, offset in self.states:
            self.rows[0, offset : offset + t.nbytes].view(t.dtype).view_as(t).copy_(t)

    def finish(self):
        for t, offset in self.states:
            t.copy_(self.rows[0, offset : offset + t.nbytes].view(t.dtype).view_as(t))
        self.model.state["position"].fill_(self.model.pos)

    def verify(self, ids):
        p = self.model.pos
        if len(ids) != self.width or p + self.width > self.model.capacity:
            raise ValueError("Window outside cache")
        self.model.state["history"][p + 2 : p + 2 + self.width].copy_(
            torch.tensor(ids, dtype=torch.int)
        )
        torch.add(self.order, p, out=self.positions[:, 0])
        self.graph.replay()
        return self.output.tolist()

    def commit(self, tokens):
        n = len(tokens)
        p = self.model.pos
        if not 1 <= n <= self.width:
            raise ValueError("Invalid accepted length")
        self.rows[0].copy_(self.rows[n])
        self.model.state["history"][p + 3 : p + 3 + n].copy_(self.output[:n])
        self.model.pos += n


class Lookup:
    """Propose continuations of previously seen suffixes, with no model access."""

    def __init__(self, prompt, max_order=8, limit=4096, support=2, unigram=1):
        self.history = []
        self.max_order = max_order
        self.support = support
        self.unigram = unigram
        self.matches = defaultdict(Counter)
        self.extend(prompt[-limit:])

    def extend(self, ids):
        for x in ids:
            n = len(self.history)
            for k in range(1, min(n, self.max_order) + 1):
                self.matches[tuple(self.history[-k:])][x] += 1
            self.history.append(x)

    def propose(self, width, threshold=0):
        h = self.history
        draft = [h[-1]]
        while len(draft) < width:
            prefix = h[-self.max_order :] + draft[1:]
            chosen = None
            for k in range(min(self.max_order, len(prefix)), 0, -1):
                counts = self.matches.get(tuple(prefix[-k:]))
                if counts and (k > 1 or counts.total() >= self.unigram):
                    if chosen is None:
                        chosen = counts
                    if counts.total() >= self.support:
                        chosen = counts
                        break
            if chosen:
                x = max(chosen, key=chosen.get)
                if chosen[x] < threshold * chosen.total():
                    return draft
                draft.append(x)
            elif threshold:
                return draft
            else:
                draft.append(draft[-1])
        return draft


def accept(proposal, verified):
    if not proposal or len(proposal) != len(verified):
        raise ValueError("Invalid verification")
    accepted = 1
    while accepted < len(proposal) and proposal[accepted] == verified[accepted - 1]:
        accepted += 1
    return verified[:accepted]


def placements():
    """Use only verified layouts measured with the active emitter."""
    from .tune import read

    path = (
        Path(__file__).resolve().parents[1] / "results/inst-qwen4-layout-h100.json.gz"
    )
    if not path.is_file():
        return {}
    record = read(path)
    if record["backend"] != flow_version():
        return {}
    return {int(k): row["chosen"] for k, row in record["widths"].items()}


def window_plan(model, width, policy, placement, states=None, search=False):
    opts = {**policy, **placement.get("grid", {})}
    factor = placement.get("reuse", 4)
    factor = factor if factor and width % factor == 0 else width
    share = {n: factor for n in (12352, 9216, 1281, 640, 2048, 260, 248320)}
    if "split_share" in placement:
        share[2048] = placement["split_share"]
    win = Window(
        model, width, opts, share=share, states=states, layout=placement, search=search
    )
    win.placement = placement
    return win


def verifier(model, policy, widths, reuse=None, *, direct=False):
    """Build a small portfolio with shared rolling state and independent scratch."""
    result = {}
    states = None
    layouts = placements() if reuse is None else {}
    for w in sorted(set(widths), reverse=True):
        if w == 1 and direct:
            continue
        config = layouts.get(w, dict(reuse=4 if reuse is None else reuse))
        win = window_plan(model, w, policy, config, states)
        result[w] = win
        states = win.rows
    if direct:
        if not result:
            raise ValueError("Need a multi-position plan")
        # Install ordinary graphs after rebinding the rolling state. Their
        # input/output aliases row zero, so only the ten index headers
        # need a copy when crossing between scalar and parallel calls.
        root = result[max(result)]
        slots = {t.data_ptr(): offset for t, offset in root.states}
        for k, t in model.state.items():
            if t.data_ptr() in slots and not k.endswith(".index_cache"):
                off = slots[t.data_ptr()]
                model.state[k] = model.buf[k] = (
                    states[0, off : off + t.nbytes].view(t.dtype).view_as(t)
                )
        for w in result.values():
            w.states = [
                (t, offset)
                for t, offset in w.states
                if any(
                    v.data_ptr() == t.data_ptr()
                    for k, v in model.state.items()
                    if k.endswith(".index_cache")
                )
            ]
        result[1] = None
    return result


def options_for_window(policy):
    return {
        k: v
        for k, v in dict(
            policy[-1][1],
            index_lanes=4,
            index_tiles=1056,
            hist_tiles=64,
            direct_groups=8192,
        ).items()
        if k != "flow"
    }


def proposal(ids, first):
    support, confidence = (1, 0.7) if len(ids) < 2048 else (3, 0.85)
    return Lookup(ids[-4096:] + first, support=support, unigram=2), confidence


def decode(windows, lookup, count, confidence=0.7, stop=()):
    """Include drafting, verification, decision and state commit in the timer."""
    root = windows[max(windows)]
    model = root.model
    if count < 1 or model.pos + count > model.capacity:
        raise ValueError("Request exceeds KV allocation")
    result = []
    commits = []
    parallel = True
    while len(result) < count:
        room = model.capacity - model.pos
        draft = lookup.propose(min(room, root.width, count - len(result)), confidence)
        w = max((w for w in windows if w <= len(draft)), default=0)
        if w == 0:
            break
        window = windows[w]
        if window is None:
            if parallel:
                root.finish()
            tokens = model.run(1).tolist()
            parallel = False
        else:
            if not parallel:
                root.reset()
            verified = window.verify(draft[:w])
            tokens = accept(draft[:w], verified)
            if stop:
                tokens = tokens[
                    : next(
                        (i + 1 for i, t in enumerate(tokens) if t in stop), len(tokens)
                    )
                ]
            window.commit(tokens)
            parallel = True
        lookup.extend(tokens)
        result.extend(tokens)
        commits.append((w, len(tokens)))
        if tokens[-1] in stop:
            break
    if parallel:
        root.finish()
    if len(result) < count and not (result and result[-1] in stop):
        result.extend(model.run(count - len(result)).tolist())
    return result, commits
