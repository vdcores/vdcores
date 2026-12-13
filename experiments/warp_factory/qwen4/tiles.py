"""Physical read sets for connecting ready slices without a grid rendezvous."""

from dataclasses import dataclass
from math import ceil


@dataclass(frozen=True)
class Access:
    # Intersecting reader tiles share a counter. Producers need never wait.
    predicate: str
    index: str
    count: int
    fanin: int
    lanes: int
    run: str


def accesses(calls, width=32):
    """Each row represents one affine family of consumption sets."""
    if len(calls) != 2:
        return ()
    a, b = calls
    rows = a.threads // 32

    def consumer(pred, index, count, fanin, lanes, run=None):
        return Access(pred, index, count, fanin, lanes, run or f"run_{b.name}(a1);")

    if a.name in ("scores", "scores_pack") and b.name == "softmax":
        return (consumer("job<a0.n", "job%16", 16, a.n // 16, b.threads),)
    if a.name == "delta" and b.name in ("gate_stage", "gated_norm"):
        return (consumer("true", f"job/{128 // rows}", 32, 128 // rows, 32),)
    if a.name.startswith("gu") and b.name == "quant" and b.s == 1:
        period = 1 + rows // 4
        block = f"(job-1-job/{period})" if a.flags & 8 else "job"
        return (
            consumer(
                f"job%{period}!=0" if a.flags & 8 else "true", f"({block}/64*4+{block}%32/8)", 32, 16, 32
            ),
        )
    if a.name.startswith(("dn", "early_dn")) and b.name == "combine":
        if width not in (32, 64, 128, 256):
            raise ValueError("Invalid output tile")
        return (consumer("true", f"(job%128)/{width // 16}", 2048 // width, 8 * width // 16, width),)
    if a.name not in ("mv2048_stage", "mv2048") or 64 % rows:
        return ()
    if b.name == "conv" and a.n == 12352:
        return (
            consumer(f"job<{8192 // rows}", f"job/{128 // rows}", 64, 128 // rows, 32),
            consumer(f"job>={12288 // rows}", "64", 1, 64 // rows, 32),
        )
    if b.name == "pool" and a.n == 640:
        return (consumer("true", f"job/{128 // rows}", 5, 128 // rows, 128),)
    if b.name == "rope" and a.n == 9216:
        return (
            consumer(
                f"job<{8192 // rows} && job%{512 // rows}<{256 // rows}",
                f"job/{512 // rows}",
                16,
                256 // rows,
                256,
            ),
            consumer(f"job>={8192 // rows}", f"16+job/{256 // rows}%2", 2, 512 // rows, 256),
        )
    if b.name == "dispatch" and a.n == 1281:
        # The quantizer depends only on the earlier activation, not on the
        # projection. A route consumes the first 257 scores. Shared gates
        # consume the other 1024 scores. One row tile may publish to both.
        return (
            consumer(f"job<{ceil(257 / rows)}", "0", 1, ceil(257 / rows), 32),
            consumer(
                f"job>={257 // rows}",
                "5",
                1,
                a.grid - 257 // rows,
                128,
                "for(int k=5;k<=8;++k){a1.k=k;run_dispatch(a1);}",
            ),
            consumer(
                "job<16",
                "job",
                16,
                1,
                32,
                "a1.p[0]=a1.p[3];a1.p[1]=a1.p[4];a1.p[2]=a1.p[5];a1.n=16;quant_impl(a1,job);",
            ),
        )
    return ()


def emit_tiles(calls, phases, conf, hint):
    a, b = phases
    reads = accesses(calls, conf.get("width", 32))
    if not reads or b.quantum or a.fragment or b.fragment:
        raise ValueError("No matching tile read sets")
    reads = tuple(
        Access(
            r.predicate,
            r.index,
            r.count,
            r.fanin,
            r.lanes,
            r.run.replace("run_" + calls[1].name + "(", "run_" + b.name + "("),
        )
        for r in reads
    )
    threads = max(a.threads, max(r.lanes for r in reads))
    lines = [
        "__global__ void ENTRY(Args a0,Args b0,unsigned *sync){",
        f"a0.flags={a.flags & ~2}|({a.threads}<<8);",
        hint,
    ]
    if b.flags & 2:
        lines.append("cudaTriggerProgrammaticLaunchCompletion();")
    q = a.quantum
    if q:
        lines.extend(
            [
                f"constexpr int stripes={a.stripes},jobs={a.grid},quantum={q};",
                "int laneq=blockIdx.x%stripes, workers=(gridDim.x+stripes-1-laneq)/stripes;",
                "int chunks=((jobs+quantum-1)/quantum+stripes-1-laneq)/stripes;",
                "while(true){int t=claim(sync+laneq,chunks,workers); if(t>=chunks)break;",
                "int begin=(t*stripes+laneq)*quantum;",
                "for(int job=begin;job<min(begin+quantum,jobs);++job){",
            ]
        )
    else:
        lines.append("int job=blockIdx.x;")
    lines.append(f"a0.k=job;if(tid<{a.threads})run_{a.name}(a0);")
    offset = 32
    for r in reads:
        lines.append(f"if({r.predicate}){{int id={r.index};")
        # The offset is private to this affine set. Even nonzero tile
        # origins have a unique counter in the workspace.
        if r.fanin > 1:
            lines.append(f"if(publish_tile(sync+{offset}+id,{r.fanin})){{")
        lines.append(
            f"if(tid<{r.lanes}){{Args a1=b0;a1.k=id;a1.flags={b.flags & ~3}|({r.lanes}<<8);{r.run}}}"
        )
        if r.fanin > 1:
            lines.append("}")
        lines.append("}")
        offset += r.count + 64
    if offset > 512:
        raise ValueError("Too many tile counters")
    if q:
        lines.append("__syncthreads();}}")
    lines.append("}")
    return "\n".join(lines), threads
