"""Lower a feedback edge between two decode steps, including teacher forcing."""

from dataclasses import dataclass, replace

from inst_sm import prefetch

from . import adaptive, greedy, joint
from .runtime import Decoder as SingleDecoder


def code(p):
    """Return entries replacing the first step's final call and the next embedding."""
    if p.repeat == 1:
        return ()
    if p.join == "graph":
        return ()
    start = greedy.header()
    if p.join == "pdl":
        if p.retire:
            old = joint.retirement(248320, p)
            start_entry = old.replace(
                "void ENTRY(Args a){",
                "void ENTRY(Args a){ cudaTriggerProgrammaticLaunchCompletion();",
            )
        else:
            start_entry = (
                start
                + """
__global__ void ENTRY(Args a){
    cudaTriggerProgrammaticLaunchCompletion();
    greedy::commit<true>(a);
}
"""
            )
        merged = "cudaGridDependencySynchronize();"
        value = "int pos=*a.get<int>(1), tok=history[pos+2];"
        finish = ""
    else:
        # The exact-score reduction publishes a stable per-step key.
        # All CTAs see the same next input. No CTA changes position or
        # publishes history until the last reader has completed.
        merged = ""
        value = """
        int pos=*a.get<int>(1)+1;
        auto state=a.get<greedy::State>(8);
        int tok=pos<a.get<int>(1)[1] ? history[pos+2] : int(~unsigned(max(state->best,state->result)));
        """
        finish = """
        static_assert(sizeof(greedy::State)<=124);
        if(last_arrival(a.get<unsigned>(8)+31) && !tid){
            L prediction=~unsigned(max(state->best,state->result));
            *a.get<L>(9)=prediction;
            if(pos>=a.get<int>(1)[1]) history[pos+2]=int(prediction);
            *a.get<int>(1)=pos;
        }
        """
    hint = ""
    if p.ahead:
        hint = prefetch(
            "a.get(10)",
            p.ahead << 20,
            16384,
            0,
            route=p.route,
            block="blockIdx.x",
            blocks="gridDim.x",
        )
    # Independent fragments of the feedback edge. The range of hashes
    # and the range of broadcast stores can be assigned different warps.
    gather = """
        if(i<2048){
            int head=i/128;
            auto meta=a.get<L>(4);
            int prev=history[pos+1], prev2=prev==248044 ? 248044 : history[pos];
            L h=(tok*meta[0])^(prev*meta[1]);
            if(head>=8)h^=prev2*meta[2];
            L id=h%meta[3+head]+meta[19+head];
            auto table=a.get<__nv_fp8_e4m3>(5);
            a.get(7)[i]=B(float(table[id*128+i%128])*float(*a.get(6)));
        }
    """
    broadcast = f"""
        if(i<{8192 // p.broadcast_rows}){{
            B e=a.get(2)[tok*2048+i%2048];
#pragma unroll
            for(int j=0;j<{p.broadcast_rows};++j) a.get(3)[i+j*{8192 // p.broadcast_rows}]=e;
        }}
    """
    if p.disjoint:
        body = f"if(i<2048){{ {gather} }} else {{ i-=2048; {broadcast} }}"
    else:
        body = broadcast + gather
    entry = (
        start
        + f"""
__global__ void ENTRY(Args a){{
    {hint}
    {merged}
    auto history=a.get<int>(0);
    {value}
    int i=blockIdx.x*blockDim.x+tid;
    {body}
    {finish}
}}
"""
    )
    return (start_entry, entry) if p.join == "pdl" else (entry,)


def chain(c, calls, p):
    """Link steps inside one captured graph. The tail of the last step stays intact."""
    if p.join == "graph":
        return calls * p.repeat
    first, last = calls[0], calls[-1]
    if (first.first, first.end) != (0, 3) or first.flags or last.flags or not p.advance:
        raise ValueError("No serial feedback interface")
    src = code(p)
    stem = [*first.operands[:8], c.scratch[1], c.operands[2]]
    if len(stem) != 10:
        raise ValueError("Changed feedback operands")
    if p.ahead:
        op = c.model.actions["instructions"][p.ahead_pc]
        weight = c.model.weights[op["inputs"][0]]
        if (
            weight.nbytes < p.ahead << 20
            or weight.data_ptr() % 16
            or not weight.is_contiguous()
        ):
            raise ValueError("Out-of-bounds feedback read")
        stem.append(weight)
    jobs = (8192 // p.broadcast_rows) + (2048 if p.disjoint else 0)
    threads = 32 * p.entry_warps
    bridge = [
        adaptive.bind(
            replace(first, flags=int(p.join == "pdl")),
            src[-1],
            tuple(stem),
            threads,
            (jobs + threads - 1) // threads,
            0,
        )
    ]
    if p.join == "pdl":
        args = (*c.operands[:3], *c.encoded[p.bits], *c.scratch, *c.operands[3:])
        bridge.insert(
            0,
            adaptive.bind(
                replace(last, flags=2), src[0], args, last.threads, last.grid, c.n
            ),
        )
    return calls[:-1] + bridge + (calls[1:-1] + bridge) * (p.repeat - 2) + calls[1:]


@dataclass
class Group:
    single: object
    many: object
    repeat: int

    def replay(self):
        self.single.replay()


class Decoder(SingleDecoder):
    """Bound one dispatch by both the request remainder and the next context cut."""

    def run(self, steps):
        if self.graph is None or steps < 0 or self.pos + steps > self.capacity:
            raise ValueError("Invalid replay")
        begin = self.pos
        stop = begin + steps
        while self.pos < stop:
            end = stop
            for cut, graph in self.schedule:
                if cut <= self.pos:
                    self.graph = graph
                    break
                end = min(cut, end)
            g = self.graph
            if isinstance(g, Group):
                while self.pos + g.repeat <= end:
                    g.many.replay()
                    self.pos += g.repeat
            for _ in range(end - self.pos):
                g.replay()
            self.pos = end
        return self.buf["history"][begin + 3 : stop + 3]
