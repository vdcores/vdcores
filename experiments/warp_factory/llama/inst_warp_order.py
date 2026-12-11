"""Order one interval of warp instructions using a bounded CTA-local handoff."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class WarpOrder:
    phase: str
    groups: int = 2
    first: int = 0
    # Zero orders only the first tile. Positive windows bound the lead in tiles.
    window: int = 0

    @classmethod
    def parse(cls, value):
        if value is None:
            return None
        if not isinstance(value, dict):
            raise ValueError("warp_order must describe a phase and its warp cohorts")
        try:
            return cls(**value)
        except TypeError as exc:
            raise ValueError("Invalid warp_order fields") from exc

    def describe(self, warps, collective):
        if (not isinstance(self.phase, str)
                or any(type(v) is not int for v in (self.first, self.groups, self.window))
                or self.groups not in (2, 4, 8) or not 0 <= self.first < self.groups
                or self.window not in (0, 1, 2, 4)
                or warps % (self.groups * collective) or warps < self.groups * collective):
            raise ValueError("Warp order needs equal cohorts of whole collectives and a valid lead")
        # IDs 0 and 1 belong to CTA and partial-reduction barriers.
        if self.groups * max(self.window, 1) > 14:
            raise ValueError("Warp order exceeds the available CTA named barriers")
        return dict(**asdict(self), warps_per_group=warps // self.groups,
                    collective_threads=32 * collective, transport="cta_named_barrier",
                    dependency="execute_after")


def mark(seq, start, stop, desc):
    seq[start]["order_wait"] = desc
    seq[stop]["order_arrive"] = desc


def place_dense(s, seq):
    gmma = s.atom == "wgmma_rs"
    width = 4 if gmma else 1
    warps = width * s.k_groups if gmma else s.warps * s.tiles_per_cta
    desc = s.warp_order.describe(warps, width)
    issue = "warpgroup.fence" if gmma else "mma.m16n8k16"
    spans = {
        "operand": ("decode.weight.fragment", "decode.weight.fragment"),
        "issue": (issue, "warpgroup.commit" if gmma else issue),
        "retire": (issue, "warpgroup.wait"),
    }
    phase = s.warp_order.phase
    if phase not in spans or phase == "retire" and not gmma:
        raise ValueError(f"No ordered {phase} phase for {s.atom}")
    ops = [i["op"] for i in seq]
    begin, end = ops.index("loop.k.begin"), ops.index("loop.k.end")
    first, last = spans[phase]
    if first not in ops[begin+1:end]:
        raise ValueError(f"The selected K loop has no {first} instruction")
    start = ops.index(first, begin + 1, end)
    mark(seq, start, ops.index(last, start, end), desc)


ATTENTION = {"qk": "attn_qk", "softmax": "attn_online", "pv": "attn_pv"}


def attention_site(m, order):
    a = m["attrs"]
    if not isinstance(order.phase, str) or order.phase not in ATTENTION:
        raise ValueError("Unknown ordered attention phase")
    pos = next((j for j, i in enumerate(m["insts"]) if i["op"] == ATTENTION[order.phase]), None)
    if pos is None:
        return None
    warps = a["x"] * a["y"] * a["z"] // 32
    return pos, order.describe(warps, 1)


def wrap(inst, code, tid, ticket, count, *, input_reg=None, checkpoint=""):
    """Only the two endpoint cohorts participate in any one barrier generation."""
    def handoff(desc, wait):
        groups, first, window = (desc[k] for k in ("groups", "first", "window"))
        threads = 32 * desc["warps_per_group"]
        # A channel belongs to its receiver. The last cohort returns credit to
        # the first before that channel can be reused for ticket + window.
        receiver = "rank" if wait else f"(rank+1)%{groups}"
        if window:
            guard = f"rank!=0 || turn>={window}" if wait else f"rank!={groups-1} || turn+{window}<({count})"
            slot = f"(turn%{window})*{groups}+"
        else:
            guard = "turn==0 && " + ("rank!=0" if wait else f"rank!={groups-1}")
            slot = ""
        op = "sync" if wait else "arrive"
        barrier = (f'asm volatile("barrier.cta.{op} %0, %1;" :: '
                   f'"r"(2+{slot}{receiver}), "n"({2 * threads}) : "memory");')
        # Pure register arithmetic can migrate across a PTX memory clobber.
        # Carry a live input through private shared scratch at admission and
        # publish a result at release. Tensor Core issue uses the native atom.
        if wait and input_reg:
            barrier = f"order_scratch[{tid}]={input_reg}; {barrier} {input_reg}=order_scratch[{tid}];"
        elif not wait:
            barrier = checkpoint + barrier
        return (f"{{const int rank=(({tid})/{threads}+{groups-first})%{groups}, turn={ticket}; "
                f"if({guard}) {{{barrier}}}}}")

    if "order_wait" in inst:
        code = handoff(inst["order_wait"], True) + "\n" + code
    if "order_arrive" in inst:
        code += "\n" + handoff(inst["order_arrive"], False)
    return code
