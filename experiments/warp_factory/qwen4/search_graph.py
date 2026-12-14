"""Produce empirical challengers from the same timelines used by the full-logit check."""

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from math import sqrt
from pathlib import Path

from inst_demand import assess, demand
from inst_evolve import digest
from inst_frontier import diagnose, priority
from inst_network import place

from . import network, schedule
from .frontier import overlay
from .runtime import compile_graph
from .schedule import Placement as Placement


def version():
    h = hashlib.sha256(schedule.version().encode())
    for f in (
        "search_graph.py",
        "network.py",
        "lane_ops.py",
        "../inst_network.py",
        "../inst_demand.py",
    ):
        h.update(Path(__file__).parent.joinpath(f).read_bytes())
    return h.hexdigest()


@dataclass(frozen=True)
class Window:
    pc: int
    end: int
    ids: tuple
    program: object
    kind: str = "network"

    def tile(self, model, hw, params):
        if params:
            raise ValueError("Expected resolved lane graph")
        return self.program.materialize(self.ids)[0]


def private_cuts(actions, buffers, calls):
    """Find operand edges that carry extra state in the installed ABI.

    For example an ordinary score buffer can travel together with a
    private histogram. Its consumer also resets that histogram for reuse.
    A replacement of either endpoint must take over the entire lifetime.
    """
    visible = {
        buffers[name].untyped_storage()._cdata
        for op in actions["instructions"]
        for v in (*op["inputs"], *op["outputs"])
        if (name := v.split("@")[0]) in buffers
    }
    hidden = {}
    for c in calls:
        extra = {v.untyped_storage()._cdata for v in c.operands} - visible
        for pc in c.instructions():
            hidden[pc] = extra
    for edge in actions["edges"]:
        a, b = edge["producer"], edge["consumer"]
        if hidden[a] & hidden[b]:
            yield from range(a + 1, b + 1)


class Windows(dict):
    """Enumerate interfaces at every closed value cut in the anonymous graph."""

    def __init__(self, program, limit, private=()):
        super().__init__()
        self.program = program
        pcs = [e.pc for e, _ in program.expressions]
        self.ids = defaultdict(list)
        inside = set(private)
        for i, op in enumerate(program.net.graph):
            self.ids[pcs[i]].append(i)
            for src in op.inputs + op.after:
                a, b = sorted((pcs[i], pcs[src]))
                inside.update(range(a + 1, b + 1))
        self.points = [i for i in range(limit + 1) if i not in inside]
        self.stops = set(self.points)
        # Scratch values with an implementation-private ABI cannot be
        # passed to a different implementation without materializing them.
        for edge in program.model.actions["edges"]:
            if edge["operand"].split("@")[0] not in program.model.buf:
                inside.update(range(edge["producer"] + 1, edge["consumer"] + 1))
        self.stops.difference_update(inside)
        self.points = [i for i in self.points if i in self.stops]

    def __missing__(self, pair):
        a, b = pair
        if a not in self.stops or b not in self.stops or a >= b:
            raise ValueError("Cut through a live private operand")
        ids = tuple(sorted(i for pc in range(a, b) for i in self.ids[pc]))
        self[pair] = w = Window(a, b, ids, self.program)
        return w


class Compiler(schedule.Compiler):
    assess = staticmethod(assess)

    @staticmethod
    def expressions(*args):
        return expressions(*args)

    def __init__(self, model):
        super().__init__(model)
        self.available = None
        self.stats = {}

    def timeline(self):
        if self.available is None or self.available.program.hw != self.hw:
            # Inspect the split ABI before any site is folded into a
            # specialized implementation. Cover both private score buffers
            # and index histogram lifetimes even for a later policy change.
            abi = {"score_ctas": 16}
            if "selected" in self.model.buf:
                abi.update(index_lanes=32, hist_tiles="cta")
            calls = compile_graph(self.model, abi)
            self.available = Windows(
                network.Program(self.model, self.hw),
                self.mv.first,
                private_cuts(self.model.actions, self.model.buf, calls),
            )
            self.stats.clear()
        return self.available

    def overlay(self, calls, p, prepare=None):
        if p.maps:
            self.timeline()
        return super().overlay(calls, p, prepare)

    def materialize(self, b, layout, incoming, outgoing):
        # Equal shapes alone are insufficient. Hash the actual lane
        # expressions and dependencies, including timing-independent edges.
        t = b.tile(self.model, self.hw, layout["params"])
        signature = (tuple(t.graph), tuple(replace(e, pc=0) for e in t.expressions))
        key = signature, digest(layout["plan"]), incoming, outgoing
        if key not in self.kernel_cache:
            self.kernel_cache[key] = tuple(
                network.streams.emit(t, layout["plan"], incoming, outgoing)
            )
        return t, self.kernel_cache[key]


def explore(
    t,
    a,
    hw,
    observed,
    rng,
    mode="direct",
    fabric=None,
    edge=None,
    async_copy=False,
    restart=False,
    serial=False,
):
    if async_copy and not any(x.stageable for x in a):
        return
    minimum = max(op.width for op in t.graph)
    for j in range(6):
        warps = (
            minimum
            if serial or (j == 0 and not fabric)
            else rng.randint(minimum, min(32 if restart else 8, len(t.graph)))
        )
        ranks = rng.choice((2, 2, 4)) if fabric else 1
        cuts = ()
        if edge:
            if len(t.graph) < 2:
                return
            cuts = (rng.randint(1, len(t.graph) - 1),)
        options = {
            "warps": warps,
            "ranks": ranks,
            "pressure": rng.choice((0, 0.15, 0.5, 1.0, 2.0)),
            "seed": rng.randrange(1 << 30),
            "spread": rng.choice((0.0, 0.15, 0.5)),
            "jitter": rng.uniform(0, 0.5 if restart else 0.1),
            "edge": edge or rng.choice(("cuda", "pdl")),
            "cuts": cuts,
            "fabric": fabric or "cluster",
            "mode": mode,
            "barrier": rng.choice(("named", "block")),
        }
        if async_copy:
            options["stages"] = rng.randint(1, 8)
        if observed["reg"] > 0.2 and rng.random() < 0.5:
            options["cap"] = rng.randint(5, 16) * 8
        options["copies"] = (
            min(t.tiles, 8 // minimum)
            if j == 0 and not fabric
            else rng.randint(1, min(t.tiles, 32 // warps))
        )
        if mode != "direct":
            workers = min(
                (t.tiles + options["copies"] - 1) // options["copies"],
                hw.device.sms * rng.randint(1, 4),
            )
            options["workers"] = workers
            if mode in ("queue", "hybrid"):
                options["queues"] = rng.randint(1, min(workers, 20))
        try:
            plan = place(t.graph, t.costs, a, hw, **options)
            if fabric and not max(plan["ctas"]):
                continue
            info = assess(t, plan, hw)
        except ValueError:
            continue
        yield plan, info


def expressions(c, p, trace, state, rng):
    windows = c.timeline()
    signals = diagnose(trace, c.hw)
    seen = Counter(
        candidate["evidence"]["shape"]
        for r in state["rounds"]
        for candidate in r["plans"].values()
        if candidate.get("evidence") and "shape" in candidate["evidence"]
    )
    net = windows.program.net
    number = len(state["rounds"])
    frontier = defaultdict(list)
    # Sample bounded spans at every legal interface. Include arbitrary
    # depths and small cuts on every restart, retaining losing structures.
    for j, begin in enumerate(windows.points[:-1]):
        if begin == 0 and p.join != "graph":
            continue
        for n in sorted({1, 2, rng.randint(3, 10)}):
            if j + n >= len(windows.points):
                continue
            end = windows.points[j + n]
            if not all(i in signals for i in range(begin, end)):
                continue
            w = windows[begin, end]
            if len(w.ids) > 256:
                continue
            if (begin, end) not in c.stats:
                access = [net.access[i] for i in w.ids]
                if len({k for a in access for k in a.ports}) > 12:
                    continue
                costs = [net.costs[i] for i in w.ids]
                shape = digest(
                    [
                        (
                            a.rows,
                            a.stageable,
                            op.value.output,
                            op.value.service,
                            op.value.traffic,
                        )
                        for op, a in zip(costs, access, strict=True)
                    ]
                )[:12]
                c.stats[begin, end] = (shape, costs, access)
            shape, costs, access = c.stats[begin, end]
            evidence = [signals[i] for i in range(begin, end)]
            total = sum(v["exposed"] for v in evidence)
            stats = demand(costs, access, c.hw, total)
            wait = min(3, stats["pending"] / c.hw.device.warps)
            score = (
                sum(priority(v, seen[shape]) for v in evidence)
                * (1 + wait * 0.2)
                / sqrt(n)
            )
            frontier[n > 1, shape].append(
                (score, w, stats, max(evidence, key=lambda v: v["exposed"]))
            )
    ranked = sorted(frontier, key=lambda k: -sum(v[0] for v in frontier[k]))
    for values in frontier.values():
        values.sort(key=lambda v: -v[0])
    used = set()
    for kind, settings in [
        ("local", {"serial": True}),
        ("parallel", {}),
        ("staged", {"async_copy": True}),
        ("boundary", {}),
        ("transport", {"edge": ("pdl", "cuda")[number % 2]}),
        ("physical", {"mode": ("rank", "claim", "resident", "static")[number % 4]}),
        ("dynamic", {"mode": ("hybrid", "queue")[number % 2]}),
        ("remote", {"fabric": ("grid", "cluster")[number % 2]}),
    ]:
        order = ranked.copy()
        if kind == "staged":
            order.sort(
                key=lambda k: (
                    frontier[k][0][2]["dominant"] not in ("hbm", "lsu", "l2", "sectors")
                )
            )
        elif kind in ("dynamic", "physical"):
            order.sort(key=lambda k: -frontier[k][0][3]["idle"])
        if state["stale"] and rng.random() < 0.5:
            rng.shuffle(order)
        attempts = 0
        for k in order:
            cross, ident = k
            if ident in used or cross != (
                kind == "boundary" or kind == "transport" and number % 2 == 0
            ):
                continue
            vals = frontier[k]
            _, w, stats, obs = vals[0]
            access = c.stats[w.pc, w.end][2]
            if kind == "staged" and not any(a.stageable for a in access):
                continue
            if attempts == 6:
                break
            attempts += 1
            tile = w.tile(c.model, c.hw, {})
            choices = list(
                explore(
                    tile,
                    access,
                    c.hw,
                    obs,
                    rng,
                    restart=bool(state["stale"]),
                    **settings,
                )
            )
            if not choices:
                continue
            plan, info = (
                rng.choice(choices)
                if rng.random() < 0.3
                else min(choices, key=lambda x: x[1]["ns"])
            )
            pairs = [[w.pc, w.end]]
            # Reuse only exact instruction graphs. Rewriting one layer is
            # useful when its surrounding live values differ from its peers.
            if not cross and kind in ("local", "parallel", "staged"):
                first = [replace(e, pc=0) for e in tile.expressions]
                for _, v, _, _ in vals[1:]:
                    other = v.tile(c.model, c.hw, {})
                    if tile.graph == other.graph and first == [
                        replace(e, pc=0) for e in other.expressions
                    ]:
                        pairs.append([v.pc, v.end])
                if state["stale"]:
                    pairs = rng.sample(pairs, min(len(pairs), rng.randint(1, 4)))
            used.add(ident)
            yield (
                kind,
                overlay(p, {"pcs": pairs, "plan": plan, "params": {}}),
                {
                    "shape": ident,
                    "pressure": stats,
                    "estimate": info,
                    "profile": obs,
                    "feasible": len(choices),
                    "alternatives": len(ranked),
                },
            )
            break
