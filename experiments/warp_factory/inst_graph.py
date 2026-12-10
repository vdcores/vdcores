"""Find connected sets of instructions by operand identity. Provenance is optional."""

from collections import defaultdict

NORM = ("norm_load", "norm_sumsq", "norm_reduce", "norm_apply")
ROPE = ("rope_q", "rope_kv")
ATT = ("attn_qk", "attn_online", "attn_pv", "attn_merge", "attn_normalize")
ARGMAX = ("argmax.load_pair", "argmax.warp_max", "argmax.cta_max", "argmax.merge")
LANE = {"silu": 1, "mul": 2, "residual_add": 2}


class Graph:
    def __init__(self, program):
        from inst_dependencies import dependencies

        self.edges = dependencies(program)
        self.explicit = [e for e in self.edges if e["explicit"]]
        self.program = program
        self.ops = program["instructions"]
        self.defs = {}
        self.users = defaultdict(list)
        for i, op in enumerate(self.ops):
            for n in op["inputs"]:
                self.users[n].append(i)
            self.defs.update((n, i) for n in op["outputs"])
        self.exports = set(program["outputs"].values()) | {
            n for n, v in program["values"].items() if "alias_of" in v
        }

    def next(self, i, op, output=0):
        matches = [j for j in self.users[self.ops[i]["outputs"][output]] if self.ops[j]["op"] == op]
        return matches[0] if len(matches) == 1 else None

    def chain(self, start, ops):
        ids = [start]
        for op in ops[1:]:
            nxt = self.next(ids[-1], op)
            if nxt is None:
                return []
            ids.append(nxt)
        return ids

    def dense_island(self, root):
        # Follow accumulator/address dependencies. A tensor store terminates a
        # lane-fragment lifetime regardless of the source that supplied its consumer.
        seen = set()
        todo = [root]
        while todo:
            i = todo.pop()
            if i in seen:
                continue
            seen.add(i)
            a = self.ops[i]
            if a["op"] != "output.store":
                todo.extend(j for o in a["outputs"] for j in self.users[o])
        return sorted(seen)

    def boundary(self, ids):
        group = set(ids)
        defs = {o for i in ids for o in self.ops[i]["outputs"]}
        inputs = list(dict.fromkeys(n for i in ids for n in self.ops[i]["inputs"] if n not in defs))
        outputs = [
            o
            for i in ids
            for o in self.ops[i]["outputs"]
            if o in self.exports or any(j not in group for j in self.users[o])
        ]
        return inputs, outputs

    def units(self):
        """Build executable tile-loop matches. These matches may overlap or nest."""
        for i, op in enumerate(self.ops):
            name = op["op"]
            if name == "accumulator.zero":
                yield "dense", self.dense_island(i)
            elif name == "norm_load":
                chain = self.chain(i, NORM)
                if chain:
                    yield "norm", chain
                    gather = self.defs.get(op["inputs"][0])
                    if gather is not None and self.ops[gather]["op"] == "embed.gather":
                        yield "embed_norm", [gather, *chain]
            elif name == "rope_q":
                for j in self.users[op["inputs"][0]]:
                    other = self.ops[j]
                    if other["op"] == "rope_kv" and other["inputs"][:3] == op["inputs"]:
                        yield "rope", [i, j]
            elif name == "attn_qk":
                q, k = map(self.defs.get, op["inputs"])
                online = self.next(i, "attn_online")
                if online is None:
                    continue
                pv = self.next(online, "attn_pv")
                if pv is None:
                    continue
                rest = self.chain(pv, ATT[2:])
                if not rest:
                    continue
                base = [i, online, *rest]
                if (
                    q is not None
                    and k is not None
                    and self.ops[q]["op"] == "rope_q"
                    and self.ops[k]["op"] == "rope_kv"
                ):
                    yield "attention", [q, k, *base]
                yield "plain_attention", base
            elif name == ARGMAX[0]:
                ids = self.chain(i, ARGMAX)
                if ids:
                    yield "argmax", ids
            elif name == "embed.gather":
                yield "embed", [i]


def projection(graph, indices):
    """Bind the tiled MMA loop SSA without consulting a layer, scope, or value name."""
    from llama.inst_dense import DenseSpec, instruction_lists

    v = graph.program["values"]
    insts = [graph.ops[k] for k in indices]
    by_op = defaultdict(list)
    for j, op in enumerate(insts):
        by_op[(op["op"], tuple(sorted(op["attrs"].items())))].append(j)
    one = lambda op: next(i for i in insts if i["op"] == op)
    weights = [w for w in one("load.weight.packet")["inputs"] if v[w]["role"] == "weight"]
    x = one("load.activation.fragment")["inputs"][0]
    out = one("output.store")["outputs"][0]
    residual = next((i["inputs"][1] for i in insts if i["op"] == "residual.add"), None)
    rows = sum(v[w]["shape"][0] for w in weights)
    cols = v[x]["shape"][-1]
    if not weights or any(v[w]["shape"][1] != cols for w in weights):
        raise ValueError("Mismatched MMA operand dimensions")
    gated = any(i["op"] == "gate.multiply" for i in insts)
    role = (
        "gateup"
        if gated
        else "down"
        if residual and cols > rows
        else "out"
        if residual
        else "qkv"
        if len(weights) > 1
        else "head"
        if rows == graph.program.get("model", {}).get("vocab")
        else "projection"
    )
    attrs = dict(
        rows=rows, cols=cols, batch=graph.program["batch"], residual=residual is not None, role=role
    )
    names = {"weight": weights, "activation": [x], "residual": [residual], "output": [out]}
    canonical = instruction_lists(DenseSpec.from_attrs(dict(attrs, warps=8, stages=4)))["dense"]
    if len(canonical) != len(insts):
        raise ValueError("Unrecognized MMA tile instructions")
    # Associate local registers by their producers, op parameters and exact input
    # bindings. Independent loads may appear in either order in the user's schedule.
    mapped = []
    for formal in canonical:
        key = (formal["op"], tuple(sorted(formal["attrs"].items())))
        args = [a for name in formal["inputs"] for a in names[name]]
        candidates = [j for j in by_op[key] if insts[j]["inputs"] == args]
        if len(candidates) != 1:
            raise ValueError(f"Unbound or ambiguous tile instruction {formal['op']}")
        j = candidates[0]
        actual = insts[j]
        if len(actual["outputs"]) != len(formal["outputs"]):
            raise ValueError("Invalid tile result arity")
        for f, a in zip(formal["outputs"], actual["outputs"]):
            names[f] = [a]
        mapped.append((j, formal))
    return attrs, weights, x, residual, out, [f for _, f in sorted(mapped)]
