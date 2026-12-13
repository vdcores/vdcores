"""Bind a compiled warp-instruction program to checkpoint tensors and a CUDA graph."""

from collections import Counter
import ctypes
import ctypes.util
from functools import partial
import hashlib
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
if str(HERE / "llama") not in sys.path:
    sys.path.insert(0, str(HERE / "llama"))

import inst_dense
import packed
import packed_packet

DTYPES = {
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
    "i64": torch.int64,
    "i32": torch.int32,
}


def graph_edges(graph):
    # CUDA 13 cudaGraphEdgeData has from_port, to_port, type and five reserved bytes.
    cudart = ctypes.CDLL(ctypes.util.find_library("cudart"))
    get_edges = cudart.cudaGraphGetEdges
    get_edges.argtypes = [ctypes.c_void_p] * 4 + [ctypes.POINTER(ctypes.c_size_t)]
    count = ctypes.c_size_t()
    ptr = graph.raw_cuda_graph()
    rc = get_edges(ptr, None, None, None, ctypes.byref(count))
    if rc:
        raise RuntimeError(f"CUDA graph edge query returned {rc}")
    if count.value == 0:
        return {"total": 0, "pdl": 0}
    src, dst = ((ctypes.c_void_p * count.value)() for _ in range(2))
    edges = ((ctypes.c_ubyte * 8) * count.value)()
    rc = get_edges(ptr, src, dst, edges, ctypes.byref(count))
    if rc:
        raise RuntimeError(f"CUDA graph edge read returned {rc}")
    return {"total": count.value, "pdl": sum(e[0] == 1 and e[2] == 1 for e in edges)}


def lane_weight(weights, gated):
    """Permute 16x16 BF16 A tiles to m16n8k16 lane order, with no arithmetic."""
    if gated:
        if len(weights) != 2 or weights[0].shape != weights[1].shape:
            raise ValueError(
                "Paired Gate/Up requires the two matching checkpoint matrices"
            )
        cols = weights[0].shape[1]
        matrix = torch.stack([w.reshape(-1, 8, cols) for w in weights], dim=1).reshape(
            -1, cols
        )
    else:
        matrix = weights[0] if len(weights) == 1 else torch.cat(weights, dim=0)
    rows, cols = matrix.shape
    return (
        matrix.reshape(rows // 16, 2, 8, cols // 16, 2, 4, 2)
        .permute(0, 3, 2, 5, 4, 1, 6)
        .contiguous()
        .view(rows, cols)
    )


def macro_provider(macro):
    if macro["kind"] == "ready_group":
        return "ready"
    if macro["kind"] == "lane":
        return "lane"
    if macro["kind"] == "retire_norm":
        return "retire"
    if macro["kind"] in ("dense", "dense_reduce", "dense_epilogue"):
        return "dense"
    if all(i["op"].startswith(("argmax.", "embed.")) for i in macro["insts"]):
        return "misc"
    return "donor"


class CompiledProgram:
    """Bind external tensors by SSA or binding name, then capture the compiled macro order."""

    @torch.inference_mode()
    def __init__(self, plan, bindings, device=None, *, observe_packet_order=False, packet_source=None):
        self.plan = plan
        self.batch, self.context = plan["batch"], plan["context"]
        self.model_shape = plan.get("model", {})
        self.macros = plan["macros"]
        if device is None:
            device = next(
                (t.device for t in bindings.values()),
                torch.device("cuda", torch.cuda.current_device()),
            )
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("Compiled programs require CUDA tensor bindings")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.buffers = {}
        self.calls = []
        self.order = []
        self.edge_counts = Counter()
        self.weights = []
        self.graph = None
        self.plan_sha = hashlib.sha256(
            json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        indexes = {m["id"]: i for i, m in enumerate(self.macros)}
        for transfer in plan.get("transfers", []):
            before, after = transfer.get("from_macro"), transfer.get("to_macro")
            if (
                before is not None
                and after is not None
                and indexes[before] > indexes[after]
            ):
                raise ValueError(f"Consumer precedes producer of {transfer['operand']}")
        self._bind_values(bindings)
        if 1 < self.batch < 8:
            for macro in self.macros:
                if not macro["attrs"].get("padding_initialized"):
                    continue
                for name in macro["outputs"]:
                    value = plan["values"][name]
                    if value.get("layout") == "mma-B":
                        t = self.buffers[name]
                        t.view(t.shape[-1] // 16, 8, 4, 2, 2)[:, self.batch :].zero_()
        with torch.cuda.device(self.device):
            self._bind_calls(observe_packet_order, packet_source)
        self._bind_cycle()
        self.outputs = {
            role: self.buffers[name] for role, name in plan["outputs"].items()
        }

    def _bind_cycle(self):
        """Normalize token feedback after a physical macro order has been bound."""
        self._seed = None
        cycle = self.plan.get("generation", {}).get("cycle")
        if cycle:
            # Cut the recurrent schedule after the gather. The prompt seeds
            # it once, and each iteration prepares the following input.
            if (self.order[0], self.order[-1]) != (cycle["seed"], cycle["source"]):
                raise ValueError("Token dependency must connect the last and first macros")
            self._seed = self.calls.pop(0)
            self.order.pop(0)
            seed = self.macros[0]
            # The gather's outgoing dependencies now cross a replay boundary.
            self.macros = [dict(m, incoming=[edge for edge in m["incoming"] if edge["source"] != cycle["seed"]])
                           for m in self.macros[1:]]
            self.edge_counts = Counter(edge["transport"] for m in self.macros for edge in m["incoming"])
            if cycle["transport"] == "pdl":
                self.calls.append(self._seed)
                self.order.append(cycle["seed"])
                edge = dict(source=cycle["source"], transport="pdl", operand=cycle["operand"])
                self.macros.append(dict(seed, incoming=[edge]))
                self.edge_counts["pdl"] += 1

    def _bind_values(self, bindings):
        values = self.plan["values"]
        required = {n for m in self.macros for n in (*m["inputs"], *m["outputs"])}
        required.update(self.plan["outputs"].values())
        for m in self.macros:
            required.update(m.get("state_inputs", ()))
            required.update(m.get("state_outputs", ()))
        resolving = set()

        def resolve(name):
            if name in self.buffers:
                return self.buffers[name]
            if name in resolving:
                raise ValueError(f"Cyclic alias at {name}")
            resolving.add(name)
            value = values[name]
            shape = tuple(value.get("physical_shape", value["shape"]))
            dtype = DTYPES[value["dtype"]]
            external = bindings.get(name, bindings.get(value.get("binding")))
            if "alias_of" in value:
                tensor = resolve(value["alias_of"])
                if external is not None and tensor.data_ptr() != external.data_ptr():
                    raise ValueError(
                        f"Binding conflicts with a required alias at {name}"
                    )
            elif "state_view" in value:
                source, index = value["state_view"]
                tensor = resolve(source)[index]
                if external is not None and external.data_ptr() != tensor.data_ptr():
                    raise ValueError(f"Binding conflicts with a state view at {name}")
            elif external is not None:
                tensor = external
            elif value["role"] in ("input", "weight", "cache"):
                raise ValueError(f"Missing external tensor for {name}")
            else:
                tensor = torch.empty(shape, device=self.device, dtype=dtype)
            if (
                tensor.device != self.device
                or tensor.dtype != dtype
                or tuple(tensor.shape) != shape
                or not tensor.is_contiguous()
            ):
                raise ValueError(
                    f"Expected contiguous {name} {shape} {dtype} on {self.device}, "
                    f"got {tuple(tensor.shape)} {tensor.dtype} on {tensor.device}"
                )
            self.buffers[name] = tensor
            resolving.remove(name)
            return tensor

        for name in required:
            resolve(name)

    def _bind_calls(self, observe_packet_order, packet_source=None):
        grouped = {"dense": [], "donor": [], "misc": [], "retire": [], "lane": [], "ready":[]}
        for macro in self.macros:
            grouped[macro_provider(macro)].append(macro)
        libraries = {}
        if grouped["ready"]:
            from inst_ready import Library

            libraries["ready"]=Library(grouped["ready"],self.model_shape,self.batch,self.context)
        if grouped["misc"]:
            from inst_misc import compile_many

            libraries["misc"] = compile_many(
                grouped["misc"], self.model_shape, self.batch, self.context
            )
        if grouped["donor"]:
            from inst_donors.lower import compile_many

            libraries["donor"] = compile_many(
                grouped["donor"], self.model_shape, self.batch, self.context
            )
        if grouped["retire"]:
            from inst_retire import compile_many

            libraries["retire"] = compile_many(
                grouped["retire"], self.model_shape, self.batch, self.context
            )
        if grouped["lane"]:
            from inst_lane import compile_many

            libraries["lane"] = compile_many(
                grouped["lane"], self.model_shape, self.batch, self.context
            )
        specs = {}
        parts = {}
        lists = {}
        for macro in grouped["dense"]:
            kind = macro["kind"]
            if kind == "dense":
                spec = inst_dense.DenseSpec.from_attrs(macro["attrs"])
            else:
                spec = parts[macro["inputs"][0]]
            parts[macro["outputs"][0]] = spec
            specs[macro["id"]] = spec
            existing = lists.setdefault(spec, {"dense": [], "dense_reduce": []})
            source = macro["insts"]
            if existing.get(kind) and existing[kind] != source:
                raise ValueError(
                    "Distinct warp instruction lists require distinct dense specializations"
                )
            existing[kind] = source
        for macro in grouped["retire"]:
            spec = parts[macro["inputs"][0]]
            lists[spec]["dense_reduce"] = macro["attrs"]["dense_reduce_insts"]
        if observe_packet_order:
            probed = [m for m in grouped["dense"] if m["kind"] == "dense"
                      and specs[m["id"]].packet_order in inst_dense.progress.PROGRESS_POLICIES]
            if len(probed) != 1:
                raise ValueError("A readiness observation requires exactly one progress-admitted macro")
        self.dense_lib = (
            inst_dense.compile_many(lists, instruction_lists=lists, observe_packet_order=observe_packet_order)
            if lists else None
        )
        self.libraries = dict(libraries)
        self.dense_resources = {}
        if self.dense_lib is not None:
            resources = {s: self.dense_lib.resources(s) for s in lists}
            self.dense_resources = {str(m["id"]): resources[specs[m["id"]]]
                                    for m in grouped["dense"] if m["kind"] == "dense"}
            self.libraries["dense"] = self.dense_lib
        # A cycle variant may change the macro order, launch shapes or
        # token cut. Reuse only identical immutable weight representations.
        codec = packed.build_library() if lists and packet_source is None else None
        self.packet_bindings = {}

        complete = set()
        for macro in self.macros:
            mid = macro["id"]
            if mid in complete or any(
                edge["source"] not in complete for edge in macro["incoming"]
            ):
                raise ValueError("Macro schedule violates a dependency")
            complete.add(mid)
            self.order.append(mid)
            self.edge_counts.update(e["transport"] for e in macro["incoming"])
            inputs = [self.buffers[n] for n in macro["inputs"]]
            outputs = [self.buffers[n] for n in macro["outputs"]]
            provider = macro_provider(macro)
            if provider != "dense":
                self.calls.append(partial(libraries[provider].run, macro, self.buffers))
                continue
            spec = specs[mid]
            if macro["kind"] == "dense_epilogue":
                res = inputs[1] if len(inputs) > 1 else None
                self.calls.append(
                    partial(self._epilogue, spec, inputs[0], outputs[0], res)
                )
                continue
            if macro["kind"] == "dense_reduce":
                res = inputs[1] if len(inputs) > 1 else None
                self.calls.append(
                    partial(self._reduce, spec, inputs[0], outputs[0], res)
                )
                continue
            weights = [
                self.buffers[n]
                for n in macro["inputs"]
                if self.plan["values"][n]["role"] == "weight"
            ]
            data = [
                self.buffers[n]
                for n in macro["inputs"]
                if self.plan["values"][n]["role"] != "weight"
            ]
            # The two preparation permutations depend only on the operands and the compiled warp width.
            gamma = weights.pop() if spec.norm_ranks else None
            key = (
                tuple(t.data_ptr() for t in weights),
                spec.gated,
                spec.rows,
                spec.cols,
                spec.warps,
                spec.weight_layout,
            )
            if packet_source is not None:
                if key not in packet_source.packet_bindings:
                    raise ValueError("This cycle placement requires repacking the weights")
                encoded = packet_source.packet_bindings[key]
            else:
                lane = lane_weight(weights, spec.gated)
                encoded = packed_packet.prepare_from_dense(codec, lane, min(spec.warps, 8), lane_repair=True)
                encoded = inst_dense.prepare_weight(encoded, spec)
            self.packet_bindings[key] = encoded
            self.weights.append(encoded)
            self.buffers[("weight_packets", mid)] = encoded.packets
            split = spec.global_partials
            self.calls.append(
                partial(
                    self._project,
                    spec,
                    encoded,
                    data[0],
                    None if split else outputs[0],
                    outputs[0] if split else None,
                    None if split or len(data) == 1 else data[1],
                    outputs[1] if spec.argmax_pairs else None,
                    gamma,
                    next((r["consumer"] for r in macro.get("early_loads", [])), None),
                )
            )

    def _project(self, spec, weight, x, y, partial_out, residual, pairs, gamma, successor_id, stream):
        self.dense_lib.project(
            spec,
            weight,
            x,
            y,
            partial=partial_out,
            residual=residual,
            pairs=pairs,
            gamma=gamma,
            successor=self.buffers.get(("weight_packets", successor_id)),
        )

    def _reduce(self, spec, partial_out, y, residual, stream):
        self.dense_lib.reduce(spec, partial_out, y, residual=residual)

    def _epilogue(self, spec, rounded, output, residual, stream):
        self.dense_lib.epilogue(spec, rounded, output, residual=residual)

    def seed_cycle(self):
        if self._seed is not None:
            with torch.cuda.device(self.device):
                self._seed(torch.cuda.current_stream(self.device).cuda_stream)

    def execute(self):
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device).cuda_stream
            for call in self.calls:
                call(stream)

    @torch.inference_mode()
    def capture(self, *, replay=True):
        if self.graph is not None:
            raise RuntimeError("Program already captured")
        with torch.cuda.device(self.device):
            self.seed_cycle()
            self.execute()
            torch.cuda.synchronize(self.device)
            self.graph = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(self.graph):
                self.execute()
            self.captured_edges = graph_edges(self.graph)
            if self.captured_edges["pdl"] != self.edge_counts["pdl"]:
                raise RuntimeError(
                    f"Captured {self.captured_edges['pdl']} PDL edges, expected {self.edge_counts['pdl']}"
                )
            if replay:
                self.graph.replay()
            else:
                self.graph.instantiate()

    @torch.inference_mode()
    def run(self):
        if self.graph is None:
            self.capture()
        else:
            self.graph.replay()
        return self.outputs


class CompiledDecode(CompiledProgram):
    """Hugging Face checkpoint and prefilled K/V adapter for the generic CUDA runner."""

    @torch.inference_mode()
    def __init__(self, plan, model, seeded_kv, *, observe_packet_order=False):
        device = model.model.embed_tokens.weight.device
        if device.type != "cuda" or model.dtype != torch.bfloat16:
            raise ValueError("Expected a BF16 CUDA checkpoint")
        if len(seeded_kv) != plan["model"]["layers"]:
            raise ValueError("Seed cache does not match compiled layer count")
        b, context = plan["batch"], plan["context"]
        self.active_batch = plan.get("batch_placement", {}).get("logical_batch", b)
        self.ids = torch.zeros(b, dtype=torch.long, device=device)
        position = torch.tensor([[context - 1]], device=device)
        cos, sin = model.model.rotary_emb(model.model.embed_tokens.weight, position)
        bindings = {
            "ids": self.ids,
            "cos": cos.flatten().contiguous(),
            "sin": sin.flatten().contiguous(),
        }
        self.physical_cache = {}
        for value in plan["values"].values():
            name = value.get("binding")
            if value["role"] == "weight":
                bindings[name] = model.get_parameter(name)
            elif value["role"] == "cache":
                prefix, layer = name.split(".")
                source = seeded_kv[int(layer)][{"k": 0, "v": 1}[prefix]]
                cache = torch.empty(
                    value["shape"], device=device, dtype=DTYPES[value["dtype"]]
                )
                if tuple(source.shape) != tuple(
                    cache[: self.active_batch, :, :-1].shape
                ):
                    raise ValueError(f"Wrong prefix shape for {name}")
                cache[: self.active_batch, :, :-1].copy_(source)
                cache[self.active_batch :, :, :-1].zero_()
                bindings[name] = self.physical_cache[name] = cache
        super().__init__(plan, bindings, device, observe_packet_order=observe_packet_order)
        self.outputs = {k: t[: self.active_batch] for k, t in self.outputs.items()}

    def capture(self, ids=None):
        if ids is not None:
            self.ids[: self.active_batch].copy_(ids)
        super().capture()

    def run(self, ids):
        self.ids[: self.active_batch].copy_(ids)
        return super().run()
