"""Bind a compiled warp-instruction program to checkpoint tensors and a CUDA graph."""

from collections import Counter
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
    if macro["kind"] == "retire_norm":
        return "retire"
    if macro["kind"] in ("dense", "dense_reduce", "dense_epilogue"):
        return "dense"
    if all(i["op"].startswith(("argmax.", "embed.")) for i in macro["insts"]):
        return "misc"
    return "donor"


class CompiledDecode:
    """Run graph boundaries in the supplied topological order; all values have SSA names."""

    @torch.inference_mode()
    def __init__(self, plan, model, seeded_kv):
        self.plan = plan
        self.device = model.model.embed_tokens.weight.device
        self.batch, self.context = plan["batch"], plan["context"]
        self.buffers = {}
        self.calls = []
        self.physical_cache = {}
        self.model_shape = plan["model"]
        self.order = []
        self.edge_counts = Counter()
        self.weights = []
        self.graph = None
        self.plan_sha = hashlib.sha256(
            json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        if self.device.type != "cuda" or model.dtype != torch.bfloat16:
            raise ValueError("Expected a BF16 CUDA checkpoint")
        if len(seeded_kv) != self.model_shape["layers"]:
            raise ValueError("Seed cache does not match compiled layer count")
        self.macros = plan["macros"]
        self._bind_values(model, seeded_kv)
        self._bind_calls()
        self.outputs = {
            role: self.buffers[name] for role, name in plan["outputs"].items()
        }

    def _bind_values(self, model, seeded_kv):
        values = self.plan["values"]
        required = {
            n for macro in self.macros for n in (*macro["inputs"], *macro["outputs"])
        }
        required.update(self.plan["outputs"].values())
        position = torch.tensor([[self.context - 1]], device=self.device)
        cos, sin = model.model.rotary_emb(model.model.embed_tokens.weight, position)
        self.ids = torch.empty(self.batch, dtype=torch.int64, device=self.device)
        bound = {
            "cos": cos.flatten().contiguous(),
            "sin": sin.flatten().contiguous(),
            "ids": self.ids,
        }

        def resolve(name):
            if name in self.buffers:
                return self.buffers[name]
            value = values[name]
            shape = tuple(value.get("physical_shape", value["shape"]))
            dtype = DTYPES[value["dtype"]]
            binding = value.get("binding")
            if "alias_of" in value:
                tensor = resolve(value["alias_of"])
            elif value["role"] == "weight":
                tensor = model.get_parameter(binding)
            elif value["role"] == "cache":
                prefix, layer = binding.split(".")
                layer = int(layer)
                source = seeded_kv[layer][{"k": 0, "v": 1}[prefix]]
                if tuple(source.shape) != (
                    self.batch,
                    self.model_shape["kv_heads"],
                    self.context - 1,
                    self.model_shape["head_dim"],
                ):
                    raise ValueError(f"Wrong cache shape for {binding}")
                tensor = torch.empty(shape, device=self.device, dtype=dtype)
                tensor[:, :, :-1].copy_(source)
                self.physical_cache[binding] = tensor
            elif binding in bound:
                tensor = bound[binding]
            else:
                tensor = torch.empty(shape, dtype=dtype, device=self.device)
            if tensor.dtype != dtype or tuple(tensor.shape) != shape:
                raise ValueError(
                    f"Invalid physical binding for {name}: {tuple(tensor.shape)} vs {shape}"
                )
            self.buffers[name] = tensor
            return tensor

        for name in required:
            resolve(name)

    def _bind_calls(self):
        grouped = {"dense": [], "donor": [], "misc": [], "retire": []}
        for macro in self.macros:
            grouped[macro_provider(macro)].append(macro)
        libraries = {}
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
        self.dense_lib = (
            inst_dense.compile_many(lists, instruction_lists=lists) if lists else None
        )
        self.libraries = {**libraries, "dense": self.dense_lib}
        codec = packed.build_library() if lists else None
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
            lane = lane_weight(weights, spec.gated)
            encoded = packed_packet.prepare_from_dense(
                codec, lane, min(spec.warps, 8), lane_repair=True
            )
            encoded = inst_dense.prepare_weight(encoded, spec)
            self.weights.append(encoded)
            split = spec.splits > 1
            self.calls.append(
                partial(
                    self._project,
                    spec,
                    encoded,
                    data[0],
                    None if split else outputs[0],
                    outputs[0] if split else None,
                    None if split or len(data) == 1 else data[1],
                )
            )

    def _project(self, spec, weight, x, y, partial_out, residual, stream):
        self.dense_lib.project(
            spec, weight, x, y, partial=partial_out, residual=residual
        )

    def _reduce(self, spec, partial_out, y, residual, stream):
        self.dense_lib.reduce(spec, partial_out, y, residual=residual)

    def _epilogue(self, spec, rounded, output, residual, stream):
        self.dense_lib.epilogue(spec, rounded, output, residual=residual)

    def execute(self):
        stream = torch.cuda.current_stream(self.device).cuda_stream
        for call in self.calls:
            call(stream)

    @torch.inference_mode()
    def capture(self, ids):
        if self.graph is not None:
            raise RuntimeError("Program already captured")
        self.ids.copy_(ids)
        self.execute()
        torch.cuda.synchronize(self.device)
        self.graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(self.graph):
            self.execute()
        self.graph.replay()

    @torch.inference_mode()
    def run(self, ids):
        if self.graph is None:
            self.capture(ids)
        else:
            self.ids.copy_(ids)
            self.graph.replay()
        return self.outputs
