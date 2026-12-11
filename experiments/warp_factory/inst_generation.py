"""Reusable batch-one greedy Llama session backed by the WarpFactory decoder."""

from contextlib import contextmanager
import ctypes
import hashlib
import json
import weakref

import torch
from transformers.cache_utils import Cache, DynamicLayer

from inst_compiler import compile_llama
from inst_ir import value
from inst_runtime import CompiledProgram

TOKEN_LINKS = ("auto", "cuda", "pdl", "pdl_prefetch", "atomic")


def _connect_tokens(plan, token_link):
    """Choose the cut in the recurrent instruction stream, including its seed."""
    if token_link not in TOKEN_LINKS:
        raise ValueError(f"Unknown token connection {token_link}")
    macros = plan["macros"]
    first, qkv, sample = macros[0], macros[1], macros[-1]
    if token_link == "auto":
        # H100 paired replay measurements in results/inst-generation-lengths-h100.json.gz.
        token_link = "cuda"
        if (sample["kind"] == "argmax" and sample["attrs"].get("internal_transport") == "atomic"
                and qkv["attrs"].get("role") == "qkv"):
            if first["kind"] == "embed" and first["attrs"]["width"] == 2048:
                token_link = "atomic"
            elif first["kind"] == "norm" and first["attrs"].get("embed") and first["attrs"]["width"] == 4096:
                token_link = "pdl_prefetch"
    plan["generation"]["token_link"] = token_link
    if token_link == "cuda":
        return
    if (first["insts"][0]["op"] != "embed.gather" or qkv["attrs"].get("role") != "qkv"
            or sample["kind"] != "argmax" or sample["attrs"]["internal_transport"] != "atomic"):
        raise ValueError("This connection requires an initial gather, QKV and a last-arrival sampler")

    # The prompt seeds the first gather once. Thereafter the final sampler
    # feeds the next gather, so a replay starts with QKV and ends with gather.
    cycle = dict(seed=first["id"], source=sample["id"], operand=sample["outputs"][0])
    plan["generation"]["cycle"] = cycle
    if token_link == "atomic":
        if first["kind"] != "embed":
            raise ValueError("Last-arrival gathering requires a standalone embedding instruction")
        sample["attrs"]["gather_width"] = first["attrs"]["width"]
        sample["state_inputs"].append(first["inputs"][1])
        sample["state_outputs"].append(first["outputs"][0])
        cycle["transport"] = "atomic"
    else:
        cycle["transport"] = "pdl"
        sample["attrs"]["feedback_trigger"] = True
        first["attrs"]["acquire"] = True
        if token_link == "pdl_prefetch":
            # Only immutable weight packets can move before the sampled ID is ready.
            first["early_loads"] = [dict(consumer=qkv["id"], bytes=512 * 1024, chunk=16384, workers=0)]


def compile_generation(config, capacity, *, token_link="auto"):
    """Reuse the calibrated contraction/connection choices with a live KV extent."""
    if type(capacity) is not int or not 1 <= capacity <= config["max_position_embeddings"]:
        raise ValueError("KV capacity exceeds the model's supported context")
    rope = config.get("rope_parameters") or config.get("rope_scaling") or {}
    if (config.get("model_type") != "llama" or config.get("hidden_act", "silu") != "silu"
            or config.get("attention_bias") or config.get("mlp_bias")
            or rope.get("rope_type", rope.get("type", "default")) not in ("default", "llama3", "linear")):
        raise ValueError("Generation requires bias-free Llama SiLU projections and static rotary frequencies")
    plan = compile_llama(config, 1, 256, sm=90)
    plan["generation"] = {"schedule_context": plan["context"], "capacity": capacity,
                          "position": "decode.position", "history": "decode.history"}
    plan["context"] = capacity
    values = plan["values"]
    values["decode.position"] = value([1], dtype="i32", role="input")
    values["decode.history"] = value([capacity], dtype="i64", role="input")
    values[plan["outputs"]["tokens"]]["alias_of"] = "ids"
    for v in values.values():
        original = values.get(v.get("alias_of"), v)
        if original["role"] == "cache":
            v["shape"][2] = capacity
    dim = plan["model"]["head_dim"]
    values["decode.rotary_table"] = value([capacity, 2, dim], role="input")
    values["decode.rotary_row"] = value([2, dim], role="input")
    for index, name in enumerate(("cos", "sin")):
        values[name]["state_view"] = ["decode.rotary_row", index]

    for m in plan["macros"]:
        k, attrs = m["kind"], m["attrs"]
        if k in ("attn_chunk", "attn_merge"):
            if not attrs.get("fused_rope") or attrs.get("state_slices") or attrs.get("cluster_merge"):
                raise ValueError("Generation needs fused rotary chunks and global state merge")
            # For the two measured Llama shapes, share each KV load across
            # all four query heads. 8 groups x 16 splits launch 128 CTAs.
            # The live cursor controls how many tiles each CTA accumulates.
            if capacity > 256 and (plan["model"]["heads"], plan["model"]["kv_heads"]) == (32, 8):
                attrs.update(x=16, y=4, z=8, t=8)
            tile = attrs["z"] * attrs["t"]
            chunks = min(16, (capacity + tile - 1) // tile)
            attrs["generation_chunks"] = chunks
            m["state_inputs"] = ["decode.position"]
            if k == "attn_merge":
                attrs["neutral_partials"] = True
                attrs["prefix_merge"] = chunks == 16
                if not attrs["prefix_merge"]:
                    m["state_inputs"] = []
            if k == "attn_chunk":
                for name in m["outputs"][-2:]:
                    values[name]["shape"][2] = chunks
        elif k in ("argmax", "argmax_merge"):
            attrs["advance_decode"] = [dim, capacity]
            m["state_inputs"] = ["decode.position", "decode.rotary_table"]
            m["state_outputs"] = ["decode.position", "decode.history", "decode.rotary_row"]
        elif k in ("rope", "attn_scores", "attn_values", "attn_row", "ready_group"):
            raise ValueError(f"Unsupported stateful generation cut {k}")
    if not plan["macros"][-1]["attrs"].get("advance_decode"):
        raise ValueError("A generation step must end with greedy token retirement")
    _connect_tokens(plan, token_link)
    plan["generation"]["base_program_sha256"] = plan["program_sha256"]
    plan["program_sha256"] = hashlib.sha256(json.dumps(
        {"generation": plan["generation"], "values": values, "macros": plan["macros"]},
        sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return plan


class _PrefillLayer(DynamicLayer):
    """Expose a growing HF prefix view over the graph's fixed-stride KV storage."""

    def __init__(self, keys, values):
        super().__init__()
        self.storage = (keys, values)
        self.keys, self.values = keys[:, :, :0], values[:, :, :0]
        self.device, self.dtype = keys.device, keys.dtype
        self.is_initialized = True

    def update(self, key_states, value_states, *args, **kwargs):
        start = self.get_seq_length()
        end = start + key_states.shape[2]
        keys, values = self.storage
        keys[:, :, start:end].copy_(key_states)
        values[:, :, start:end].copy_(value_states)
        self.keys, self.values = keys[:, :, :end], values[:, :, :end]
        # On the first chunk the incoming tensors already cover all visible KV.
        return (self.keys, self.values) if start else (key_states, value_states)


class GenerationSession:
    """Reuse one captured decoder across prompts up to a fixed KV capacity.

    By default the session reserves the checkpoint's full context window. A
    smaller max_context bounds GPU memory independently of each output limit.
    """

    @torch.inference_mode()
    def __init__(self, model, max_context=None, *, replay_block=8, eos_token_ids=(), token_link="auto"):
        self.model = model
        self.device = model.model.embed_tokens.weight.device
        if self.device.type != "cuda" or model.dtype != torch.bfloat16:
            raise ValueError("Generation requires a BF16 Llama checkpoint on Hopper")
        if torch.cuda.get_device_capability(self.device) != (9, 0):
            raise ValueError("This generation backend targets Hopper SM90")
        if model.config.model_type != "llama":
            raise ValueError("Expected a Llama checkpoint")
        if type(replay_block) is not int or not 1 <= replay_block <= 32:
            raise ValueError("Graph replay block must be between 1 and 32 steps")
        limit = model.config.max_position_embeddings
        if max_context is None:
            max_context = limit
        if type(max_context) is not int or not 1 <= max_context <= limit:
            raise ValueError(f"Requested context must be between 1 and {limit}")
        self.max_context = max_context
        self.capacity = max_context
        self.plan = compile_generation(model.config.to_dict(), self.capacity, token_link=token_link)
        self.stream = torch.cuda.current_stream(self.device)
        self.next_position = None
        self.cache = {}
        self.cursor = torch.zeros(1, device=self.device, dtype=torch.int32)
        self.tokens = torch.zeros(1, device=self.device, dtype=torch.long)
        self.history = torch.empty(self.capacity, device=self.device, dtype=torch.long)
        positions = torch.arange(self.capacity, device=self.device).unsqueeze(0)
        cos, sin = model.model.rotary_emb(model.model.embed_tokens.weight, positions)
        self.rotary = torch.stack((cos[0], sin[0]), dim=1)
        self.rotary_row = self.rotary[0].clone()
        bindings = {"decode.position": self.cursor, "decode.history": self.history, "ids": self.tokens,
                    "decode.rotary_table": self.rotary, "decode.rotary_row": self.rotary_row}
        for v in self.plan["values"].values():
            if v["role"] == "weight":
                bindings[v["binding"]] = model.get_parameter(v["binding"])
            elif v["role"] == "cache":
                tensor = torch.empty(v["shape"], device=self.device, dtype=model.dtype)
                self.cache[v["binding"]] = bindings[v["binding"]] = tensor
        # A chunk that becomes live stays live until reset. Seed unused
        # chunks with the online-softmax identity so a fixed-width merge
        # can include a few extra slots without reading stale state.
        neutral = [m for m in self.plan["macros"] if m["attrs"].get("neutral_partials")]
        self._neutral = []
        if neutral:
            for operand in (0, 1):
                names = [m["inputs"][operand] for m in neutral]
                shape = self.plan["values"][names[0]]["shape"]
                storage = torch.empty((len(names), *shape), device=self.device, dtype=torch.float32)
                self._neutral.append(storage)
                bindings.update(zip(names, storage.unbind(), strict=True))
        self._clear_partials()
        self.program = CompiledProgram(self.plan, bindings, self.device)
        # Warm one valid position before capture. Each real request overwrites
        # that position or masks it. Graph capture itself consumes no token.
        self.program.capture(replay=False)
        self._launch = self.program.libraries["misc"].lib.launch_decode_steps
        self._launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        self._launch.restype = ctypes.c_int
        self._exec = self.program.graph.raw_cuda_graph_exec()
        self._stream_ptr = self.stream.cuda_stream
        self.replay_block = replay_block
        self._bundle_exec = self._exec
        library = self.program.libraries["misc"].lib
        release = library.release_decode_block
        release.argtypes = [ctypes.c_void_p]
        ptr = ctypes.c_void_p
        upload = library.upload_decode_graph
        upload.argtypes = [ptr, ptr]

        def build_graph(fn, arguments):
            graph = ptr()
            with torch.cuda.device(self.device):
                rc = fn(self.program.graph.raw_cuda_graph(), *arguments, ctypes.byref(graph))
            if rc:
                raise RuntimeError(f"{fn.__name__} returned CUDA error {rc}")
            weakref.finalize(self, release, graph)
            with torch.cuda.device(self.device):
                rc = upload(graph, self._stream_ptr)
            if rc:
                raise RuntimeError(f"Uploading decode graph returned CUDA error {rc}")
            return graph

        if replay_block > 1:
            build = library.build_decode_block
            build.argtypes = [ptr, ctypes.c_int, ctypes.POINTER(ptr)]
            self._bundle_exec = build_graph(build, [replay_block])
        self._loop_exec = None
        if eos_token_ids:
            eos = sorted(set(eos_token_ids))
            if any(type(i) is not int or not 0 <= i < model.config.vocab_size for i in eos):
                raise ValueError("Invalid EOS token ID")
            self._stop_limit = self.max_context
            self._stop = torch.tensor([self._stop_limit, 0, *eos], dtype=torch.int32, device=self.device)
            build = library.build_decode_loop
            build.argtypes = [ptr, ptr, ptr, ptr, ctypes.c_int, ctypes.POINTER(ptr)]
            self._loop_exec = build_graph(build, [self.cursor.data_ptr(), self.tokens.data_ptr(),
                                                   self._stop.data_ptr(), len(eos)])

    def _clear_partials(self):
        if self._neutral:
            partial, moments = self._neutral
            partial.zero_()
            moments[..., 0].fill_(float("-inf"))
            moments[..., 1].zero_()

    @contextmanager
    def _on_stream(self):
        caller = torch.cuda.current_stream(self.device)
        if caller == self.stream and torch.cuda.current_device() == self.device.index:
            yield
        else:
            self.stream.wait_stream(caller)
            with torch.cuda.stream(self.stream):
                try:
                    yield
                finally:
                    caller.wait_stream(self.stream)

    @torch.inference_mode()
    def reset(self, prompt_ids):
        """Prefill on GPU once, and install the final prompt token for the first replay."""
        ids = torch.as_tensor(prompt_ids)
        if ids.ndim != 1 or not 1 <= ids.numel() <= self.max_context or ids.dtype != torch.int64:
            raise ValueError("Expected a nonempty vector of int64 prompt tokens within KV capacity")
        if ids.min().item() < 0 or ids.max().item() >= self.plan["model"]["vocab"]:
            raise ValueError("Prompt contains an out-of-vocabulary token")
        self.next_position = None
        with self._on_stream():
            ids = ids.to(self.device)
            self._clear_partials()
            length = ids.numel() - 1
            prefix = Cache(layers=[_PrefillLayer(self.cache[f"k.{i}"], self.cache[f"v.{i}"])
                                   for i in range(self.plan["model"]["layers"])])
            for start in range(0, length, 2048):
                part = ids[start:min(start+2048, length)].unsqueeze(0)
                self.model.model(input_ids=part, past_key_values=prefix, use_cache=True)
            self.rotary_row.copy_(self.rotary[length])
            self.tokens.copy_(ids[-1:])
            self.cursor.fill_(length)
            if self._loop_exec is not None:
                self._stop[1:2].fill_(length)
            self.program.seed_cycle()
        self.next_position = length

    def prefill(self, prompt_ids):
        """Consume the entire prompt and return its first sampled token on GPU."""
        self.reset(prompt_ids)
        return self.decode(1)

    def decode(self, count, *, copy=False):
        """Enqueue count greedy steps. The returned GPU view is valid until reset.

        Use copy=True to retain tokens across requests without a host transfer.
        """
        if self.next_position is None:
            raise RuntimeError("Call reset with a prompt before decoding")
        start = self.next_position
        if type(count) is not int or count < 0 or start+count > self.max_context:
            raise ValueError(f"Can decode 0 through {self.max_context-start} more tokens")
        caller = torch.cuda.current_stream(self.device)
        if caller == self.stream and torch.cuda.current_device() == self.device.index:
            result = self._decode(start, count, copy)
        else:
            with self._on_stream():
                result = self._decode(start, count, copy)
            result.record_stream(caller)
        self.next_position = start + count
        return result

    @torch.inference_mode()
    def decode_until_eos(self, count=None, *, timing_events=None):
        """Run until EOS or the remaining capacity, optionally capped at count.

        An optional pair of CUDA events brackets graph execution on the session
        stream, excluding prefill, the final cursor readback and text decoding.
        """
        if self._loop_exec is None:
            raise ValueError("Configure eos_token_ids when constructing the session")
        start = self.next_position
        if start is None:
            raise RuntimeError("Call reset with a prompt before decoding")
        if count is None:
            count = self.max_context - start
        if type(count) is not int or not 0 <= count <= self.max_context-start:
            raise ValueError("EOS decode exceeds request capacity")
        with self._on_stream():
            if timing_events:
                timing_events[0].record(self.stream)
            if count:
                limit = start + count
                if limit != self._stop_limit:
                    self._stop[:1].fill_(limit)
                    self._stop_limit = limit
                rc = self._launch(self._loop_exec, self._loop_exec, 1, self._stream_ptr, 1)
                if rc:
                    self.next_position = None
                    raise RuntimeError(f"Submitting conditional decode graph returned CUDA error {rc}")
            if timing_events:
                timing_events[1].record(self.stream)
            end = self.cursor.item()
            self.next_position = end
            result = self.history[start:end]
        caller = torch.cuda.current_stream(self.device)
        if caller != self.stream:
            result.record_stream(caller)
        return result

    def _decode(self, start, count, copy):
        if count == 1:
            self.program.graph.replay()
        elif count:
            rc = self._launch(self._exec, self._bundle_exec, self.replay_block, self._stream_ptr, count)
            if rc:
                self.next_position = None  # A prefix may have been submitted.
                raise RuntimeError(f"Submitting decode graphs returned CUDA error {rc}")
        result = self.history.narrow(0, start, count)
        return result.clone() if copy else result
