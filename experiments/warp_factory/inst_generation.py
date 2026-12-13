"""Reusable batch-one greedy Llama session backed by the WarpFactory decoder."""

from contextlib import contextmanager
from collections import Counter
import copy
import ctypes
from functools import partial
import hashlib
import json
import weakref

import torch
from transformers.cache_utils import Cache, DynamicLayer

from inst_compiler import compile_llama
from inst_ir import model_shape, value
from inst_length import compile_regions, resolve_policy
from inst_runtime import CompiledProgram, macro_provider
from inst_donors import lower

# PDL on QKV -> KV scan, scan -> merge, merge -> projection, respectively.
ATTENTION_PDL = {"cuda": (False, False, False), "pdl_kv": (True, False, False),
                 "pdl_out": (False, False, True), "pdl": (True, False, True),
                 "pdl_merge": (True, True, True)}
ATTENTION_LINKS = ("auto", *ATTENTION_PDL, "queue")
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


def _attention_schedule(config, attention_link, publish=False):
    """Explore only attention handoffs. Keep dense and token policies independent."""
    if attention_link == "auto" and not publish:
        return None
    if attention_link not in ATTENTION_LINKS:
        raise ValueError(f"Unknown attention connection {attention_link}")
    from inst_feedback import select, signature
    from inst_ir import llama_program

    ir = llama_program(config, 1, 256)
    schedule = select(ir, None, 90)
    if publish:
        schedule.setdefault("attention", {})["publish_rotary"] = True
        if attention_link == "auto":
            credits = schedule.setdefault("pdl_credit_us", {})
            credits["rope"] = credits.get("attn_chunk", credits.get("*", -0.15))
            return {"workloads": [dict(signature=signature(ir), sm=90, schedule=schedule)]}
        if attention_link == "queue":
            raise ValueError("Queue workers require a local append")
        schedule.setdefault("pdl_credit_us", {})["rope"] = 1.5 if ATTENTION_PDL[attention_link][0] else -1.
    if attention_link == "queue":
        schedule["ready_queue"] = dict(cut="chunk", banks=4, workers=132, home_bank="sm",
                                       producer_sm_residues=1, cost_us=0.1)
    else:
        # The two outer edges have independent preloads. Separately probe
        # early dispatch with an immediate acquire on the split-state edge.
        width = config["hidden_size"]
        edges = zip(("attn_chunk", "attn_merge", f"{width}x{width}"), ATTENTION_PDL[attention_link])
        schedule.setdefault("pdl_credit_us", {}).update(
            {key: 1.5 if enabled else -1. for key, enabled in edges})
    return {"workloads": [dict(signature=signature(ir), sm=90, schedule=schedule)]}


def compile_generation(config, capacity, *, token_link="auto", kv_policy="auto", attention_link="auto"):
    """Reuse the calibrated contraction/connection choices with a live KV extent."""
    if type(capacity) is not int or not 1 <= capacity <= config["max_position_embeddings"]:
        raise ValueError("KV capacity exceeds the model's supported context")
    rope = config.get("rope_parameters") or config.get("rope_scaling") or {}
    if (config.get("model_type") != "llama" or config.get("hidden_act", "silu") != "silu"
            or config.get("attention_bias") or config.get("mlp_bias")
            or rope.get("rope_type", rope.get("type", "default")) not in ("default", "llama3", "linear")):
        raise ValueError("Generation requires bias-free Llama SiLU projections and static rotary frequencies")
    kv_policy = resolve_policy(model_shape(config), capacity, kv_policy, worker_owned=attention_link == "queue",
                               use_range=attention_link == "auto")
    cycle_policy = kv_policy.get("cycle_schedule") if isinstance(kv_policy, dict) else None
    if cycle_policy and token_link == "auto":
        token_link = cycle_policy.get("token_link", "auto")
    if attention_link == "auto" and isinstance(kv_policy, dict):
        attention_link = kv_policy.get("attention_link", "auto")
    dispatch, regions = compile_regions(model_shape(config), capacity, kv_policy)
    cuts = {r.get("placement", {}).get("cut", "local") for r in (regions[:1] if dispatch == "graph" else regions)}
    if len(cuts) > 1:
        raise ValueError("A change of macro partition requires graph dispatch")
    publish = "publish" in cuts
    active = regions[:1] if dispatch == "graph" else regions
    binding = None
    if any("mapping" in r for r in active):
        if len(active) != 1 or attention_link == "queue":
            raise ValueError("A physical mapping needs its own graph body")
        from inst_donors.fragments import bind, install
        from inst_ir import llama_program
        binding = bind(llama_program(config, 1, 256), capacity, active[0])
    profile = _attention_schedule(config, attention_link, publish)
    projection = kv_policy.get("projection_choices") if isinstance(kv_policy, dict) else None
    if projection:
        if set(projection) - {"projection", "dense"}:
            raise ValueError("Unknown projection resource decision")
        if profile is None:
            from inst_feedback import select, signature
            from inst_ir import llama_program
            ir = llama_program(config, 1, 256)
            profile = {"workloads": [dict(signature=signature(ir), sm=90, schedule=select(ir, None, 90))]}
        schedule = profile["workloads"][0]["schedule"]
        for key, decisions in projection.items():
            schedule.setdefault(key, {}).update(decisions)
    plan = compile_llama(config, 1, 256, sm=90, schedule_profile=profile)
    plan["generation"] = {"schedule_context": plan["context"], "capacity": capacity,
                          "position": "decode.position", "history": "decode.history"}
    if projection:
        plan["generation"]["projection_choices"] = projection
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

    plan["generation"].update(kv_regions=regions, kv_dispatch=dispatch, attention_link=attention_link)
    if attention_link == "queue" and not any(m["kind"] == "ready_group" for m in plan["macros"]):
        raise ValueError("No compatible sharded attention queue for this program")
    if dispatch == "graph":
        # The first body owns the common program. Later bodies rebind just
        # the attention instructions and allocate private partial states.
        regions = regions[:1]
    if binding is not None:
        install(plan, binding, active[0])
        # Layers outside a rewrite may still use an ordinary donor layout.
        prefix = active[0]["mapping"].get("prefix")
        if prefix:
            regions = [prefix["region"]]
    for m in plan["macros"]:
        k, attrs = m["kind"], m["attrs"]
        if k in ("attn_chunk", "attn_merge", "ready_group"):
            if bool(attrs.get("fused_rope")) == publish or attrs.get("state_slices") or attrs.get("cluster_merge"):
                raise ValueError("Generation requires the selected append ownership and global state merge")
            if regions:
                attrs["kv_regions"] = regions
                attrs.update({n: regions[0][n] for n in "xyzt"})
                chunks = max(r["splits"] for r in regions)
            else:
                tile = attrs["z"] * attrs["t"]
                chunks = min(16, (capacity + tile - 1) // tile)
            if k == "ready_group":
                if len(regions) > 1 or [stage["kind"] for stage in m["stages"]] != ["attn_chunk", "attn_merge"]:
                    raise ValueError("Queued attention requires one layout per graph body and a chunk/merge cut")
                if any("placement" in r for r in regions):
                    raise ValueError("The persistent worker grid owns the warp assignment")
                attrs["merge_warps"] = regions[0]["merge_warps"] if regions else 1
                # The successor FIFO has one entry per query head.
                chunks = max(attrs["y"], chunks)
                for stage in m["stages"]:
                    stage["attrs"].update({n: attrs[n] for n in "xyzt"})
                for v in m["workspace_values"].values():
                    v["shape"][2] = chunks
            attrs["generation_chunks"] = chunks
            m["state_inputs"] = ["decode.position"]
            if k == "attn_merge":
                attrs["neutral_partials"] = True
                if not regions:
                    m["state_inputs"] = []
            if k == "attn_chunk":
                lower.bind_tiles(m, regions or [dict(attrs, splits=chunks)], dim)
                for name in m["outputs"][-2:]:
                    values[name]["shape"][2] = chunks
        elif k in ("argmax", "argmax_merge"):
            attrs["advance_decode"] = [dim, capacity]
            m["state_inputs"] = ["decode.position", "decode.rotary_table"]
            m["state_outputs"] = ["decode.position", "decode.history", "decode.rotary_row"]
        elif k == "rope" and publish:
            m["state_inputs"] = ["decode.position"]
        elif k in ("rope", "attn_scores", "attn_values", "attn_row"):
            raise ValueError(f"Unsupported stateful generation cut {k}")
    if not plan["macros"][-1]["attrs"].get("advance_decode"):
        raise ValueError("A generation step must end with greedy token retirement")
    _connect_tokens(plan, token_link)
    if cycle_policy:
        from inst_cycle import apply, cycle_ir

        apply(plan, cycle_policy, cycle_ir(config, plan), binding[0] if binding else None, active[0])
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
    def __init__(self, model, max_context=None, *, replay_block=8, eos_token_ids=(),
                 token_link="auto", kv_policy="auto", attention_link="auto"):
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
        self.plan = compile_generation(model.config.to_dict(), self.capacity, token_link=token_link,
                                       kv_policy=kv_policy, attention_link=attention_link)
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
        self._neutral = []
        self._bind_partials(self.plan, bindings)
        self.program = CompiledProgram(self.plan, bindings, self.device)
        self._capture(replay_block, eos_token_ids)

    def _bind_partials(self, plan, bindings):
        # Unwritten slots start neutral. Region transitions that shrink the
        # active prefix use an exact merge until all reused slots are live.
        neutral = [m for m in plan["macros"] if m["attrs"].get("neutral_partials")]
        # Layer-scoped rewrites can have different numbers of live splits.
        batches = {}
        for m in neutral:
            names = m.get("partials", m["inputs"])[:2]
            key = tuple(tuple(plan["values"][n]["shape"]) for n in names)
            batches.setdefault(key, []).append(names)
        for batch in batches.values():
            buffers = []
            for names in zip(*batch, strict=True):
                shape = plan["values"][names[0]]["shape"]
                storage = torch.empty((len(names), *shape), device=self.device, dtype=torch.float32)
                buffers.append(storage)
                bindings.update(zip(names, storage.unbind(), strict=True))
            self._neutral.append(buffers)

    def _variant_program(self, plan):
        """Specialize attention while retaining packed weights and recurrent state."""
        runner = copy.copy(self.program)
        runner.plan = plan
        runner.plan_sha = hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        # A different cut can reuse a launch index with a different spill extent.
        runner.buffers = {k: v for k, v in runner.buffers.items()
                          if not (isinstance(k, str) and k.startswith("$fragments."))}
        self._bind_partials(plan, runner.buffers)
        if plan["generation"].get("cycle_schedule") or self.program.plan["generation"].get("cycle_schedule"):
            return CompiledProgram(plan, runner.buffers, self.device, packet_source=self.program)
        runner.graph = None
        runner.libraries = dict(runner.libraries)
        if plan["generation"]["attention_link"] == "queue":
            from inst_ready import Library

            queued = [m for m in plan["macros"] if macro_provider(m) == "ready"]
            lib = runner.libraries["ready"] = Library(queued, plan["model"], 1, self.capacity)
        else:
            donors = [m for m in plan["macros"] if macro_provider(m) == "donor"]
            lib = runner.libraries["donor"] = lower.compile_many(donors, plan["model"], 1, self.capacity)
        # A cut can add or remove macros. Match the unaffected calls by
        # their instruction sequence and operands, never by a shifted ID.
        changed = {"attn_chunk", "attn_merge", "ready_group", "rope", "fragment"}
        def stable(m):
            return {k: v for k, v in m.items() if k not in ("id", "incoming")}
        old = [m for m in self.program.plan["macros"] if m["kind"] not in changed]
        new = [m for m in plan["macros"] if m["kind"] not in changed]
        reuse = {}
        for original, m in zip(old, new, strict=True):
            if stable(original) != stable(m):
                raise ValueError("KV variants must preserve the surrounding program")
            reuse[m["id"]] = original["id"]
        calls = dict(zip(self.program.order, self.program.calls, strict=True))
        runner.macros = list(plan["macros"])
        runner._bind_values(runner.buffers)
        cycle = self.program.plan["generation"].get("cycle")
        if cycle:
            calls[cycle["seed"]] = self.program._seed
        runner.order = [m["id"] for m in runner.macros]
        runner.edge_counts = Counter(e["transport"] for m in runner.macros for e in m["incoming"])
        runner.calls = [partial(lib.run, m, runner.buffers) if m["kind"] in changed
                        else calls[reuse[m["id"]]] for m in runner.macros]
        runner._bind_cycle()
        return runner

    def _capture(self, replay_block, eos_token_ids):
        generation = self.plan["generation"]
        bodies = [self.program]
        ends = []
        if generation["kv_dispatch"] == "graph":
            variants = {}
            for region in generation["kv_regions"][1:]:
                ends.append(region["start"] - 1)
                key = json.dumps({k: v for k, v in region.items() if k != "start"}, sort_keys=True)
                if key in variants:
                    bodies.append(variants[key])
                    continue
                plan = compile_generation(self.model.config.to_dict(), self.capacity,
                                          token_link=generation["token_link"],
                                          kv_policy=dict(dispatch="graph", regions=[[1, region["name"]]],
                                                         projection_choices=generation.get("projection_choices"),
                                                         cycle_schedule=generation.get("cycle_schedule"),
                                                         mappings={region["name"]: region["mapping"]}
                                                         if "mapping" in region else {},
                                                         composition={region["name"]: region["placement"]}
                                                         if "placement" in region else {}),
                                          attention_link=generation["attention_link"])
                variants[key] = self._variant_program(plan)
                bodies.append(variants[key])
        ends.append(self.capacity)
        self._clear_partials()
        # Warm the same valid position before each capture. Each real request
        # overwrites that position or masks it.
        for body in dict.fromkeys(bodies):
            self.cursor.zero_()
            self.tokens.zero_()
            self.rotary_row.copy_(self.rotary[0])
            body.capture(replay=False)
        self._launch = self.program.libraries["misc"].lib.launch_decode_steps
        self._launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        self._launch.restype = ctypes.c_int
        self._stream_ptr = self.stream.cuda_stream
        self.replay_block = replay_block
        library = self.program.libraries["misc"].lib
        release = library.release_decode_block
        release.argtypes = [ctypes.c_void_p]
        ptr = ctypes.c_void_p
        upload = library.upload_decode_graph
        upload.argtypes = [ptr, ptr]

        def build_graph(fn, arguments):
            graph = ptr()
            with torch.cuda.device(self.device):
                rc = fn(*arguments, ctypes.byref(graph))
            if rc:
                raise RuntimeError(f"{fn.__name__} returned CUDA error {rc}")
            weakref.finalize(self, release, graph)
            with torch.cuda.device(self.device):
                rc = upload(graph, self._stream_ptr)
            if rc:
                raise RuntimeError(f"Uploading decode graph returned CUDA error {rc}")
            return graph

        self._bodies = []
        bundles = {}
        for end, body in zip(ends, bodies, strict=True):
            if body in bundles:
                self._bodies.append((end, body, bundles[body]))
                continue
            bundle = body.graph.raw_cuda_graph_exec()
            if replay_block > 1:
                build = library.build_decode_block
                build.argtypes = [ptr, ctypes.c_int, ctypes.POINTER(ptr)]
                bundle = build_graph(build, [body.graph.raw_cuda_graph(), replay_block])
            bundles[body] = bundle
            self._bodies.append((end, body, bundle))
        self._bundle_exec = self._bodies[0][2]
        self._loop_exec = None
        if eos_token_ids:
            eos = sorted(set(eos_token_ids))
            if any(type(i) is not int or not 0 <= i < self.model.config.vocab_size for i in eos):
                raise ValueError("Invalid EOS token ID")
            self._stop_limit = self.max_context
            self._stop = torch.tensor([self._stop_limit, 0, *eos], dtype=torch.int32, device=self.device)
            build = library.build_decode_loop
            build.argtypes = [ptr, ptr, ctypes.c_int, ptr, ptr, ptr, ctypes.c_int, ctypes.POINTER(ptr)]

            def loop(sequence, boundaries):
                steps = (ptr * len(sequence))(*(b.graph.raw_cuda_graph() for b in sequence))
                limits = (ctypes.c_int * len(boundaries))(*boundaries)
                return build_graph(build, [steps, limits, len(sequence), self.cursor.data_ptr(),
                                           self.tokens.data_ptr(), self._stop.data_ptr(), len(eos)])

            self._loop_exec = loop(bodies, ends)
            # The host already knows the cursor and request cap. One reusable
            # WHILE per distinct body avoids evaluating unrelated conditions
            # without specializing a graph for every output length.
            self._local_loops = {body: loop([body], [self.capacity]) for body in bundles} if len(bodies) > 1 else {}

    def _decode_loop(self, start, limit):
        if self._local_loops:
            for end, body, _ in self._bodies:
                if start < end:
                    if limit <= end:
                        return self._local_loops[body]
                    break
        return self._loop_exec

    def _clear_partials(self):
        for partial, moments in self._neutral:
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
        limit = start + count
        loop = self._decode_loop(start, limit)
        with self._on_stream():
            if timing_events:
                timing_events[0].record(self.stream)
            if count:
                if limit != self._stop_limit:
                    self._stop[:1].fill_(limit)
                    self._stop_limit = limit
                rc = self._launch(loop, loop, 1, self._stream_ptr, 1)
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
        # The host already knows the exact range. Submit each intersection
        # without a cursor readback, including non-multiple replay tails.
        pos = start
        for end, body, bundle in self._bodies:
            if pos >= start + count:
                break
            if pos >= end:
                continue
            steps = min(end, start+count) - pos
            if steps == 1:
                body.graph.replay()
            else:
                rc = self._launch(body.graph.raw_cuda_graph_exec(), bundle, self.replay_block, self._stream_ptr, steps)
                if rc:
                    self.next_position = None
                    raise RuntimeError(f"Submitting decode graphs returned CUDA error {rc}")
            pos += steps
        result = self.history.narrow(0, start, count)
        return result.clone() if copy else result
