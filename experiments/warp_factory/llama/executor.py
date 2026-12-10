"""Lower a one-token Llama-3.1-8B action schedule to CUDA Graph nodes."""

import ctypes
from dataclasses import dataclass, replace
import hashlib
import json
import shlex
from pathlib import Path
import subprocess
import tempfile

import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
H, FF, QKV, VOCAB = 4096, 14336, 6144, 128256


@dataclass(frozen=True)
class Dense:
    name: str
    members: tuple[str, ...]
    rows: int
    cols: int
    warps: int
    splits: int
    backend: str = "mma"
    stages: int = 1
    mode: int = 0
    stripe: int = 0
    steps: int = 16
    loader: bool = False
    last_cta: bool = False

    @property
    def tile_jobs(self):
        return self.rows // 16 * self.splits


@dataclass(frozen=True)
class Policy:
    warps: int = 8
    splits: int = 1
    group_weights: bool = True
    dense_backend: str = "mma"
    residual_fusion: bool = True

    def __post_init__(self):
        if self.warps not in (4, 8) or self.splits not in (1, 2, 4, 8, 16):
            raise ValueError("Unsupported warp or K partition count")
        if self.dense_backend not in (
            "mma",
            "stream",
            "packed",
            "partitioned",
            "bulk",
            "packet",
            "torch",
        ):
            raise ValueError("Unknown dense backend")


def layer_schedule(policy, group_overrides=None):
    """Group compatible jobs with a common input, preserving their output order."""
    group_overrides = {} if group_overrides is None else group_overrides
    if (
        not isinstance(group_overrides, dict)
        or set(group_overrides) - {"qkv", "gateup"}
        or any(type(v) is not bool for v in group_overrides.values())
    ):
        raise ValueError("Group overrides must map qkv/gateup to boolean grouping decisions")
    groups = [
        ("qkv", ("q_proj", "k_proj", "v_proj"), (H, 1024, 1024), H),
        ("out", ("o_proj",), (H,), H),
        ("gateup", ("gate_proj", "up_proj"), (FF, FF), H),
        ("down", ("down_proj",), (H,), FF),
    ]
    plan = []
    for name, members, sizes, cols in groups:
        jobs = (
            [(members, sum(sizes))]
            if group_overrides.get(name, policy.group_weights)
            else [((member,), rows) for member, rows in zip(members, sizes)]
        )
        for jobs_members, rows in jobs:
            plan.append(
                Dense(
                    name,
                    jobs_members,
                    rows,
                    cols,
                    policy.warps,
                    policy.splits,
                    policy.dense_backend,
                )
            )
    return tuple(plan)


def build_library(arch="sm_90a"):
    import fcntl
    import os

    p = ctypes.c_void_p
    i = ctypes.c_int
    f = ctypes.c_float
    source = HERE / "actions.cu"
    generated = ROOT / "build/generated/dae"
    if not (generated / "compute_opcode_order.inc").exists():
        raise RuntimeError("Generate VDCores opcode includes with make pyext first")
    flags = [
        "-O3",
        "-std=c++20",
        "-DNDEBUG",
        "-Xcompiler=-fPIC",
        f"-arch={arch}",
        "-Iinclude",
        "-Iinclude/dae",
        "-Ibuild/generated",
    ]
    compiler = subprocess.check_output(["nvcc", "--version"], text=True)
    # Let the compiler enumerate the actual translation unit, including all
    # generated VM opcode files, CuTe/CCCL, CUDA toolkit, and host headers.
    make_deps = subprocess.check_output(
        ["nvcc", *flags, "-M", "-MT", "actions", str(source)], cwd=ROOT, text=True
    )
    paths = sorted(
        {
            (ROOT / p).resolve()
            for p in shlex.split(make_deps.split(":", 1)[1].replace(chr(92) + chr(10), " "))
        }
    )
    inputs = {
        (str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in paths
    }
    receipt = dict(compiler=compiler, flags=flags, sources=inputs)
    key = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest()[:24]
    directory = ROOT / "build" / "warp_factory"
    directory.mkdir(parents=True, exist_ok=True)
    so = directory / f"llama-{key}.so"
    manifest = so.with_suffix(".build.json")
    with (directory / f"llama-{key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not so.exists() or not manifest.exists():
            with tempfile.TemporaryDirectory(dir=directory) as staging:
                dest = Path(staging) / so.name
                subprocess.run(
                    ["nvcc", *flags, "-shared", str(source), "-o", str(dest)], cwd=ROOT, check=True
                )
                if any(
                    hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest
                    for path, digest in inputs.items()
                ):
                    return build_library(arch)
                receipt["library_sha256"] = hashlib.sha256(dest.read_bytes()).hexdigest()
                output = Path(staging) / manifest.name
                output.write_text(json.dumps(receipt, indent=2) + "\n")
                os.replace(dest, so)
                os.replace(output, manifest)
    lib = ctypes.CDLL(str(so))
    signatures = {
        "pack": [p, p, i, i, i, p],
        "project": [p, p, p, p, p, i, i, i, i, i, i, p],
        "norm": [p, p, p, i, f, i, p],
        "fixed_norm": [p, p, p, i, f, i, i, p],
        "rope": [p, p, p, p, p, p, i, i, p],
        "attention": [p, p, p, p, i, i, p],
        "gate": [p, p, i, i, p],
        "collect_norm": [p, p, p, p, p, i, i, f, i, p],
    }
    for name, args in signatures.items():
        method = getattr(lib, f"wf_{name}")
        method.restype = i
        method.argtypes = args
    return lib


class WeightPlanes(ctypes.Structure):
    _fields_ = [("ptr", ctypes.c_void_p * 4), ("bytes", ctypes.c_size_t * 4)]

    @classmethod
    def from_weight(cls, weight):
        planes = (
            [weight]
            if torch.is_tensor(weight)
            else [weight.low, weight.codes, weight.exceptions, weight.fallback]
        )
        ptr = (ctypes.c_void_p * 4)(*(p.data_ptr() for p in planes))
        sizes = (ctypes.c_size_t * 4)(*(p.nbytes for p in planes))
        return cls(ptr, sizes)


class DecodeProgram:
    """Fixed-position graph for independent requests with externally seeded K/V.

    Each input cache has HF layout [batch,8,position,128]. Replays overwrite
    only the last position, so different current token IDs can use one graph.
    """

    # Standalone shape tuners create an unpacked-input probe without a checkpoint.
    gate_b_fragments = False
    lane_repair = False
    planar_lane_repair = False
    norm_b_qkv = False

    @torch.inference_mode()
    def __init__(
        self,
        model,
        cached_keys,
        cached_values,
        position,
        *,
        policy=Policy(),
        library=None,
        tuning=None,
        attention="local",
        fuse_gate=False,
        pdl=False,
        prefetch_out=0,
        rotary_prefetch_percent=0,
        profile_layer=None,
        collect_norm=False,
        norm_threads=0,
        pdl_lead=0,
        stage_norm=False,
        fp32_norm=False,
        early_qkv=False,
        gate_b_fragments=False,
        attention_shape=None,
        attention_b_fragments=False,
        gate_stages=0,
        lane_repair=False,
        planar_lane_repair=False,
        argmax_chunk=0,
        norm_fragments="none",
    ):
        self.lib = library or build_library()
        self.argmax_chunk = argmax_chunk
        if argmax_chunk and argmax_chunk not in (256,1024,2048,4096,8192):
            raise ValueError("Unexpected argmax tile width")
        self.policy = policy
        self.gate_b_fragments = gate_b_fragments
        self.fuse_gate = fuse_gate
        self.lane_repair = lane_repair
        self.planar_lane_repair = planar_lane_repair
        self.gate_stages = gate_stages
        self.norm_b_gate = norm_fragments in ("gate","both")
        self.norm_b_qkv = norm_fragments in ("qkv","both")
        if norm_fragments != "none" and ((not stage_norm and not fp32_norm) or collect_norm or norm_fragments not in ("gate","qkv","both")):
            raise ValueError("MMA B operands require a normalization kernel with a fragment writer")
        if self.norm_b_gate and not gate_stages:
            raise ValueError("A normalized MMA B Gate/Up operand requires fixed gate lookahead")
        if gate_stages and (not fuse_gate or pdl_lead):
            raise ValueError("Fixed Gate/Up requires fusion and zero register lead across PDL")
        self.pdl = pdl
        self.early_qkv = early_qkv
        self.pdl_lead = pdl_lead
        if pdl_lead not in (0, 1, 4, 8) or (pdl_lead and not pdl):
            raise ValueError("Select 0, 1, 4 or 8 register-live fragments per PDL warp")
        self.prefetch_out = prefetch_out
        self.rotary_prefetch_percent = rotary_prefetch_percent
        if rotary_prefetch_percent and (attention=="fused-rope" or prefetch_out):
            raise ValueError("Rotary output-weight prefetch needs its own standalone rotary stage")
        self.collect_norm = collect_norm
        self.norm_threads = norm_threads
        self.stage_norm = stage_norm
        self.fp32_norm = fp32_norm
        if fp32_norm:
            if norm_threads not in (0,256) or stage_norm or collect_norm:
                raise ValueError("The FP32 fragment norm uses a standalone 256-thread CTA")
            import packed
            self.fp32_lib=packed.load_library("rms_fp32")
            p,i=ctypes.c_void_p,ctypes.c_int
            self.fp32_lib.wf_rms_fp32.argtypes=[p,p,p,i,ctypes.c_float,i,i,p]
        if (
            norm_threads not in (0, 128, 256, 512)
            or (norm_threads > 128 and collect_norm)
            or (stage_norm and norm_threads != 128)
        ):
            raise ValueError(
                "Select a standalone 256/512-thread RMS or original-precision collect/RMS"
            )
        self.profile_layer = profile_layer
        if profile_layer is not None and (not 0 <= profile_layer < 32 or pdl or early_qkv):
            raise ValueError("Layer timing requires a layer in 0..31 and ordinary stream edges")
        self.phase_markers = {}
        if self.pdl and not self.fuse_gate:
            raise ValueError("PDL requires the fused Gate/Up consumer")
        if tuple(
            getattr(model.config, name)
            for name in (
                "hidden_size",
                "intermediate_size",
                "num_hidden_layers",
                "num_attention_heads",
                "num_key_value_heads",
                "vocab_size",
            )
        ) != (H, FF, 32, 32, 8, VOCAB):
            raise ValueError("Expected Llama-3.1-8B dimensions")
        if len(cached_keys) != 32 or len(cached_values) != 32 or not 1 <= position <= 510:
            raise ValueError("Expected 32 layer caches with 1..510 prefix tokens")
        self.batch = cached_keys[0].shape[0]
        if not 1 <= self.batch <= 8:
            raise ValueError("Expected 1..8 independent rows")
        self.device = model.model.embed_tokens.weight.device
        if self.device.type != "cuda" or model.dtype != torch.bfloat16:
            raise ValueError("Expected a BF16 CUDA checkpoint")
        for cache in [*cached_keys, *cached_values]:
            if (
                cache.shape != (self.batch, 8, position, 128)
                or cache.dtype != torch.bfloat16
                or cache.device != self.device
            ):
                raise ValueError("Unexpected KV cache shape, dtype or device")
        self.seq = position + 1
        self.norm_backend = None
        if norm_threads > 128 and not fp32_norm:
            import importlib.util

            donor = HERE.parent / "donors" / "flashinfer_norm.py"
            spec = importlib.util.spec_from_file_location("wf_flashinfer_norm", donor)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.norm_backend = module.FlashInferNorm(norm_threads, device=self.device)
        self.attention_backend = None
        self.fused_rope = attention == "fused-rope"
        self.attention_b_fragments = attention_b_fragments
        if attention_b_fragments and not (self.fused_rope and attention_shape):
            raise ValueError("Direct attention B fragments require a shaped fused rotary donor")
        if attention_shape and not self.fused_rope:
            raise ValueError("A custom attention geometry requires the fused rotary donor")
        if attention != "local":
            import importlib.util

            torch_backend = attention in ("torch-flash", "torch-cudnn")
            donor = (
                HERE.parent
                / "donors"
                / ("torch_attention.py" if torch_backend else "flashinfer_decode.py")
            )
            spec = importlib.util.spec_from_file_location("wf_flashinfer", donor)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            backend = module.TorchDecodeAttention if torch_backend else module.FlashInferDecode
            shape_args = {"shape": attention_shape,"out_fragments": attention_b_fragments} if attention_shape else {}
            self.attention_backend = backend(
                self.batch,
                self.seq,
                mode="chunk" if self.fused_rope else attention,
                device=self.device,
                **shape_args,
            )
        self.model = model
        tuning = tuning or {}

        def tuned(action):
            shape = f"{action.rows}x{action.cols}"
            selected = tuning.get(f"{action.name}:{shape}", tuning.get(shape, {}))
            warps = selected.get("warps", action.warps)
            splits = selected.get("splits", action.splits)
            backend = selected.get("backend", action.backend)
            replace(
                policy, warps=warps, splits=splits, dense_backend=backend
            )  # validate external tuning records
            stages = selected.get("stages", action.stages)
            if stages not in (1, 4):
                raise ValueError("Unsupported number of projection preload stages")
            mode = selected.get("mode", action.mode)
            stripe = selected.get("stripe", action.stripe)
            if mode not in (0, 1, 2) or stripe not in (0, 8):
                raise ValueError("Expected packed mode 0, 1 or 2 and stripe 0 or 8")
            steps = selected.get("steps", action.steps)
            last_cta = selected.get("last_cta", action.last_cta)
            if type(last_cta) is not bool or (last_cta and (backend != "partitioned" or splits == 1)):
                raise ValueError("Last-arrival collection requires a partitioned split-K projection")
            loader = selected.get("loader", action.loader)
            if type(loader) is not bool or (loader and backend != "bulk"):
                raise ValueError("A dedicated loader warp requires the bulk backend")
            if backend == "bulk" and (
                mode or stripe or steps not in (8, 16, 32) or action.cols % (16 * splits * steps)
            ):
                raise ValueError("Bulk delivery requires planar weights and aligned K partitions")
            return replace(
                action,
                warps=warps,
                splits=splits,
                backend=backend,
                stages=stages,
                mode=mode,
                stripe=stripe,
                steps=steps,
                loader=loader,
                last_cta=last_cta,
            )

        self.plan = tuple(tuned(a) for a in layer_schedule(policy, tuning.get("groups")))
        if self.norm_b_qkv and any(a.backend not in ("partitioned","packed","packet") for a in self.plan if a.name=="qkv"):
            raise ValueError("A normalized MMA B QKV operand requires an encoded register projection")
        if gate_b_fragments and (
            not fuse_gate
            or any(
                a.backend not in ("packed", "partitioned", "packet")
                for a in self.plan
                if a.name == "down"
            )
        ):
            raise ValueError(
                "A Gate/Up MMA B result requires fused Gate/Up and a packed Down consumer"
            )
        if early_qkv:
            qkv = [a for a in self.plan if a.name == "qkv"]
            if len(qkv) != 1 or qkv[0].backend != "bulk":
                raise ValueError("Early QKV requires one grouped bulk-delivery QKV projection")
        if self.attention_b_fragments and any(a.backend not in ("packet","partitioned") for a in self.plan if a.name=="out"):
            raise ValueError("Direct attention B fragments require a packet or partitioned output projection")
        self.head = tuned(
            Dense("lm_head", ("lm_head",), VOCAB, H, policy.warps, 1, policy.dense_backend)
        )
        self.layer_gate = {}
        overrides = tuning.get("gate_by_layer", {})
        if overrides and (not self.fuse_gate or not gate_stages):
            raise ValueError("Layer-specific gates require fixed unsplit Gate/Up")
        if self.fuse_gate:
            action = next(a for a in self.plan if a.name == "gateup")
            if gate_stages and (
                gate_stages not in (1, 2, 4, 8)
                or action.splits != 1
                or action.backend not in ("packed", "packet")
            ):
                raise ValueError("Fixed Gate/Up requires one K partition and encoded operands")
            if action.backend == "packet" and gate_stages not in (4, 8):
                raise ValueError("Paired packet Gate/Up requires lookahead 4 or 8")
            if (
                len(action.members) != 2
                or action.backend not in ("mma", "packed", "packet")
                or action.stages != 1
                or action.mode
                or action.stripe
            ):
                raise ValueError(
                    "Fused Gate/Up expects grouped direct MMA or planar packed delivery at stage 1"
                )
            for key, override in overrides.items():
                layer = int(key)
                if str(layer) != key or not 0 <= layer < 32:
                    raise ValueError("Gate override must name layer 0..31")
                backend = override["backend"]
                warps = override["warps"]
                depth = override["depth"]
                if (set(override) != {"backend","warps","depth"} or backend not in ("packed","packet")
                        or warps not in (4,8) or depth not in (1,2,4,8)
                        or (backend=="packet" and depth<4)):
                    raise ValueError(f"Unsupported layer {layer} gate override")
                self.layer_gate[layer] = (replace(action, backend=backend,warps=warps),depth)
            import packed

            p, i = ctypes.c_void_p, ctypes.c_int
            self.lib.wf_gate_project.argtypes = [p, packed.View, p, p, p, i, i, i, i, i, i, p]
            self.empty_view = packed.View()
            self.lib.wf_fixed_gate.argtypes = [p, packed.View, p, p, i, i, i, i, i, p]
        self.packed = None
        if any(
            a.backend in ("packed", "partitioned", "bulk", "packet")
            for a in (*self.plan, self.head)
        ):
            import packed

            self.packed = packed
            self.packed_lib = packed.build_library()
        if any(a.backend == "packet" for a in (*self.plan, self.head)) or any(a.backend=="packet" for a,_ in self.layer_gate.values()):
            import packed_packet

            self.packet = packed_packet
            self.packet_lib = packed_packet.build_library()
        if any(a.backend == "bulk" for a in (*self.plan, self.head)):
            import bulk

            self.bulk = bulk
            self.bulk_lib = bulk.build_library()
        if any(a.backend == "partitioned" for a in (*self.plan, self.head)):
            import partitioned

            self.partitioned = partitioned
            partitioned.bind(self.lib)
        if self.collect_norm and not any(
            a.name in ("out", "down") and a.backend == "packed" and a.splits > 1 for a in self.plan
        ):
            raise ValueError(
                "Collect/RMS fusion requires at least one split-K packed residual projection"
            )
        self.graph = None
        self.ids = torch.empty(self.batch, dtype=torch.long, device=self.device)
        if self.argmax_chunk:
            self.argmax_scratch = self.empty((self.batch,(VOCAB+argmax_chunk-1)//argmax_chunk),torch.int64)
            p,i = ctypes.c_void_p,ctypes.c_int
            self.lib.wf_argmax.argtypes = [p,p,p,i,i,i,p]
        self.keys = self.empty((32, self.batch, 8, self.seq, 128))
        self.values = torch.empty_like(self.keys)
        for l in range(32):
            self.keys[l, :, :, :position].copy_(cached_keys[l])
            self.values[l, :, :, :position].copy_(cached_values[l])
        positions = torch.tensor([[position]], device=self.device)
        cs, sn = model.model.rotary_emb(self.empty((1,)), positions)
        self.cos, self.sin = cs.flatten().contiguous(), sn.flatten().contiguous()
        self.weights = []
        for index, layer in enumerate(model.model.layers):
            per_layer = []
            for action in self.plan:
                if action.name=="gateup" and index in self.layer_gate:
                    action=self.layer_gate[index][0]
                matrices = []
                for name in action.members:
                    owner = (
                        layer.mlp
                        if name in ("gate_proj", "up_proj", "down_proj")
                        else layer.self_attn
                    )
                    matrices.append(getattr(owner, name).weight)
                if self.fuse_gate and action.name == "gateup":
                    matrices = [
                        torch.stack([m.view(-1, 8, H) for m in matrices], dim=1).reshape(2 * FF, H)
                    ]
                per_layer.append(
                    self.prepare_weight(
                        matrices,
                        action.backend,
                        action.mode,
                        action.stripe,
                        action.splits,
                        action.warps,
                    )
                )
            self.weights.append(per_layer)
        self.configure_rotary_prefetch(rotary_prefetch_percent)
        if prefetch_out:
            if any(a.name == "out" and a.backend in ("partitioned", "packet") for a in self.plan):
                raise ValueError("Side-stream prefetch currently supports up to four weight planes")
            if not 1 <= prefetch_out <= 1024:
                raise ValueError("Expected 1..1024 prefetch CTAs")
            self.lib.wf_prefetch.argtypes = [
                ctypes.POINTER(WeightPlanes),
                ctypes.c_int,
                ctypes.c_void_p,
            ]
            self.preload_stream = torch.cuda.Stream(device=self.device)
            out_idx = next(i for i, a in enumerate(self.plan) if a.name == "out")
            self.out_planes = [WeightPlanes.from_weight(ws[out_idx]) for ws in self.weights]
        self.lm_head = self.prepare_weight(
            [model.lm_head.weight],
            self.head.backend,
            self.head.mode,
            self.head.stripe,
            self.head.splits,
            self.head.warps,
        )
        last_rows = max((a.rows for a in (*self.plan,self.head) if a.last_cta),default=0)
        if last_rows:
            self.retirement_counts = torch.zeros(last_rows//16,device=self.device,dtype=torch.int32)
        self.partial = self.empty(
            (max(a.rows * a.splits for a in (*self.plan, self.head)) * self.batch,),
            dtype=torch.float32,
        )

    def configure_rotary_prefetch(self, percent):
        if not 0 <= percent <= 100:
            raise ValueError("Expected a rotary prefetch coverage percentage in 0..100")
        self.rotary_prefetch_percent = percent
        if percent:
            import rope_prefetch
            p, i = ctypes.c_void_p, ctypes.c_int
            self.lib.wf_rope_prefetch.argtypes = [p,p,p,p,p,p,i,i,ctypes.POINTER(rope_prefetch.Ranges),p]
            idx = next(i for i,a in enumerate(self.plan) if a.name=="out")
            self.rotary_ranges = [rope_prefetch.from_weight(ws[idx],percent) for ws in self.weights]
        else:
            self.rotary_ranges = []

    def empty(self, shape, dtype=torch.bfloat16):
        return torch.empty(shape, dtype=dtype, device=self.device)

    def call(self, name, *args):
        method = getattr(self.lib, f"wf_{name}")
        stream = torch.cuda.current_stream(self.device).cuda_stream
        err = method(*(x.data_ptr() if torch.is_tensor(x) else x for x in args), stream)
        if err:
            raise RuntimeError(f"{name} launch failed with CUDA error {err}")

    def prepare_weight(self, matrices, backend="mma", mode=0, stripe=0, splits=1, warps=8):
        joined = torch.cat(matrices, dim=0) if len(matrices) > 1 else matrices[0]
        if backend == "torch":
            return joined
        rows, cols = joined.shape
        packed = torch.empty_like(joined)
        self.call(
            "pack",
            joined,
            packed,
            rows,
            cols,
            8 if backend == "stream" else stripe if backend == "packed" else 0,
        )
        if backend=="packed" and mode==0 and self.planar_lane_repair:
            import packed_packet
            return packed_packet.prepare_planar_from_dense(self.packed_lib,packed,stripe=stripe)
        if backend == "packet":
            return self.packet.prepare_from_dense(self.packed_lib, packed, warps,lane_repair=self.lane_repair)
        if backend in ("packed", "partitioned", "bulk"):
            encoded = self.packed.prepare(self.packed_lib, packed, mode=mode, stripe=stripe)
            return (
                self.partitioned.prepare(encoded, cols, splits)
                if backend == "partitioned"
                else encoded
            )
        return packed

    def norm(self, x, w, *, trigger=False, fragments=False):
        out = self.empty((1 if self.batch==1 else 8,H)) if fragments else torch.empty_like(x)
        if self.fp32_norm:
            err=self.fp32_lib.wf_rms_fp32(x.data_ptr(),w.data_ptr(),out.data_ptr(),self.batch,
                                          self.model.config.rms_norm_eps,int(fragments),int(trigger),
                                          torch.cuda.current_stream(self.device).cuda_stream)
            if err:
                raise RuntimeError(f"FP32 RMS launch failed with CUDA error {err}")
            return out
        if self.norm_threads == 128:
            self.call(
                "fixed_norm",
                x,
                w,
                out,
                self.batch,
                self.model.config.rms_norm_eps,
                int(trigger),
                2 if fragments else int(self.stage_norm),
            )
        elif self.norm_backend is None:
            self.call("norm", x, w, out, self.batch, self.model.config.rms_norm_eps, int(trigger))
        else:
            self.norm_backend.run(x, w, out, self.model.config.rms_norm_eps, trigger=trigger)
        return out

    def dense(self, action, w, x, residual=None):
        if action.backend == "torch":
            out = torch.mm(x, w.T)
            return out + residual if residual is not None else out
        out = self.empty((self.batch, action.rows))
        fused = residual if self.policy.residual_fusion else None
        b_layout = ((self.gate_b_fragments and action.name=="down") or
                    (self.norm_b_qkv and action.name=="qkv") or
                    (self.attention_b_fragments and action.name=="out"))
        if action.backend == "partitioned":
            self.call(
                "partitioned",
                ctypes.byref(w.view()),
                x,
                out,
                self.partial,
                fused,
                action.rows,
                action.cols,
                self.batch,
                action.warps,
                action.splits,
                action.stages,
                int(b_layout),
                self.retirement_counts if action.last_cta else None,
            )
        elif action.backend == "packet":
            self.packet.run(
                self.packet_lib,
                w,
                x,
                out,
                self.partial,
                fused,
                action.rows,
                action.cols,
                self.batch,
                action.splits,
                prefetch=2,
                b_layout=b_layout,
            )
        elif action.backend == "bulk":
            self.bulk.project(
                self.bulk_lib,
                w,
                x,
                out,
                self.partial,
                fused,
                action.rows,
                action.cols,
                self.batch,
                action.warps,
                action.splits,
                action.steps,
                early=self.early_qkv and action.name == "qkv",
                loader=action.loader,
            )
        elif action.backend == "packed":
            self.packed.project(
                self.packed_lib,
                w,
                x,
                out,
                self.partial,
                fused,
                action.rows,
                action.cols,
                self.batch,
                action.warps,
                action.splits,
                action.stages,
                b_layout=b_layout,
            )
        else:
            self.call(
                "project",
                w,
                x,
                out,
                self.partial,
                fused,
                action.rows,
                action.cols,
                self.batch,
                action.warps,
                action.splits,
                int(action.backend == "stream"),
            )
        if fused is None and residual is not None:
            return out + residual
        return out

    def retire_norm(self, action, weight, source, residual, affine, trigger):
        if not (self.collect_norm and action.backend == "packed" and action.splits > 1):
            return self.dense(action, weight, source, residual), None
        hidden, normalized = torch.empty_like(residual), torch.empty_like(residual)
        self.packed.project(
            self.packed_lib,
            weight,
            source,
            hidden,
            self.partial,
            None,
            action.rows,
            action.cols,
            self.batch,
            action.warps,
            action.splits,
            action.stages,
            defer_collect=True,
            b_layout=self.gate_b_fragments and action.name == "down",
        )
        self.call(
            "collect_norm",
            self.partial,
            residual,
            affine,
            hidden,
            normalized,
            self.batch,
            action.splits,
            self.model.config.rms_norm_eps,
            int(trigger),
        )
        return hidden, normalized

    def body(self):
        x = torch.index_select(self.model.model.embed_tokens.weight, 0, self.ids)
        next_norm = None
        for index, layer in enumerate(self.model.model.layers):

            def mark(phase):
                if index == self.profile_layer:
                    if phase not in self.phase_markers:
                        self.phase_markers[phase] = torch.cuda.Event(
                            enable_timing=True, external=True
                        )
                    self.phase_markers[phase].record()

            mark("start")
            kv = self.keys[index], self.values[index]
            actions = iter(zip(self.plan, self.weights[index]))

            def projections(stage, source, residual=None):
                count = sum(a.name == stage for a in self.plan)
                results = []
                for _ in range(count):
                    action, weight = next(actions)
                    assert action.name == stage
                    results.append(self.dense(action, weight, source, residual))
                return results[0] if count == 1 else torch.cat(results, dim=1)

            n = (
                self.norm(x, layer.input_layernorm.weight, trigger=self.early_qkv,fragments=self.norm_b_qkv)
                if next_norm is None
                else next_norm
            )
            mark("input_norm")
            joined = projections("qkv", n)
            mark("qkv")
            if self.prefetch_out:
                # The independent side stream warms immutable output-projection
                # weights while the main stream rotates Q/K and computes attention.
                main = torch.cuda.current_stream(self.device)
                self.preload_stream.wait_stream(main)
                with torch.cuda.stream(self.preload_stream):
                    self.call("prefetch", ctypes.byref(self.out_planes[index]), self.prefetch_out)
            a = self.empty((8 if self.attention_b_fragments and self.batch>1 else self.batch, H))
            if self.fused_rope:
                self.attention_backend.run_fused_rope(joined, self.cos, self.sin, *kv, a)
            else:
                q = torch.empty_like(a)
                if self.rotary_prefetch_percent:
                    self.call("rope_prefetch",joined,self.cos,self.sin,q,*kv,self.batch,self.seq,
                              ctypes.byref(self.rotary_ranges[index]))
                else:
                    self.call("rope", joined, self.cos, self.sin, q, *kv, self.batch, self.seq)
                mark("rope_and_cache")
                if self.attention_backend is None:
                    self.call("attention", q, *kv, a, self.batch, self.seq)
                else:
                    a = self.attention_backend.run(q, *kv, a)
            if self.prefetch_out:
                main.wait_stream(self.preload_stream)
            mark("attention")
            out_action, out_weight = next(actions)
            assert out_action.name == "out"
            x, n = self.retire_norm(
                out_action, out_weight, a, x, layer.post_attention_layernorm.weight, self.pdl
            )
            mark("output")
            if n is None:
                n = self.norm(x, layer.post_attention_layernorm.weight, trigger=self.pdl,fragments=self.norm_b_gate)
            mark("post_attention_norm")
            storage_rows = 8 if self.gate_b_fragments and self.batch > 1 else self.batch
            z = self.empty((storage_rows, FF))
            if self.fuse_gate:
                action, weight = next(actions)
                assert action.name == "gateup"
                action, gate_depth = self.layer_gate.get(index,(action,self.gate_stages))
                raw = torch.is_tensor(weight)
                if gate_depth:
                    buf = weight.packets if action.backend == "packet" else None
                    self.call(
                        "fixed_gate",
                        buf,
                        weight.view(),
                        n,
                        z,
                        self.batch,
                        action.warps,
                        gate_depth,
                        int(self.pdl),
                        int(self.gate_b_fragments) | int(self.norm_b_gate)<<1,
                    )
                else:
                    self.call(
                        "gate_project",
                        weight if raw else None,
                        self.empty_view if raw else weight.view(),
                        n,
                        z,
                        self.partial,
                        self.batch,
                        action.warps,
                        action.splits,
                        int(self.pdl),
                        self.pdl_lead,
                        int(self.gate_b_fragments),
                    )
            else:
                g = projections("gateup", n)
                mark("gate_up")
                self.call("gate", g, z, self.batch, FF)
            mark("gate_up_silu" if self.fuse_gate else "silu")
            down_action, down_weight = next(actions)
            assert down_action.name == "down"
            affine = (
                self.model.model.layers[index + 1].input_layernorm.weight
                if index + 1 < len(self.weights)
                else self.model.model.norm.weight
            )
            x, next_norm = self.retire_norm(
                down_action,
                down_weight,
                z,
                x,
                affine,
                self.early_qkv and index + 1 < len(self.weights),
            )
            mark("down")
        self.hidden = x
        self.normalized = (
            self.norm(x, self.model.model.norm.weight) if next_norm is None else next_norm
        )
        self.logits = self.dense(self.head, self.lm_head, self.normalized)
        if self.argmax_chunk:
            self.tokens = torch.empty_like(self.ids)
            self.call("argmax",self.logits,self.argmax_scratch,self.tokens,VOCAB,self.batch,self.argmax_chunk)
        else:
            self.tokens = self.logits.argmax(dim=-1)

    @torch.inference_mode()
    def capture(self, token_ids):
        if self.graph is not None:
            raise RuntimeError("Already captured")
        self.ids.copy_(token_ids)
        self.body()
        torch.cuda.synchronize(self.device)
        self.graph = torch.cuda.CUDAGraph(keep_graph=self.pdl or self.early_qkv)
        with torch.cuda.graph(self.graph):
            self.body()
        if self.pdl or self.early_qkv:
            expected = 32 * (int(self.pdl) + int(self.early_qkv))
            count = ctypes.c_int()
            self.lib.wf_graph_pdl_edges.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
            err = self.lib.wf_graph_pdl_edges(self.graph.raw_cuda_graph(), ctypes.byref(count))
            if err or count.value != expected:
                raise RuntimeError(
                    f"Expected {expected} programmatic graph dependencies, got {count.value} (CUDA {err})"
                )
            self.pdl_edges = count.value
        self.graph.replay()

    @torch.inference_mode()
    def run(self, token_ids):
        if self.graph is None:
            self.capture(token_ids)
        else:
            self.ids.copy_(token_ids)
            self.graph.replay()
        return self.logits


class PersistentParams(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_void_p)
        for name in (
            "weights",
            "embed",
            "norm_w",
            "head_w",
            "cosine",
            "sine",
            "ids",
            "keys",
            "values",
            "hidden",
            "normalized",
            "qkv",
            "q",
            "attn",
            "gateup",
            "gated",
            "logits",
            "tokens",
            "partial",
            "maxima",
        )
    ] + [
        ("batch", ctypes.c_int),
        ("seq", ctypes.c_int),
        ("eps", ctypes.c_float),
        ("splits", ctypes.c_int * 5),
        ("cursors", ctypes.c_void_p),
        ("queue_mask", ctypes.c_int),
        ("chunk", ctypes.c_int),
    ]


class PersistentProgram(DecodeProgram):
    """One cooperative kernel owns all layer, cache, and token-selection actions."""

    def __init__(self, *args, blocks_per_sm=0, queue_mask=0, queue_chunk=1, **kwargs):
        if not 0 <= queue_mask <= 31 or queue_chunk not in (1, 4, 8):
            raise ValueError("Expected a five-bit projection mask and queue chunk of 1, 4 or 8")
        super().__init__(*args, **kwargs)
        if (
            self.norm_threads
            or self.fp32_norm
            or self.argmax_chunk
            or self.collect_norm
            or self.profile_layer is not None
            or self.fuse_gate
            or self.pdl
            or self.prefetch_out
            or self.rotary_prefetch_percent
            or len(self.plan) != 4
            or self.policy.dense_backend not in ("mma", "packed")
            or any(
                a.backend != self.policy.dense_backend or a.mode or a.stripe
                for a in (*self.plan, self.head)
            )
            or not self.policy.residual_fusion
            or self.attention_backend is not None
        ):
            raise ValueError(
                "Persistent lowering requires grouped uniform direct or planar packed MMA with local attention"
            )
        self.compressed = self.head.backend == "packed"
        self.plan = tuple(replace(a, warps=8, stages=1) for a in self.plan)
        self.head = replace(self.head, warps=8, stages=1)
        self.lib.wf_capacity.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        self.lib.wf_persistent.argtypes = [
            ctypes.POINTER(PersistentParams),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        capacity = ctypes.c_int()
        if self.lib.wf_capacity(self.seq, int(self.compressed), ctypes.byref(capacity)):
            raise RuntimeError("Cannot query cooperative launch capacity")
        sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        self.blocks = capacity.value if blocks_per_sm == 0 else blocks_per_sm * sms
        if not 1 <= self.blocks <= capacity.value:
            raise ValueError(
                f"Requested {self.blocks} CTAs exceeds cooperative capacity {capacity.value}"
            )
        ptrs = {}
        if self.compressed:
            weights = [w for layer_weights in self.weights for w in layer_weights] + [self.lm_head]
            descriptors = [
                [getattr(w.view(), field) or 0 for field, _ in w.view()._fields_] for w in weights
            ]
            self.descriptors = torch.tensor(descriptors, device=self.device, dtype=torch.int64)
            ptrs = {id(w): self.descriptors[i].data_ptr() for i, w in enumerate(weights)}

        def address(weight):
            return ptrs[id(weight)] if self.compressed else weight.data_ptr()

        pointers = []
        for layer, weights in zip(self.model.model.layers, self.weights):
            qkv, out, gu, down = weights
            pointers.extend(
                (
                    layer.input_layernorm.weight.data_ptr(),
                    address(qkv),
                    address(out),
                    layer.post_attention_layernorm.weight.data_ptr(),
                    address(gu),
                    address(down),
                )
            )
        self.tables = torch.tensor(pointers, device=self.device, dtype=torch.int64)

        def buf(width):
            return self.empty((self.batch, width))

        self.hidden, self.normalized = buf(H), buf(H)
        self.logits = buf(VOCAB)
        self.tokens = torch.empty_like(self.ids)
        self.work = [buf(n) for n in (QKV, H, H, 2 * FF, FF)]
        self.maxima = self.empty((self.batch, 128), dtype=torch.int64)
        self.cursors = self.empty((129 if queue_mask else 0,), dtype=torch.int32)
        split_counts = [a.splits for a in (*self.plan, self.head)]
        # Cooperative and graph backends read the same weight and operand layout.
        buffers = [
            self.tables,
            self.model.model.embed_tokens.weight,
            self.model.model.norm.weight,
            (self.descriptors[-1] if self.compressed else self.lm_head),
            self.cos,
            self.sin,
            self.ids,
            self.keys,
            self.values,
            self.hidden,
            self.normalized,
            *self.work,
            self.logits,
            self.tokens,
            self.partial,
            self.maxima,
        ]
        self.params = PersistentParams(
            *(t.data_ptr() for t in buffers),
            self.batch,
            self.seq,
            self.model.config.rms_norm_eps,
            (ctypes.c_int * 5)(*split_counts),
            self.cursors.data_ptr(),
            queue_mask,
            queue_chunk,
        )

    def body(self):
        stream = torch.cuda.current_stream(self.device).cuda_stream
        err = self.lib.wf_persistent(
            ctypes.byref(self.params), self.blocks, int(self.compressed), stream
        )
        if err:
            raise RuntimeError(f"Cooperative decode launch failed with CUDA error {err}")
