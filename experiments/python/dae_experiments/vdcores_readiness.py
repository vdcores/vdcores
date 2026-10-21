"""Hardware contract for the existing Hopper split-attention experiment.

Standard library only: importing this module or generating a plan never imports
Torch, the compiled runtime, or CUDA. Live inspection is explicitly opt-in.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib
from typing import Any

REQUIRED_OPS = (
    "OP_ATTENTION_M64N64K16_F16_F32_64_64_hdim_split",
    "OP_ATTN_SPLIT_POST_REDUCE",
    "OP_TERMINATEC",
)
REQUIRED_SMS = 16  # Existing app: 8 KV heads x 1 request x 2 splits.
REQUIRED_SHARED_BYTES = 202 * 1024  # Existing Launcher default.


@dataclass(frozen=True)
class HardwareSnapshot:
    cuda_available: bool | None = None
    device_name: str | None = None
    compute_capability: tuple[int, int] | None = None
    multiprocessors: int | None = None
    shared_memory_optin_bytes: int | None = None
    runtime_imported: bool | None = None
    supported_compute_ops: tuple[str, ...] | None = None
    pageable_memory_access: bool | None = None
    uses_host_page_tables: bool | None = None
    host_native_atomics: bool | None = None
    concurrent_managed_access: bool | None = None
    torch_cuda_version: str | None = None
    probe_errors: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, values: dict[str, Any]):
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown snapshot fields: {sorted(unknown)}")
        values = dict(values)
        for name in ("cuda_available", "runtime_imported", "pageable_memory_access",
                     "uses_host_page_tables", "host_native_atomics", "concurrent_managed_access"):
            if values.get(name) is not None and type(values[name]) is not bool:
                raise ValueError(f"{name} must be a boolean or null")
        for name in ("multiprocessors", "shared_memory_optin_bytes"):
            value = values.get(name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{name} must be a nonnegative integer or null")
        cc = values.get("compute_capability")
        if cc is not None:
            if not isinstance(cc, (list, tuple)) or len(cc) != 2 or any(type(x) is not int or x < 0 for x in cc):
                raise ValueError("compute_capability must be [major, minor]")
            values["compute_capability"] = tuple(cc)
        for name in ("supported_compute_ops", "probe_errors"):
            if values.get(name) is not None:
                if not isinstance(values[name], (list, tuple)) or any(not isinstance(x, str) for x in values[name]):
                    raise ValueError(f"{name} must be a string list")
                values[name] = tuple(values[name])
        return cls(**values)


def assess(snapshot: HardwareSnapshot) -> dict:
    blockers, warnings = [], []
    if snapshot.cuda_available is not True:
        blockers.append("CUDA availability is absent or unverified")
    if snapshot.compute_capability is None or snapshot.compute_capability[0] != 9:
        blockers.append("existing sm_90a build requires Hopper; Ampere/Blackwell are not drop-in targets")
    if snapshot.multiprocessors is None or snapshot.multiprocessors < REQUIRED_SMS:
        blockers.append(f"existing split-attention schedule needs at least {REQUIRED_SMS} SMs")
    if snapshot.shared_memory_optin_bytes is None:
        warnings.append("per-block opt-in shared memory not reported; Launcher must validate its 202 KiB request")
    elif snapshot.shared_memory_optin_bytes < REQUIRED_SHARED_BYTES:
        blockers.append("insufficient per-block opt-in shared memory for the existing Launcher")
    if snapshot.runtime_imported is not True:
        blockers.append("compiled dae.runtime extension is absent or not importable")
    if snapshot.supported_compute_ops is None:
        blockers.append("compiled operator set is unverified")
    else:
        missing = sorted(set(REQUIRED_OPS) - set(snapshot.supported_compute_ops))
        if missing:
            blockers.append(f"missing compiled operators: {', '.join(missing)}")
    coherent_blockers = []
    for name in ("pageable_memory_access", "uses_host_page_tables", "host_native_atomics"):
        if getattr(snapshot, name) is not True:
            coherent_blockers.append(f"{name} is absent or unverified")
    return {"gpu_vm_eligible": not blockers,
            "stream_feedback_eligible": not blockers,
            "coherent_memory_eligible": not coherent_blockers,
            "existing_coherent_chain_eligible": not blockers and not coherent_blockers,
            "gpu_vm_blockers": blockers, "coherent_blockers": coherent_blockers,
            "warnings": warnings,
            "qualification": "capability screening only; successful original-runtime execution is still required",
            "snapshot": asdict(snapshot)}


def experiment_plan(*, iterations=100, warmup=10, repeats=3) -> dict:
    if any(type(n) is not int or n <= 0 for n in (iterations, repeats)) or type(warmup) is not int or warmup < 0:
        raise ValueError("iterations/repeats must be positive integers; warmup must be nonnegative")
    return {"schema_version": 1, "experiment": "vdcores_split_attention_cpu_feedback",
            "mode": "plan_only", "hardware_execution_performed": False,
            "workload_source": "app/python/attention_split_kv.py",
            "graph": [
                {"task": "preprocess", "device": "cpu", "inputs": ["frame", "previous_control"]},
                {"task": "attention", "device": "gpu", "executor": "original_vdcores_launcher",
                 "inputs": ["preprocess"]},
                {"task": "control", "device": "cpu", "inputs": ["attention", "previous_control"]}],
            "feedback": "CPU control changes the next query; one frame/Launcher in flight",
            "completion_transport": "stream completion and owned CPU readback; NOT coherent-counter signaling",
            "modes": ["blocking_launcher", "async_stream_completion"],
            "configuration": {"iterations": iterations, "warmup": warmup, "repeats": repeats, "lanes": 1},
            "requirements": {"architecture": "Hopper sm_90a", "minimum_sms": REQUIRED_SMS,
                             "dynamic_shared_memory_bytes": REQUIRED_SHARED_BYTES,
                             "compiled_compute_ops": list(REQUIRED_OPS)},
            "validation": "separate all-frame attention/reference check, per-trial final attention check, all-frame host feedback checks",
            "coherent_counter_experiment": "separate existing check_attention_handoff.py; requires its additional host-memory capabilities",
            "hardware_validation_status": "pending; plan contains no performance measurements"}


def probe_local(device=0) -> HardwareSnapshot:
    """Read capabilities only. Never build, launch an app, or run a GPU kernel."""
    values: dict[str, Any] = {}
    errors = []
    try:
        torch = importlib.import_module("torch")
        values["torch_cuda_version"] = torch.version.cuda
        values["cuda_available"] = bool(torch.cuda.is_available())
        if not values["cuda_available"]:
            return HardwareSnapshot(**values)
        properties = torch.cuda.get_device_properties(device)
        values.update(device_name=properties.name,
                      compute_capability=(properties.major, properties.minor),
                      multiprocessors=properties.multi_processor_count,
                      shared_memory_optin_bytes=getattr(properties, "shared_memory_per_block_optin", None))
        with torch.cuda.device(device):
            try:
                runtime = importlib.import_module("dae.runtime")
                values["runtime_imported"] = True
                ops = getattr(runtime, "supported_compute_ops", None)
                values["supported_compute_ops"] = tuple(ops) if ops is not None else None
            except (ImportError, OSError, RuntimeError) as error:
                values["runtime_imported"] = False
                errors.append(f"dae.runtime: {error}")
            try:
                handoff = importlib.import_module("dae.handoff_runtime")
                caps = dict(handoff.handoff_capabilities())
                for name in ("pageable_memory_access", "uses_host_page_tables", "host_native_atomics", "concurrent_managed_access"):
                    values[name] = bool(caps[name])
            except (ImportError, OSError, RuntimeError, KeyError) as error:
                errors.append(f"optional coherent-handoff capabilities: {error}")
    except (ImportError, OSError, RuntimeError, AssertionError, ValueError) as error:
        errors.append(f"local CUDA inspection: {error}")
    values["probe_errors"] = tuple(errors)
    return HardwareSnapshot(**values)
