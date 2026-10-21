from pathlib import Path
import json
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "experiments" / "python"))
from dae_experiments.vdcores_readiness import HardwareSnapshot, REQUIRED_OPS, assess, experiment_plan


def hopper(**overrides):
    values = dict(cuda_available=True, device_name="test fixture, not a real probe",
                  compute_capability=(9, 0), multiprocessors=132,
                  shared_memory_optin_bytes=227328, runtime_imported=True,
                  supported_compute_ops=REQUIRED_OPS,
                  pageable_memory_access=False, uses_host_page_tables=False,
                  host_native_atomics=False)
    values.update(overrides)
    return HardwareSnapshot(**values)


def test_hopper_gpu_runtime_and_coherent_memory_are_separate():
    report = assess(hopper())
    assert report["gpu_vm_eligible"] and report["stream_feedback_eligible"]
    assert not report["existing_coherent_chain_eligible"]
    assert len(report["coherent_blockers"]) == 3


def test_coherent_hopper_passes_capability_screening_only():
    result = assess(hopper(pageable_memory_access=True, uses_host_page_tables=True, host_native_atomics=True))
    assert result["existing_coherent_chain_eligible"]
    assert "screening only" in result["qualification"]


@pytest.mark.parametrize("cc", [(8, 0), (10, 0), (12, 0), None])
def test_non_hopper_or_unknown_architecture_is_not_a_drop_in(cc):
    result = assess(hopper(compute_capability=cc, pageable_memory_access=True,
                          uses_host_page_tables=True, host_native_atomics=True))
    assert not result["gpu_vm_eligible"]
    assert result["coherent_memory_eligible"]
    assert not result["existing_coherent_chain_eligible"]


@pytest.mark.parametrize("overrides", [dict(multiprocessors=8), dict(runtime_imported=False),
    dict(supported_compute_ops=()), dict(supported_compute_ops=None), dict(shared_memory_optin_bytes=49152)])
def test_unsupported_runtime_resources_are_blocked(overrides):
    assert not assess(hopper(**overrides))["stream_feedback_eligible"]


def test_sm_count_matches_schedule_not_product_name():
    assert assess(hopper(multiprocessors=114))["gpu_vm_eligible"]
    assert not assess(HardwareSnapshot())["gpu_vm_eligible"]


def test_unknown_shared_memory_is_a_warning_not_a_verified_claim():
    result = assess(hopper(shared_memory_optin_bytes=None))
    assert result["warnings"]
    assert "Launcher must validate" in result["warnings"][0]


@pytest.mark.parametrize("values", [dict(cuda_available="true"), dict(multiprocessors=True),
    dict(compute_capability=[9]), dict(supported_compute_ops="all"), dict(unknown=1)])
def test_snapshot_schema_rejects_ambiguous_facts(values):
    with pytest.raises(ValueError):
        HardwareSnapshot.from_dict(values)


def test_plan_contains_no_fake_timings_or_hardware_execution():
    plan = experiment_plan()
    assert not plan["hardware_execution_performed"]
    assert plan["workload_source"] == "app/python/attention_split_kv.py"
    assert not {"runs", "measurements", "speedup", "latency"} & set(plan)
    assert plan["graph"][1]["executor"] == "original_vdcores_launcher"


def test_plan_cli_does_not_import_torch_or_cuda():
    script = ROOT / "experiments/scripts/run_vdcores_feedback.py"
    code = f'''import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, *args):
  if fullname == "torch" or fullname.startswith("torch.") or fullname == "dae.runtime":
   raise AssertionError("unexpected hardware import: " + fullname)
sys.meta_path.insert(0, Block())
sys.argv = [{str(script)!r}, "--plan-only"]
runpy.run_path({str(script)!r}, run_name="__main__")
'''
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout)["mode"] == "plan_only"


def test_saved_snapshot_cli_does_not_report_real_execution(tmp_path):
    from dataclasses import asdict
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text(json.dumps(asdict(hopper())))
    command = [sys.executable, str(ROOT / "experiments/scripts/run_vdcores_feedback.py"), "--preflight", "--snapshot", str(snapshot)]
    run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    report = json.loads(run.stdout)
    assert not report["hardware_execution_performed"]
    assert report["inspection_source"] == "supplied_snapshot_not_live_hardware_verification"
    coherent = subprocess.run(command + ["--require-coherent"], cwd=ROOT, capture_output=True, text=True)
    assert coherent.returncode == 2


def test_existing_output_is_preserved(tmp_path):
    output = tmp_path / "result.json"
    output.write_text("keep me")
    run = subprocess.run([sys.executable, str(ROOT / "experiments/scripts/run_vdcores_feedback.py"),
                          "--plan-only", "--output", str(output)], cwd=ROOT, capture_output=True, text=True)
    assert run.returncode != 0
    assert output.read_text() == "keep me"


def test_execution_cannot_use_a_supplied_snapshot(tmp_path):
    run = subprocess.run([sys.executable, str(ROOT / "experiments/scripts/run_vdcores_feedback.py"),
                          "--execute", "--snapshot", str(tmp_path / "fake.json"),
                          "--output", str(tmp_path / "results.json")], cwd=ROOT, capture_output=True, text=True)
    assert run.returncode != 0
    assert "only valid with --preflight" in run.stderr
    assert not (tmp_path / "results.json").exists()


def test_execute_with_missing_hardware_writes_blocked_record_not_timings(tmp_path):
    output = tmp_path / "blocked.json"
    script = ROOT / "experiments/scripts/run_vdcores_feedback.py"
    code = f'''import runpy,sys
sys.path.insert(0, {str(ROOT / "python")!r})
sys.path.insert(0, {str(ROOT / "experiments" / "python")!r})
import dae_experiments.vdcores_readiness as r
r.probe_local = lambda device: r.HardwareSnapshot(cuda_available=False)
sys.argv = [{str(script)!r}, "--execute", "--output", {str(output)!r}]
runpy.run_path({str(script)!r}, run_name="__main__")
'''
    run = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 2, run.stderr
    result = json.loads(output.read_text())
    assert result["mode"] == "execution_blocked"
    assert not result["hardware_execution_performed"] and not result["experiment_completed"]
    assert "runs" not in result and "measurements" not in result


def test_live_probe_only_queries_properties_and_imports_exports(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import dae_experiments.vdcores_readiness as module
    calls = []
    fake_torch = SimpleNamespace(version=SimpleNamespace(cuda="13.0"), cuda=SimpleNamespace(
        is_available=lambda: True, device=lambda n: nullcontext(),
        get_device_properties=lambda n: SimpleNamespace(name="CPU test double", major=9, minor=0,
            multi_processor_count=132, shared_memory_per_block_optin=227328)))
    def imported(name):
        calls.append(name)
        if name == "torch":
            return fake_torch
        if name == "dae.runtime":
            return SimpleNamespace(supported_compute_ops=REQUIRED_OPS)
        raise ImportError("optional handoff extension absent")
    monkeypatch.setattr(module.importlib, "import_module", imported)
    report = assess(module.probe_local())
    assert report["stream_feedback_eligible"]
    assert not report["existing_coherent_chain_eligible"]
    assert calls == ["torch", "dae.runtime", "dae.handoff_runtime"]
    assert report["snapshot"]["probe_errors"]
