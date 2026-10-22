"""Hardware-free checks of the core/experiment ownership boundary."""
from __future__ import annotations

import ast
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit

import pytest


ROOT = Path(__file__).resolve().parents[2]


def test_normal_package_never_imports_experiment_modules():
    violations = []
    for source in sorted((ROOT / "python" / "dae").rglob("*.py")):
        for node in ast.walk(ast.parse(source.read_text(), filename=str(source))):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            elif isinstance(node, ast.Call) and node.args:
                # Include common literal dynamic-import forms as well.
                function = node.func
                name = function.id if isinstance(function, ast.Name) else getattr(function, "attr", "")
                if name in ("import_module", "__import__") and isinstance(node.args[0], ast.Constant):
                    value = node.args[0].value
                    names = [value] if isinstance(value, str) else []
            for name in names:
                if name.split(".")[0] in ("experiments", "dae_experiments"):
                    violations.append(f"{source.relative_to(ROOT)}:{node.lineno}: {name}")
    assert not violations, "Core imports experiment code: " + ", ".join(violations)


def test_normal_package_import_stays_independent_of_experiments_and_cuda():
    # Fresh isolated interpreter: earlier experiment tests deliberately add their
    # own paths, so checking this pytest process would hide package coupling.
    code = f"""
import importlib.machinery
import sys
from pathlib import Path
root = Path({str(ROOT)!r})
sys.path.insert(0, str(root / 'python'))
assert importlib.machinery.PathFinder.find_spec('dae_experiments', [str(root / 'python')]) is None
import dae
assert Path(dae.__file__).resolve() == root / 'python' / 'dae' / '__init__.py'
assert not any(name.split('.')[0] in ('torch', 'dae_experiments') for name in sys.modules)
"""
    run = subprocess.run([sys.executable, "-I", "-c", code], cwd=ROOT,
                         capture_output=True, text=True, timeout=15)
    assert run.returncode == 0, run.stdout + run.stderr


@pytest.mark.parametrize("relative", [
    "README.md", "experiments/README.md", "experiments/ROADMAP.md",
    "experiments/docs/SYSTEM_MAP.md", "experiments/docs/BENCHMARK_PLAN.md",
    "experiments/docs/knowledge/python-task-graphs.md",
])
def test_current_navigation_links_resolve_after_experiment_separation(relative):
    # Historical result reports retain paths/hashes from measured revisions.
    # Check the active navigation, not old archived provenance.
    document = ROOT / relative
    for target in re.findall(r"!?\[[^\]]*\]\(([^)\s]*)\)", document.read_text()):
        assert target, f"empty link in {relative}"
        parsed = urlsplit(target)
        if parsed.scheme or parsed.netloc or not parsed.path:
            continue
        path = (document.parent / unquote(parsed.path)).resolve()
        assert path.exists(), f"broken local link in {relative}: {target}"
