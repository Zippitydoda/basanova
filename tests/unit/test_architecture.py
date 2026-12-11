"""Architectural boundary and import-isolation tests across package layers."""

from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys

PURE_PYTHON_MODULES = (
    "basanova.constants",
    "basanova.paths",
    "basanova.models",
    "basanova.results",
    "basanova.kinematics",
    "basanova.schedule",
    "basanova.telemetry_utils",
    "basanova.dashboard_helpers",
    "basanova.plotting",
    "basanova.plotly_charts",
    "basanova.visualizer",
)


def _loaded_modules_after_import(*module_names: str) -> set[str]:
    """Import ``module_names`` in a fresh Python interpreter and return loaded top/sub-module names."""
    imports = "; ".join(f"import {mod}" for mod in module_names)
    code = f"{imports}; import sys; print('\\n'.join(sorted(sys.modules)))"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
    return set(proc.stdout.splitlines())


def test_downstream_and_pure_modules_never_import_basilisk() -> None:
    """Guarantee pure-Python, analysis-helper, and visualization layers never pull in Basilisk on import."""
    loaded = _loaded_modules_after_import(*PURE_PYTHON_MODULES)
    bsk_loaded = sorted(m for m in loaded if m == "Basilisk" or m.startswith("Basilisk."))
    assert not bsk_loaded, f"Unexpected Basilisk imports in pure/UI modules: {bsk_loaded}"


def test_canvas_visualizer_never_imports_plotly() -> None:
    """Guarantee the Canvas 3D/2D visualizer module stays decoupled from Plotly."""
    loaded = _loaded_modules_after_import("basanova.visualizer")
    plotly_loaded = sorted(m for m in loaded if m == "plotly" or m.startswith("plotly."))
    assert not plotly_loaded, f"Unexpected Plotly imports in visualizer: {plotly_loaded}"


def test_dashboard_session_state_encapsulated_in_state_module(project_root: Path) -> None:
    """Verify no dashboard module outside state.py accesses st.session_state directly."""
    dashboard_dir = project_root / "src" / "basanova" / "dashboard"
    for py_path in sorted(dashboard_dir.glob("*.py")):
        if py_path.name == "state.py":
            continue
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "session_state":
                raise AssertionError(
                    f"Direct st.session_state access outside state.py in {py_path.name}:{node.lineno}"
                )
