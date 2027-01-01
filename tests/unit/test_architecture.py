"""Architectural boundary and import-isolation tests across package layers."""

from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys

PURE_PYTHON_MODULES = (
    "basanova",
    "basanova.constants",
    "basanova.paths",
    "basanova.models",
    "basanova.results",
    "basanova.kinematics",
    "basanova.schedule",
    "basanova.telemetry_utils",
    "basanova.capacity",
    "basanova.verification",
    "basanova.cli",
    "basanova.dashboard_helpers",
    "basanova.helpers",
    "basanova.helpers.schedule",
    "basanova.helpers.components",
    "basanova.helpers.activities",
    "basanova.helpers.configs",
    "basanova.plotting",
    "basanova.plotly_charts",
    "basanova.visualizer",
)

CORE_AND_CLI_MODULES = (
    "basanova",
    "basanova.constants",
    "basanova.paths",
    "basanova.models",
    "basanova.results",
    "basanova.kinematics",
    "basanova.schedule",
    "basanova.telemetry_utils",
    "basanova.capacity",
    "basanova.verification",
    "basanova.cli",
)

UI_PACKAGES = ("streamlit", "plotly", "matplotlib", "pandas")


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


def test_core_and_cli_modules_never_import_ui_libraries() -> None:
    """Guarantee core, physics, and CLI modules never pull in UI libraries on import."""
    loaded = _loaded_modules_after_import(*CORE_AND_CLI_MODULES)
    ui_loaded = sorted(
        mod
        for mod in loaded
        if any(mod == pkg or mod.startswith(f"{pkg}.") for pkg in UI_PACKAGES)
    )
    assert not ui_loaded, f"Unexpected UI imports in core/CLI modules: {ui_loaded}"


def test_canvas_visualizer_never_imports_plotly() -> None:
    """Guarantee the Canvas 3D/2D visualizer module stays decoupled from Plotly."""
    loaded = _loaded_modules_after_import("basanova.visualizer")
    plotly_loaded = sorted(m for m in loaded if m == "plotly" or m.startswith("plotly."))
    assert not plotly_loaded, f"Unexpected Plotly imports in visualizer: {plotly_loaded}"


def test_dashboard_session_state_encapsulated_in_state_module(project_root: Path) -> None:
    """Verify no dashboard module outside dashboard/state accesses st.session_state directly."""
    dashboard_dir = project_root / "src" / "basanova" / "dashboard"
    for py_path in sorted(dashboard_dir.rglob("*.py")):
        rel = py_path.relative_to(dashboard_dir)
        if rel.parts[0] == "state":
            continue
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "session_state":
                raise AssertionError(
                    f"Direct st.session_state access outside dashboard/state in {rel}:{node.lineno}"
                )


def _is_type_checking_guard(test_node: ast.expr) -> bool:
    if isinstance(test_node, ast.Name):
        return test_node.id == "TYPE_CHECKING"
    if isinstance(test_node, ast.Attribute):
        return test_node.attr == "TYPE_CHECKING"
    return False


def _resolve_import_from(
    current_mod: str,
    is_pkg: bool,
    stmt: ast.ImportFrom,
    known_modules: set[str],
) -> set[str]:
    if stmt.level == 0:
        base = stmt.module or ""
    else:
        parts = current_mod.split(".")
        anchor = parts if is_pkg else parts[:-1]
        up = stmt.level - 1
        prefix = anchor[:-up] if up > 0 else anchor
        base = ".".join([*prefix, stmt.module]) if stmt.module else ".".join(prefix)

    targets: set[str] = set()
    if base in known_modules and base != current_mod:
        targets.add(base)
    for alias in stmt.names:
        cand = f"{base}.{alias.name}" if base else alias.name
        if cand in known_modules and cand != current_mod:
            targets.add(cand)
    return targets


def _collect_internal_edges(
    node: ast.AST,
    current_mod: str,
    is_pkg: bool,
    known_modules: set[str],
) -> set[str]:
    edges: set[str] = set()
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.If) and _is_type_checking_guard(child.test):
            for else_stmt in child.orelse:
                edges.update(_collect_internal_edges(else_stmt, current_mod, is_pkg, known_modules))
            continue
        if isinstance(child, ast.Import):
            for alias in child.names:
                if alias.name in known_modules and alias.name != current_mod:
                    edges.add(alias.name)
            continue
        if isinstance(child, ast.ImportFrom):
            edges.update(_resolve_import_from(current_mod, is_pkg, child, known_modules))
            continue
        edges.update(_collect_internal_edges(child, current_mod, is_pkg, known_modules))
    return edges


def test_internal_import_graph_is_acyclic(project_root: Path) -> None:
    """Verify the internal ``basanova`` runtime import graph contains no circular dependencies."""
    pkg_root = project_root / "src" / "basanova"
    module_files: dict[str, tuple[Path, bool]] = {}
    for py_path in sorted(pkg_root.rglob("*.py")):
        rel = py_path.relative_to(project_root / "src").with_suffix("")
        is_pkg = rel.name == "__init__"
        mod_name = ".".join(rel.parts[:-1] if is_pkg else rel.parts)
        module_files[mod_name] = (py_path, is_pkg)

    known_modules = set(module_files)
    graph = {
        mod_name: sorted(
            _collect_internal_edges(
                ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path)),
                mod_name,
                is_pkg,
                known_modules,
            )
        )
        for mod_name, (py_path, is_pkg) in module_files.items()
    }

    state: dict[str, int] = {}
    stack: list[str] = []

    def dfs(mod: str) -> None:
        state[mod] = 1
        stack.append(mod)
        for dep in graph[mod]:
            dep_state = state.get(dep, 0)
            if dep_state == 1:
                cycle_start = stack.index(dep)
                raise AssertionError(f"Circular import detected: {' -> '.join([*stack[cycle_start:], dep])}")
            if dep_state == 0:
                dfs(dep)
        stack.pop()
        state[mod] = 2

    for mod_name in sorted(known_modules):
        if state.get(mod_name, 0) == 0:
            dfs(mod_name)
