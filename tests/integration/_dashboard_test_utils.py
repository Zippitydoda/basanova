"""Shared Streamlit AppTest and AST audit helpers for dashboard integration test modules."""

from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest


def metric_value_by_label(at: AppTest, label: str) -> str:
    """Return the rendered string value of the first st.metric matching ``label``."""
    for metric in at.metric:
        if metric.label == label:
            return str(metric.value)
    raise AssertionError(f"Metric with label {label!r} not found in {[m.label for m in at.metric]}")


def parse_wh_metric(metric_text: str) -> float:
    """Parse a rendered Wh metric string (e.g. '596.3 Wh') into a float."""
    return float(metric_text.replace("Wh", "").strip())


def click_button_by_label(at: AppTest, label: str) -> None:
    """Click the first rendered button whose visible label matches ``label`` and rerun."""
    for button in at.button:
        if button.label == label:
            button.click().run()
            return
    raise AssertionError(f"Button with label {label!r} not found in {[b.label for b in at.button]}")


def audit_ast_call(py_path: Path, node: ast.Call, counts: dict[str, int]) -> None:
    """Validate Streamlit widget kwargs and increment architecture counters for one AST Call."""
    kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
    assert "unsafe_allow_html" not in kw_names, f"unsafe_allow_html used in {py_path.name}:{node.lineno}"
    assert "use_container_width" not in kw_names, f"use_container_width used in {py_path.name}:{node.lineno}"

    if not isinstance(node.func, ast.Attribute):
        return
    attr = node.func.attr
    if attr in {"html", "iframe"} and isinstance(node.func.value, ast.Attribute):
        assert node.func.value.attr != "v1", f"Deprecated components.v1 used in {py_path.name}"
    if attr == "iframe":
        counts["iframe"] += 1
    if attr == "expander":
        on_change_kw = next((kw for kw in node.keywords if kw.arg == "on_change"), None)
        if on_change_kw and isinstance(on_change_kw.value, ast.Constant) and on_change_kw.value.value == "rerun":
            counts["lazy_expander"] += 1
    if attr in {"plotly_chart", "dataframe", "data_editor", "iframe"}:
        counts["alt"] += 1
        assert "alt" in kw_names, f"Missing alt= on st.{attr} in {py_path.name}:{node.lineno}"
    if attr in {"selectbox", "multiselect"}:
        counts["select"] += 1
        filter_kw = next((kw for kw in node.keywords if kw.arg == "filter_mode"), None)
        assert (
            filter_kw is not None
            and isinstance(filter_kw.value, ast.Constant)
            and filter_kw.value.value is None
        ), f"Expected filter_mode=None on {attr} in {py_path.name}:{node.lineno}"


def add_lidar_component(at: AppTest) -> None:
    """Append a custom lidar_payload component (off=0W default, active=55W) via Section 3."""
    comp_df = at.session_state["comp_df"].copy()
    lidar_rows = pd.DataFrame(
        [
            {
                "component": "lidar_payload",
                "mode": "off",
                "watts": 0.0,
                "is_default": True,
                "is_eclipse": False,
                "notes": "Custom lidar",
                "_orig_component": "",
                "_orig_mode": "",
            },
            {
                "component": "lidar_payload",
                "mode": "active",
                "watts": 55.0,
                "is_default": False,
                "is_eclipse": False,
                "notes": "Custom lidar",
                "_orig_component": "",
                "_orig_mode": "",
            },
        ]
    )
    at.session_state["comp_df"] = pd.concat([comp_df, lidar_rows], ignore_index=True)
    click_button_by_label(at, "Apply component edits")
