"""Streamlit Custom Components v2 loader for the Three-Pane Component & Macro Studio."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from importlib import resources
from typing import Any

import streamlit as st

_JS_PARTS = (
    "state_and_validation.js",
    "exporters.js",
    "pane_left_and_drawer.js",
    "pane_center_rts_ats.js",
    "pane_right_inspector.js",
    "mount.js",
)


def _studio_asset_root() -> Any:
    return resources.files("basanova").joinpath("assets").joinpath("studio")


@lru_cache(maxsize=1)
def load_studio_html() -> str:
    """Return the static HTML template for the studio component."""
    return _studio_asset_root().joinpath("template.html").read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def load_studio_css() -> str:
    """Return the static CSS stylesheet for the studio component."""
    return _studio_asset_root().joinpath("styles.css").read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def load_studio_core_js() -> str:
    """Return concatenated pure JS studio bundle defining ``mountStudio`` (testable in Node)."""
    js_dir = _studio_asset_root().joinpath("js")
    return "\n".join(
        js_dir.joinpath(part).read_text(encoding="utf-8").rstrip()
        for part in _JS_PARTS
    )


@lru_cache(maxsize=1)
def load_studio_module_js() -> str:
    """Return ES-module JS entrypoint string registered with ``st.components.v2.component``."""
    return (
        f"{load_studio_core_js()}\n"
        "export default function (component) {\n"
        "  return mountStudio(component);\n"
        "}\n"
    )


@lru_cache(maxsize=1)
def _get_registered_component() -> Any:
    return st.components.v2.component(
        "basanova_component_macro_studio",
        html=load_studio_html(),
        css=load_studio_css(),
        js=load_studio_module_js(),
        isolate_styles=True,
    )


def mount_studio_component(
    *,
    key: str,
    data: dict[str, Any],
    on_apply_ts_change: Callable[[], None] | None = None,
    on_workspace_json_change: Callable[[], None] | None = None,
) -> Any:
    """Mount the Three-Pane Spacecraft Component & Macro Studio CCv2 widget."""
    renderer = _get_registered_component()
    return renderer(
        key=key,
        data=data,
        on_apply_ts_change=on_apply_ts_change if on_apply_ts_change is not None else (lambda: None),
        on_workspace_json_change=(
            on_workspace_json_change if on_workspace_json_change is not None else (lambda: None)
        ),
    )
