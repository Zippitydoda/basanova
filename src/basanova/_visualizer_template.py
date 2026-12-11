"""Self-contained HTML5 Canvas template loader for the real-time 3D/2D orbit visualizer."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources


@dataclass(frozen=True)
class RealtimeHtmlContext:
    """Serialized payloads inserted into the real-time visualizer HTML template."""

    escaped_title: str
    scene_json: str
    frames_json: str
    meta_json: str


_JS_PARTS = (
    "state_and_hud.js",
    "renderer_3d.js",
    "renderer_2d.js",
    "controls.js",
)

_STATIC_PLACEHOLDER_RE = re.compile(r"__(?:STYLES|SCRIPTS)__")
_DATA_PLACEHOLDER_RE = re.compile(r"__(?:TITLE|SCENE_JSON|FRAMES_JSON|META_JSON)__")


@lru_cache(maxsize=1)
def _load_assembled_template() -> str:
    """Load and assemble HTML/CSS/JS visualizer assets once per process."""
    asset_root = resources.files("basanova").joinpath("assets").joinpath("visualizer")
    html_skeleton = asset_root.joinpath("template.html").read_text(encoding="utf-8")
    styles_css = asset_root.joinpath("styles.css").read_text(encoding="utf-8").strip()
    js_dir = asset_root.joinpath("js")
    js_bundle = "\n".join(
        js_dir.joinpath(part).read_text(encoding="utf-8").rstrip()
        for part in _JS_PARTS
    )
    wrapped_js = f"(function() {{\n{js_bundle}\n}})();"
    static_map = {
        "__STYLES__": styles_css,
        "__SCRIPTS__": wrapped_js,
    }
    return _STATIC_PLACEHOLDER_RE.sub(lambda match: static_map[match.group(0)], html_skeleton)


def render_realtime_html(ctx: RealtimeHtmlContext) -> str:
    """Substitute serialized scene and frame JSON payloads in a single pass."""
    replacements = {
        "__TITLE__": ctx.escaped_title,
        "__SCENE_JSON__": ctx.scene_json,
        "__FRAMES_JSON__": ctx.frames_json,
        "__META_JSON__": ctx.meta_json,
    }
    return _DATA_PLACEHOLDER_RE.sub(
        lambda match: replacements[match.group(0)],
        _load_assembled_template(),
    )
