"""Self-contained HTML5 Canvas CSS/JS template for the real-time 3D/2D orbit visualizer."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ._visualizer_script import CANVAS_PLAYER_SCRIPT


@dataclass(frozen=True)
class RealtimeHtmlContext:
    """Serialized payloads inserted into the real-time visualizer HTML template."""

    escaped_title: str
    scene_json: str
    frames_json: str
    meta_json: str


_TEMPLATE_PREFIX = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>__TITLE__ — 3D Orbit &amp; Attitude Visualizer</title>
<style>
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 0;
    background: #060b19;
    color: #f8fafc;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  .viz-shell {
    background: #060b19;
    border: 1px solid #1e293b;
    border-radius: 12px;
    padding: 12px;
  }
  .cockpit-main {
    display: grid;
    grid-template-columns: minmax(0, 1.85fr) minmax(240px, 1fr);
    gap: 12px;
    align-items: stretch;
    margin-bottom: 12px;
  }
  .stage-col {
    display: flex;
    flex-direction: column;
    gap: 10px;
    min-width: 0;
  }
  .hud-col {
    display: flex;
    flex-direction: column;
    gap: 8px;
    min-width: 0;
  }
  .plot-wrap {
    position: relative;
    border: 1px solid #1e293b;
    border-radius: 10px;
    overflow: hidden;
    background: #060b19;
  }
  .plot-wrap.stage-3d {
    height: 540px;
  }
  .plot-wrap.map-2d {
    height: 290px;
    background: #0b1220;
  }
  canvas.viz-canvas {
    display: block;
    width: 100%;
    height: 100%;
  }
  #canvas3d {
    cursor: grab;
    touch-action: none;
  }
  #canvas3d.dragging {
    cursor: grabbing;
  }
  .stage-legend {
    position: absolute;
    top: 10px;
    left: 10px;
    display: flex;
    flex-direction: column;
    gap: 4px;
    background: rgba(15, 23, 42, 0.86);
    border: 1px solid rgba(148, 163, 184, 0.35);
    border-radius: 8px;
    padding: 7px 10px;
    pointer-events: none;
    max-width: 210px;
  }
  .legend-item {
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 11px;
    color: #e2e8f0;
    line-height: 1.2;
  }
  .legend-swatch {
    width: 10px;
    height: 3px;
    border-radius: 2px;
    flex: 0 0 auto;
  }
  .stage-cam-bar {
    position: absolute;
    top: 10px;
    right: 10px;
    display: flex;
    gap: 6px;
  }
  button.cam-btn {
    background: rgba(15, 23, 42, 0.88);
    color: #e2e8f0;
    border: 1px solid #475569;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 600;
    padding: 4px 9px;
    cursor: pointer;
  }
  button.cam-btn:hover {
    border-color: #38bdf8;
    color: #ffffff;
  }
  .stage-hint {
    position: absolute;
    bottom: 8px;
    left: 10px;
    font-size: 11px;
    color: #94a3b8;
    background: rgba(6, 11, 25, 0.72);
    padding: 3px 7px;
    border-radius: 5px;
    pointer-events: none;
  }
  .controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    background: #0f172a;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 9px 12px;
  }
  button.ctrl-btn {
    border: 1px solid #38bdf8;
    background: #0284c7;
    color: #ffffff;
    font-size: 13px;
    font-weight: 600;
    padding: 6px 12px;
    border-radius: 7px;
    cursor: pointer;
    white-space: nowrap;
  }
  button.ctrl-btn.secondary {
    border-color: #475569;
    background: #1e293b;
    color: #e2e8f0;
  }
  button.ctrl-btn:hover { filter: brightness(1.1); }
  select.ctrl-select {
    background: #1e293b;
    color: #f8fafc;
    border: 1px solid #475569;
    border-radius: 7px;
    padding: 6px 9px;
    font-size: 13px;
  }
  input.scrubber {
    flex: 1 1 180px;
    accent-color: #38bdf8;
    cursor: pointer;
    height: 8px;
    min-width: 100px;
  }
  .time-readout {
    font-family: Consolas, monospace;
    font-size: 13px;
    color: #cbd5e1;
    white-space: nowrap;
  }
  .hud-grid {
    display: grid;
    grid-template-columns: 1fr;
    gap: 8px;
    height: 100%;
  }
  .hud-card {
    background: #0f172a;
    border: 1px solid #334155;
    border-left: 3px solid #38bdf8;
    border-radius: 9px;
    padding: 9px 12px;
    display: flex;
    flex-direction: column;
    justify-content: center;
  }
  .hud-label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94a3b8;
    margin-bottom: 3px;
  }
  .hud-val {
    font-size: 17px;
    font-weight: 700;
    color: #f8fafc;
    font-family: Consolas, monospace;
  }
  .hud-sub {
    font-size: 12px;
    color: #cbd5e1;
    margin-top: 2px;
  }
  @media (max-width: 960px) {
    .cockpit-main {
      grid-template-columns: 1fr;
    }
    .plot-wrap.stage-3d {
      height: 440px;
    }
    .hud-grid {
      grid-template-columns: repeat(3, minmax(120px, 1fr));
      height: auto;
    }
  }
  @media (max-width: 600px) {
    .hud-grid {
      grid-template-columns: repeat(2, minmax(120px, 1fr));
    }
  }
</style>
</head>
<body>
<div class="viz-shell">
  <div class="cockpit-main">
    <div class="stage-col">
      <div class="plot-wrap stage-3d">
        <canvas id="canvas3d" class="viz-canvas" aria-label="Interactive 3D spacecraft orbit and attitude"></canvas>
        <div id="legend3d" class="stage-legend"></div>
        <div class="stage-cam-bar">
          <button id="btnZoomIn" class="cam-btn" type="button" title="Zoom in" aria-label="Zoom in">+</button>
          <button id="btnZoomOut" class="cam-btn" type="button" title="Zoom out" aria-label="Zoom out">-</button>
          <button id="btnResetView" class="cam-btn" type="button">Reset view</button>
        </div>
        <div class="stage-hint">Drag to rotate · Ctrl+scroll to zoom</div>
      </div>
      <div class="controls">
        <button id="btnPlay" class="ctrl-btn" type="button">Play</button>
        <button id="btnReset" class="ctrl-btn secondary" type="button">Reset</button>
        <select id="selSpeed" class="ctrl-select" aria-label="Playback Speed">
          <option value="3">3 min/s</option>
          <option value="6" selected>6 min/s</option>
          <option value="15">15 min/s</option>
          <option value="30">30 min/s</option>
        </select>
        <input id="scrubber" class="scrubber" type="range" min="0" max="0" step="1" value="0" aria-label="Simulation timeline" />
        <span id="timeCounter" class="time-readout">t = 0.0 / 0.0 min</span>
        <button id="btnToggle2d" class="ctrl-btn secondary" type="button" aria-expanded="true">Hide 2D map</button>
      </div>
    </div>

    <div class="hud-col">
      <div class="hud-grid">
        <div class="hud-card">
          <div class="hud-label">Time / Orbit</div>
          <div id="hudTime" class="hud-val">-</div>
          <div id="hudOrb" class="hud-sub">-</div>
        </div>
        <div class="hud-card">
          <div class="hud-label">Illumination</div>
          <div id="hudEcl" class="hud-val">-</div>
          <div id="hudEclSub" class="hud-sub">Earth Shadow Check</div>
        </div>
        <div class="hud-card">
          <div class="hud-label">Activity</div>
          <div id="hudAct" class="hud-val">-</div>
          <div id="hudActSub" class="hud-sub">Active Mode</div>
        </div>
        <div class="hud-card">
          <div class="hud-label">Array Sun-Tilt</div>
          <div id="hudTilt" class="hud-val">-</div>
          <div id="hudCos" class="hud-sub">-</div>
        </div>
        <div class="hud-card">
          <div class="hud-label">Power Balance</div>
          <div id="hudPower" class="hud-val">-</div>
          <div id="hudNet" class="hud-sub">-</div>
        </div>
        <div class="hud-card">
          <div class="hud-label">Battery SoC</div>
          <div id="hudSoc" class="hud-val">-</div>
          <div id="hudWh" class="hud-sub">-</div>
        </div>
      </div>
    </div>
  </div>

  <div id="wrap2d" class="plot-wrap map-2d">
    <canvas id="canvas2d" class="viz-canvas" aria-label="2D ecliptic projection and sub-satellite ground track"></canvas>
  </div>
</div>

<script>
"""

_TEMPLATE_SUFFIX = """
</script>
</body>
</html>
"""

REALTIME_PLAYER_TEMPLATE = _TEMPLATE_PREFIX + CANVAS_PLAYER_SCRIPT + _TEMPLATE_SUFFIX

_PLACEHOLDER_RE = re.compile(
    r"__(?:TITLE|SCENE_JSON|FRAMES_JSON|META_JSON)__"
)


def render_realtime_html(ctx: RealtimeHtmlContext) -> str:
    """Substitute serialized scene and frame JSON payloads in a single pass."""
    replacements = {
        "__TITLE__": ctx.escaped_title,
        "__SCENE_JSON__": ctx.scene_json,
        "__FRAMES_JSON__": ctx.frames_json,
        "__META_JSON__": ctx.meta_json,
    }
    return _PLACEHOLDER_RE.sub(lambda match: replacements[match.group(0)], REALTIME_PLAYER_TEMPLATE)
