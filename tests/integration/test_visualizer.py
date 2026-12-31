"""Integration tests for Plotly telemetry/capacity charts and the Canvas 3D/2D orbit visualizer."""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
import pytest

from basanova._viz_player import _safe_json_for_script
from basanova.capacity import CapacitySweepConfig, run_pass_capacity_sweep
from basanova.dashboard_helpers import comparison_summary_df
from basanova.models import OrbitSpec, ScenarioConfig, ScheduledEvent, SpacecraftConfig
from basanova.plotly_charts import (
    build_capacity_sweep_figure,
    build_comparison_figure,
    build_telemetry_figure,
)
from basanova.simulation import run_simulation
from basanova.visualizer import build_realtime_visualizer_html


def _extract_embedded_json(html_doc: str, var_name: str) -> dict:
    """Extract and unescape a JSON constant embedded in the realtime visualizer script tag."""
    match = re.search(rf"const {var_name} = (.*?);\n", html_doc)
    assert match is not None
    return json.loads(match.group(1).replace("<\\/", "</").replace("<\\!--", "<!--"))


def test_plotly_telemetry_comparison_and_capacity_figures(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify Plotly telemetry (minutes/orbits + breach line), comparison, and capacity-sweep figures."""
    res_easy = run_simulation(spacecraft_cfg, load_preset("easy"), num_orbits=1.0)
    res_too_much = run_simulation(spacecraft_cfg, load_preset("too_much"), initial_soc_pct=45.0, num_orbits=2.0)
    assert res_too_much.summary.first_breach_time_min is not None

    # Telemetry figure in minutes and orbits, plus breached scenario vertical breach marker
    fig_tel_min = build_telemetry_figure(res_easy, x_mode="minutes")
    assert len(fig_tel_min.data) >= 6
    assert "minutes" in fig_tel_min.layout.xaxis3.title.text.lower()

    fig_tel_orb = build_telemetry_figure(res_too_much, x_mode="orbits")
    assert len(fig_tel_orb.data) >= 6
    assert "orbit" in fig_tel_orb.layout.xaxis3.title.text.lower()
    # Breached telemetry figure must include the dashed-dot vertical breach line shape
    assert any(getattr(shape.line, "dash", None) == "dashdot" for shape in fig_tel_orb.layout.shapes)

    # Multi-run comparison figure in both orbits and minutes X modes
    named = [("Easy", res_easy), ("Too Much", res_too_much)]
    comp_df = comparison_summary_df(named)
    assert len(comp_df) == 2
    fig_comp_orb = build_comparison_figure(named, x_mode="orbits")
    assert len(fig_comp_orb.data) == 6  # 3 traces (SoC, Solar, Load) per run * 2 runs
    fig_comp_min = build_comparison_figure(named, x_mode="minutes")
    assert len(fig_comp_min.data) == 6
    assert "minutes" in fig_comp_min.layout.xaxis3.title.text.lower()

    # Pass capacity sweep 2-panel Plotly chart (Min SoC Scatter + Net Margin Bar)
    sweep = run_pass_capacity_sweep(
        spacecraft_cfg,
        CapacitySweepConfig(
            orbit=OrbitSpec(altitude_km=500.0, num_orbits=1.0, time_step_sec=20.0),
            max_passes=3,
        ),
    )
    fig_cap = build_capacity_sweep_figure(sweep, min_soc_limit_pct=spacecraft_cfg.battery.min_soc_pct)
    assert len(fig_cap.data) == 2
    assert fig_cap.data[0].type == "scatter"
    assert fig_cap.data[1].type == "bar"
    assert list(fig_cap.data[0].x) == [pt.passes_per_orbit for pt in sweep.points]


def test_canvas_orbit_visualizer_inclination_pins_and_hud_payloads(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify inclined orbital geometry, surface target pins, consolidated segments, and HUD frame fields."""
    res = run_simulation(spacecraft_cfg, load_preset("easy"), inclination_deg=51.6, num_orbits=1.0)

    r_km = res.r_BN_N_m / 1000.0
    lat_deg = np.degrees(np.arcsin(r_km[:, 2] / np.linalg.norm(r_km, axis=1)))
    assert abs(float(np.max(lat_deg)) - 51.6) < 0.5
    assert abs(float(np.min(lat_deg)) + 51.6) < 0.5

    html_doc = build_realtime_visualizer_html(res)
    scene_obj = _extract_embedded_json(html_doc, "SCENE")
    frames = _extract_embedded_json(html_doc, "FRAMES")
    assert len(scene_obj["imagingPins"]) >= 1
    assert len(scene_obj["stationPins"]) >= 1
    assert 1 <= len(scene_obj["orbitSegments"]) <= 25
    assert "soc" in frames[0] and "act" in frames[0] and "bt" in frames[0]


def test_canvas_visualizer_separates_orbit_colors_per_orbit(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify multi-orbit Canvas payloads tag segments and 2D points per 1-based orbit number."""
    base = load_preset("basic")
    scen = dataclasses.replace(
        base,
        orbit=dataclasses.replace(base.orbit, num_orbits=3.0),
        events=[
            ScheduledEvent(activity="imaging", start_sec=300.0, duration_sec=300.0, orbit=1),
            ScheduledEvent(activity="downlinking", start_sec=300.0, duration_sec=300.0, orbit=3),
        ],
    )
    res = run_simulation(spacecraft_cfg, scen)
    html_doc = build_realtime_visualizer_html(res)
    scene_obj = _extract_embedded_json(html_doc, "SCENE")
    meta_obj = _extract_embedded_json(html_doc, "META")

    assert meta_obj["maxOrbit"] == 3
    by_orb = {
        orb: {seg["act"] for seg in scene_obj["orbitSegments"] if seg["orb"] == orb}
        for orb in (1, 2, 3)
    }
    assert "imaging" in by_orb[1] and "downlinking" not in by_orb[1]
    assert "imaging" not in by_orb[2] and "downlinking" not in by_orb[2]
    assert "downlinking" in by_orb[3] and "imaging" not in by_orb[3]
    assert {pt["orb"] for pt in scene_obj["track2d"]} == {1, 2, 3}


def test_standby_label_in_visualizer_and_charts(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Ensure idle 'charging' renders as standby in shadow while active downlinks keep downlinking."""
    res = run_simulation(spacecraft_cfg, load_preset("easy"), num_orbits=1.0)
    html_doc = build_realtime_visualizer_html(res)
    frames = _extract_embedded_json(html_doc, "FRAMES")
    assert any(frame["act"] == "standby" and frame["ecl"] == 1 for frame in frames)
    assert any(frame["act"] == "charging" and frame["ecl"] == 0 for frame in frames)

    fig_tel = build_telemetry_figure(res)
    assert any(trace.name == "Act: standby" for trace in fig_tel.data)

    # Scheduled eclipse activities (downlinking) must keep their own activity label
    res_edge = run_simulation(spacecraft_cfg, load_preset("on_the_edge"), num_orbits=1.0)
    edge_frames = _extract_embedded_json(build_realtime_visualizer_html(res_edge), "FRAMES")
    assert any(frame["act"] == "downlinking" and frame["ecl"] == 1 for frame in edge_frames)
    assert not any(
        frame["act"] == "standby" and frame["bt"] == 1
        for frame in edge_frames
    )


def test_dead_visual_state_in_visualizer(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify realtime Canvas player marks post-breach steps as DEAD and drops active target beams."""
    res_continue = run_simulation(spacecraft_cfg, load_preset("too_much"))
    assert res_continue.summary.first_breach_time_min is not None
    breach_t = res_continue.summary.first_breach_time_min

    html_doc = build_realtime_visualizer_html(res_continue)
    frames = _extract_embedded_json(html_doc, "FRAMES")
    pre_frames = [frame for frame in frames if frame["t"] < breach_t - 5.0]
    dead_frames = [frame for frame in frames if frame["dead"] == 1]
    assert len(pre_frames) > 0
    assert all(frame["act"] != "dead (low battery)" for frame in pre_frames)
    assert len(dead_frames) > 0
    assert all(frame["act"] == "dead (low battery)" for frame in dead_frames)
    assert all(frame["bt"] == 0 for frame in dead_frames)


def test_realtime_visualizer_xss_escaping_and_self_contained_html(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify </script> breakout escaping, absence of raw payloads, and compact self-contained HTML."""
    basic = load_preset("basic")
    raw_xss = "</script><script>alert(1)</script>"
    evil_act = dataclasses.replace(spacecraft_cfg.activities["charging"], name=raw_xss)
    sc_evil = dataclasses.replace(
        spacecraft_cfg,
        name=f"Sat {raw_xss}\u2028\u2029",
        activities={**spacecraft_cfg.activities, evil_act.name: evil_act},
    )
    scen_evil = dataclasses.replace(basic, default_activity=evil_act.name)
    res_evil = run_simulation(sc_evil, scen_evil)

    html_doc = build_realtime_visualizer_html(res_evil)
    assert "canvas3d" in html_doc
    assert "canvas2d" in html_doc
    assert "requestAnimationFrame" in html_doc
    assert ".textContent" in html_doc
    assert ".innerHTML" not in html_doc
    # Escaped sequence must appear AND the raw unescaped breakout tag must NOT appear anywhere in the document
    assert "<\\/script><script>alert(1)<\\/script>" in html_doc
    assert raw_xss not in html_doc
    # Line/paragraph separators must be escaped inside the <script> block so JSON literals stay valid JS
    script_match = re.search(r"<script>\n(.*?)\n[ \t]*</script>", html_doc, re.DOTALL)
    assert script_match is not None
    assert "\u2028" not in script_match.group(1)
    assert "\u2029" not in script_match.group(1)
    # Offline HTML payload is compact (< 600 KB) with zero CDN links
    assert 'src="https://cdn.plot.ly' not in html_doc
    assert 10_000 < len(html_doc) < 600_000


def test_realtime_visualizer_performance_optimizations(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify decimated 2D track payload, Canvas cockpit controls, and decimated Plotly telemetry traces."""
    res_5orb = run_simulation(spacecraft_cfg, load_preset("easy"), num_orbits=5.0)

    html_doc = build_realtime_visualizer_html(res_5orb)
    scene_obj = _extract_embedded_json(html_doc, "SCENE")
    assert len(scene_obj["track2d"]) <= 600
    assert "canvas3d" in html_doc
    assert "canvas2d" in html_doc
    assert "sampleFrameAtTime" in html_doc
    assert "cockpit-main" in html_doc
    assert "btnToggle2d" in html_doc
    assert "btnZoomIn" in html_doc
    assert "btnZoomOut" in html_doc
    assert "btnResetView" in html_doc
    assert 'id="wrap2d"' in html_doc
    assert "e.ctrlKey" in html_doc

    easy_scen = load_preset("easy")
    long_scen = dataclasses.replace(
        easy_scen,
        orbit=dataclasses.replace(easy_scen.orbit, num_orbits=2.0, time_step_sec=2.0),
    )
    res_long = run_simulation(spacecraft_cfg, long_scen)
    assert len(res_long.time_sec) > 2500
    fig_tel = build_telemetry_figure(res_long, x_mode="minutes")
    assert len(fig_tel.data[0].x) <= 1700
    assert abs(float(np.min(fig_tel.data[0].y)) - res_long.summary.min_soc_pct) < 1e-6


def test_realtime_visualizer_placeholder_safety_and_trace_names(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify single-pass template substitution prevents double-expansion and emits valid Canvas scene payloads."""
    tricky_sc = dataclasses.replace(spacecraft_cfg, name="Sat __SCENE_JSON__ <!--test-->")
    html_doc = build_realtime_visualizer_html(
        run_simulation(tricky_sc, load_preset("basic")),
    )
    assert "<title>Sat __SCENE_JSON__ &lt;!--test--&gt; — 3D Orbit &amp; Attitude Visualizer</title>" in html_doc
    assert "<\\!--test-->" in html_doc

    scene_obj = _extract_embedded_json(html_doc, "SCENE")
    frames_obj = _extract_embedded_json(html_doc, "FRAMES")
    meta_obj = _extract_embedded_json(html_doc, "META")

    assert meta_obj["renderer"] == "canvas2d"
    assert len(scene_obj["orbitSegments"]) >= 1
    assert len(scene_obj["track2d"]) >= 1
    assert len(frames_obj) >= 2


def test_realtime_visualizer_js_syntax_with_node(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
    tmp_path: Path,
) -> None:
    """Parse generated inline player JavaScript with `node --check`, explicitly skipping if node is absent."""
    node_exe = shutil.which("node")
    if node_exe is None:
        pytest.skip("node executable not available on PATH to run `node --check` on embedded JS")

    html_doc = build_realtime_visualizer_html(
        run_simulation(spacecraft_cfg, load_preset("basic")),
    )
    script_match = re.search(r"<script>\n(.*?)\n[ \t]*</script>", html_doc, re.DOTALL)
    assert script_match is not None

    js_file = tmp_path / "player_check.js"
    js_file.write_text(script_match.group(1), encoding="utf-8")
    proc = subprocess.run([node_exe, "--check", str(js_file)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"JS syntax check failed: {proc.stderr}"


_PLAYBACK_HARNESS_JS = """
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const playerCode = fs.readFileSync(process.argv[2], "utf8");
const ctxStub = new Proxy({}, {
  get(_, prop) {
    if (prop === "createRadialGradient") return () => ({ addColorStop() {} });
    return () => {};
  },
});
const elements = {};
function makeElement(id) {
  if (!elements[id]) {
    elements[id] = {
      id,
      value: id === "selSpeed" ? "30" : "0",
      textContent: "",
      style: {},
      children: [],
      listeners: {},
      classList: { add() {}, remove() {} },
      get firstChild() { return this.children[0] || null; },
      appendChild(ch) { this.children.push(ch); },
      removeChild(ch) { this.children = this.children.filter((x) => x !== ch); },
      setAttribute() {},
      getBoundingClientRect() { return { width: 640, height: 480 }; },
      getContext() { return ctxStub; },
      addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); },
    };
  }
  return elements[id];
}
let nextId = 1;
let queued = null;
const sandbox = {
  document: { getElementById: makeElement, createElement: (t) => makeElement("_" + t + "_" + (nextId++)) },
  Math, Number, String, parseFloat, parseInt,
};
sandbox.window = {
  devicePixelRatio: 1,
  addEventListener() {},
  requestAnimationFrame(fn) { const id = nextId++; queued = { id, fn }; return id; },
  cancelAnimationFrame(id) { if (queued && queued.id === id) queued = null; },
};
vm.runInNewContext(playerCode, sandbox);

const btnPlay = makeElement("btnPlay");
const scrubber = makeElement("scrubber");
const timeCounter = makeElement("timeCounter");
const maxIdx = Number(scrubber.max);
assert.ok(maxIdx > 1);

btnPlay.listeners.click[0]();
assert.equal(btnPlay.textContent, "Pause");
assert.ok(queued !== null);

let ts = 0;
for (let step = 0; step < 80 && queued !== null; step++) {
  const cb = queued.fn;
  queued = null;
  ts += 250;
  cb(ts);
}
assert.equal(queued, null, "Expected playback to stop queueing frames at simulation end");
assert.equal(btnPlay.textContent, "Play");
assert.equal(Number(scrubber.value), maxIdx);
const expectedEnd = (timeCounter.textContent.split("/")[1] || "").trim();
assert.ok(timeCounter.textContent.startsWith("t = " + expectedEnd.replace(" min", "")));

btnPlay.listeners.click[0]();
assert.equal(Number(scrubber.value), 0);
assert.equal(btnPlay.textContent, "Pause");
assert.ok(queued !== null);

for (let i = 0; i < 3; i++) {
  const cb = queued.fn;
  queued = null;
  ts += 250;
  cb(ts);
}
btnPlay.listeners.click[0]();
const pausedIdx = Number(scrubber.value);
assert.ok(pausedIdx > 0 && pausedIdx < maxIdx);
assert.equal(btnPlay.textContent, "Play");

btnPlay.listeners.click[0]();
assert.equal(Number(scrubber.value), pausedIdx);
assert.equal(btnPlay.textContent, "Pause");
"""


def test_realtime_visualizer_playback_stops_at_end_and_replays_in_node(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
    tmp_path: Path,
) -> None:
    """Verify Canvas player stops on final frame, replays on Play at end, and resumes when paused."""
    node_exe = shutil.which("node")
    if node_exe is None:
        pytest.skip("node executable not available on PATH to run Canvas playback test")

    html_doc = build_realtime_visualizer_html(
        run_simulation(spacecraft_cfg, load_preset("basic")),
    )
    script_match = re.search(r"<script>\n(.*?)\n[ \t]*</script>", html_doc, re.DOTALL)
    assert script_match is not None

    player_js = tmp_path / "player.js"
    harness_js = tmp_path / "playback_harness.js"
    player_js.write_text(script_match.group(1), encoding="utf-8")
    harness_js.write_text(_PLAYBACK_HARNESS_JS, encoding="utf-8")

    proc = subprocess.run([node_exe, str(harness_js), str(player_js)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Canvas playback test failed:\n{proc.stderr}\n{proc.stdout}"


def test_comparison_hovertemplate_escapes_labels_and_visualizer_enforces_csp(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify Plotly comparison labels are HTML-escaped, template-isolated, and HTML player ships strict CSP."""
    res = run_simulation(spacecraft_cfg, load_preset("easy"), num_orbits=1.0)
    evil_label = '<img src=x onerror=alert(1)> %{x} <extra>bad</extra>'
    fig = build_comparison_figure([(evil_label, res)], x_mode="orbits")

    for trace in fig.data:
        assert "<img" not in trace.name
        assert "<img" not in trace.hovertemplate
        assert "<extra>bad</extra>" not in trace.hovertemplate
        assert "%{x}" not in trace.hovertemplate
        assert "%{meta}" in trace.hovertemplate
        assert "&lt;img src=x onerror=alert(1)&gt;" in trace.meta

    html_doc = build_realtime_visualizer_html(res)
    assert 'http-equiv="Content-Security-Policy"' in html_doc
    assert "default-src 'none'" in html_doc

    with pytest.raises(ValueError):
        _safe_json_for_script({"bad": float("nan")})


def test_custom_event_colors_in_visualizer_and_plotly_bands(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify per-event custom colors appear in 3D segments, 2D track, frames, and Plotly bands."""
    base = load_preset("basic")
    scen = dataclasses.replace(
        base,
        orbit=dataclasses.replace(base.orbit, num_orbits=1.0),
        events=[
            ScheduledEvent(activity="imaging", start_sec=600.0, duration_sec=360.0, orbit=1, color="#06b6d4"),
            ScheduledEvent(activity="downlinking", start_sec=1200.0, duration_sec=360.0, orbit=1, color="#ec4899"),
        ],
    )
    res = run_simulation(spacecraft_cfg, scen)
    html_doc = build_realtime_visualizer_html(res)
    scene_obj = _extract_embedded_json(html_doc, "SCENE")
    frames = _extract_embedded_json(html_doc, "FRAMES")

    assert any(seg["act"] == "imaging" and seg["col"] == "#06b6d4" for seg in scene_obj["orbitSegments"])
    assert any(seg["act"] == "downlinking" and seg["col"] == "#ec4899" for seg in scene_obj["orbitSegments"])
    track_cols = {pt["col"] for pt in scene_obj["track2d"]}
    assert {"#06b6d4", "#ec4899"}.issubset(track_cols)
    assert any(frame["act"] == "imaging" and frame["col"] == "#06b6d4" for frame in frames)
    assert any(frame["act"] == "downlinking" and frame["col"] == "#ec4899" for frame in frames)

    fig = build_telemetry_figure(res)
    assert any(tr.name == "Act: imaging" and tr.fillcolor == "#06b6d4" for tr in fig.data)
    assert any(tr.name == "Act: downlinking" and tr.fillcolor == "#ec4899" for tr in fig.data)


def test_same_activity_two_colors_renders_both_with_single_legend_entry(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify two passes of the same activity with distinct colors split segments but keep one legend entry."""
    base = load_preset("basic")
    scen = dataclasses.replace(
        base,
        orbit=dataclasses.replace(base.orbit, num_orbits=1.0),
        events=[
            ScheduledEvent(activity="imaging", start_sec=600.0, duration_sec=300.0, orbit=1, color="#06b6d4"),
            ScheduledEvent(activity="imaging", start_sec=900.0, duration_sec=300.0, orbit=1, color="#ec4899"),
        ],
    )
    res = run_simulation(spacecraft_cfg, scen)
    scene_obj = _extract_embedded_json(build_realtime_visualizer_html(res), "SCENE")

    imaging_segs = [seg for seg in scene_obj["orbitSegments"] if seg["act"] == "imaging"]
    assert {seg["col"] for seg in imaging_segs} == {"#06b6d4", "#ec4899"}
    imaging_legend = [entry for entry in scene_obj["legend"] if entry[0] == "imaging"]
    assert imaging_legend == [["imaging", "#06b6d4"]]

    fig = build_telemetry_figure(res)
    imaging_traces = [tr for tr in fig.data if tr.name == "Act: imaging"]
    assert {tr.fillcolor for tr in imaging_traces} == {"#06b6d4", "#ec4899"}
    assert sum(1 for tr in imaging_traces if tr.showlegend) == 1


def test_dead_low_battery_overrides_custom_event_color(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify dark red dead (low battery) color overrides custom event colors after a battery breach."""
    too_much = load_preset("too_much")
    scen = dataclasses.replace(
        too_much,
        events=[dataclasses.replace(ev, color="#06b6d4") for ev in too_much.events],
    )
    res = run_simulation(spacecraft_cfg, scen)
    assert res.summary.first_breach_time_min is not None

    html_doc = build_realtime_visualizer_html(res)
    scene_obj = _extract_embedded_json(html_doc, "SCENE")
    frames = _extract_embedded_json(html_doc, "FRAMES")

    dead_frames = [frame for frame in frames if frame["dead"] == 1]
    assert dead_frames and all(frame["col"] == "#991b1b" for frame in dead_frames)
    dead_segs = [seg for seg in scene_obj["orbitSegments"] if seg["act"] == "dead (low battery)"]
    assert dead_segs and all(seg["col"] == "#991b1b" for seg in dead_segs)

    fig = build_telemetry_figure(res)
    dead_traces = [tr for tr in fig.data if tr.name == "Act: dead (low battery)"]
    assert dead_traces and all(tr.fillcolor == "#991b1b" for tr in dead_traces)


def test_plotly_figures_dark_theme_uses_high_contrast_strokes(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify telemetry, comparison, and capacity-sweep figures switch to dark theme and light strokes."""
    res = run_simulation(spacecraft_cfg, load_preset("easy"), num_orbits=1.0)
    sweep = run_pass_capacity_sweep(
        spacecraft_cfg,
        CapacitySweepConfig(
            orbit=OrbitSpec(altitude_km=500.0, num_orbits=1.0, time_step_sec=20.0),
            max_passes=2,
        ),
    )

    fig_tel = build_telemetry_figure(res, x_mode="minutes", theme="dark")
    fig_comp = build_comparison_figure([("Easy", res)], x_mode="orbits", theme="dark")
    fig_cap = build_capacity_sweep_figure(sweep, min_soc_limit_pct=30.0, theme="dark")

    for fig in (fig_tel, fig_comp, fig_cap):
        assert fig.layout.paper_bgcolor == "rgba(0,0,0,0)"
        assert fig.layout.plot_bgcolor == "rgba(0,0,0,0)"
        assert fig.layout.template.layout.paper_bgcolor == "rgb(17,17,17)"

    soc_trace = next(tr for tr in fig_tel.data if tr.name == "Battery SoC (%)")
    tilt_trace = next(tr for tr in fig_tel.data if tr.name == "Sun-Tilt Angle (°)")
    assert soc_trace.line.color not in {"#0f172a", "#334155"}
    assert tilt_trace.line.color not in {"#0f172a", "#334155"}
    assert soc_trace.line.color == "#38bdf8"
    assert tilt_trace.line.color == "#cbd5e1"

    cap_line = fig_cap.data[0]
    assert cap_line.line.color == "#e2e8f0"
    assert cap_line.line.color != "#0f172a"
