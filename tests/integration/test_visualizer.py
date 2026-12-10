"""Integration tests for Plotly telemetry/capacity charts and Stage 3 3D/2D visualizers."""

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

from basanova.capacity import CapacitySweepConfig, run_pass_capacity_sweep
from basanova.dashboard_helpers import comparison_summary_df, component_energy_breakdown_df
from basanova.models import OrbitSpec, ScenarioConfig, SpacecraftConfig
from basanova.plotly_charts import (
    build_capacity_sweep_figure,
    build_comparison_figure,
    build_telemetry_figure,
)
from basanova.simulation import run_simulation
from basanova.visualizer import (
    build_2d_ground_track_figure,
    build_3d_orbit_visualizer,
    build_realtime_visualizer_html,
    save_3d_visualizer_html,
)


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
    assert len(fig_tel_min.data) >= 12
    assert "minutes" in fig_tel_min.layout.xaxis4.title.text.lower()

    fig_tel_orb = build_telemetry_figure(res_too_much, x_mode="orbits")
    assert len(fig_tel_orb.data) >= 12
    assert "orbit" in fig_tel_orb.layout.xaxis4.title.text.lower()
    # Breached telemetry figure must include the dashed-dot vertical breach line shape
    assert any(getattr(shape.line, "dash", None) == "dashdot" for shape in fig_tel_orb.layout.shapes)

    breakdown_df = component_energy_breakdown_df(res_easy)
    assert len(breakdown_df) == len(spacecraft_cfg.components)
    assert abs(float(breakdown_df["Share of Total Load (%)"].sum()) - 100.0) < 0.5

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


def test_3d_orbit_visualizer_and_ground_track(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
    tmp_path: Path,
) -> None:
    """Verify static/animated 3D scenes, target pins, step clamping, 2D ground track, and HTML export."""
    res = run_simulation(spacecraft_cfg, load_preset("easy"), inclination_deg=51.6, num_orbits=1.0)

    r_km = res.r_BN_N_m / 1000.0
    lat_deg = np.degrees(np.arcsin(r_km[:, 2] / np.linalg.norm(r_km, axis=1)))
    assert abs(float(np.max(lat_deg)) - 51.6) < 0.5
    assert abs(float(np.min(lat_deg)) + 51.6) < 0.5

    fig_static = build_3d_orbit_visualizer(res, step_idx=150, animate=False)
    assert len(fig_static.data) >= 10
    assert len(fig_static.frames) == 0
    trace_names = {tr.name for tr in fig_static.data}
    assert "Imaging Ground Target" in trace_names
    assert "Ground Station" in trace_names

    # Out-of-bounds step indices must clamp cleanly to [0, n-1] without IndexError
    fig_lo = build_3d_orbit_visualizer(res, step_idx=-10, animate=False)
    fig_hi = build_3d_orbit_visualizer(res, step_idx=999_999, animate=False)
    assert len(fig_lo.data) == len(fig_static.data)
    assert len(fig_hi.data) == len(fig_static.data)

    fig_anim = build_3d_orbit_visualizer(res, step_idx=0, animate=True, max_anim_frames=40)
    assert len(fig_anim.frames) >= 20

    fig_2d = build_2d_ground_track_figure(res, step_idx=150)
    assert len(fig_2d.data) == 5

    html_file = save_3d_visualizer_html(res, tmp_path / "orbit_3d.html", animate=True)
    assert html_file.exists() and html_file.stat().st_size > 20_000


def test_3d_visualizer_readability_hud_and_trace_consolidation(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Ensure multi-orbit segments consolidate into <=25 traces and HUD/fonts stay legible."""
    res = run_simulation(spacecraft_cfg, load_preset("on_the_edge"))
    fig = build_3d_orbit_visualizer(res, step_idx=20, animate=True, max_anim_frames=25)

    assert len(fig.data) <= 25
    # Spacecraft body marker is the 3rd-to-last dynamic trace
    sc_marker = fig.data[-3]
    assert sc_marker.textfont.size >= 15
    assert fig.layout.legend.font.size >= 13
    assert fig.layout.scene.xaxis.tickfont.size >= 12
    assert fig.layout.uirevision == "orbit_3d_scene"

    # High-contrast telemetry HUD annotation must update on both initial layout and animation frames
    assert len(fig.layout.annotations) == 1
    assert "SoC:" in fig.layout.annotations[0].text
    assert len(fig.frames) > 5
    assert len(fig.frames[0].layout.annotations) == 1
    assert "SoC:" in fig.frames[0].layout.annotations[0].text


def test_eclipse_standby_label_in_visualizer_and_charts(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Ensure idle 'charging' renders as ECLIPSE STANDBY in shadow while active downlinks keep DOWNLINKING."""
    res = run_simulation(spacecraft_cfg, load_preset("easy"), num_orbits=1.0)

    sun_idx = next(
        i for i, (act, ecl) in enumerate(zip(res.activity_series, res.in_eclipse))
        if act == "charging" and not ecl
    )
    ecl_idx = next(
        i for i, (act, ecl) in enumerate(zip(res.activity_series, res.in_eclipse))
        if act == "charging" and ecl
    )

    fig_sun = build_3d_orbit_visualizer(res, step_idx=sun_idx, animate=False)
    assert "CHARGING" in fig_sun.data[-3].text[0]
    assert "CHARGING" in fig_sun.layout.annotations[0].text

    fig_ecl = build_3d_orbit_visualizer(res, step_idx=ecl_idx, animate=False)
    marker_text = fig_ecl.data[-3].text[0]
    hud_text = fig_ecl.layout.annotations[0].text
    assert "ECLIPSE STANDBY" in marker_text
    assert "CHARGING" not in marker_text
    assert "ECLIPSE STANDBY" in hud_text
    assert "CHARGING" not in hud_text
    assert any(trace.name == "Orbit: eclipse standby" for trace in fig_ecl.data)

    html_doc = build_realtime_visualizer_html(res, include_plotlyjs=False)
    assert '"act":"eclipse standby"' in html_doc

    fig_tel = build_telemetry_figure(res)
    assert any(trace.name == "Act: eclipse standby" for trace in fig_tel.data)

    # Scheduled eclipse activities (downlinking) must keep their own activity label
    res_edge = run_simulation(spacecraft_cfg, load_preset("on_the_edge"), num_orbits=1.0)
    dl_idx = next(
        i for i, (act, ecl) in enumerate(zip(res_edge.activity_series, res_edge.in_eclipse))
        if act == "downlinking" and ecl
    )
    fig_dl = build_3d_orbit_visualizer(res_edge, step_idx=dl_idx, animate=False)
    assert "DOWNLINKING" in fig_dl.data[-3].text[0]
    assert "ECLIPSE STANDBY" not in fig_dl.data[-3].text[0]


def test_dead_visual_state_in_visualizer(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify 3D scene and realtime player mark post-breach steps as DEAD and drop active target beams."""
    res_continue = run_simulation(spacecraft_cfg, load_preset("too_much"), halt_on_breach=False)
    assert res_continue.summary.first_breach_time_min is not None
    breach_t = res_continue.summary.first_breach_time_min

    pre_idx = int(np.where(res_continue.time_min < breach_t - 5.0)[0][0])
    post_idx = int(np.where(res_continue.time_min > breach_t + 5.0)[0][0])

    fig_pre = build_3d_orbit_visualizer(res_continue, step_idx=pre_idx, animate=False)
    assert "DEAD (LOW BATTERY)" not in fig_pre.data[-3].text[0]

    fig_post = build_3d_orbit_visualizer(res_continue, step_idx=post_idx, animate=False)
    assert "DEAD (LOW BATTERY)" in fig_post.data[-3].text[0]
    assert "DEAD" in fig_post.layout.annotations[0].text
    # Dead spacecraft must drop any active target/downlink beam and render only the muted nadir line
    assert fig_post.data[-1].name == "Nadir Sub-Sat Line"

    html_doc = build_realtime_visualizer_html(res_continue, include_plotlyjs=False)
    frames = _extract_embedded_json(html_doc, "FRAMES")
    dead_frames = [frame for frame in frames if frame["dead"] == 1]
    assert len(dead_frames) > 0
    assert all(frame["bt"] == 0 for frame in dead_frames)


def test_realtime_visualizer_xss_escaping_and_self_contained_html(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
    tmp_path: Path,
) -> None:
    """Verify </script> breakout escaping, absence of raw payloads, attribute escaping, and offline plotly.js."""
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

    html_no_js = build_realtime_visualizer_html(
        res_evil,
        include_plotlyjs=False,
        plotly_script_src='/static/plotly.js" onload="alert(1)',
    )
    assert "canvas3d" in html_no_js
    assert "canvas2d" in html_no_js
    assert "requestAnimationFrame" in html_no_js
    assert ".textContent" in html_no_js
    assert ".innerHTML" not in html_no_js
    # Escaped sequence must appear AND the raw unescaped breakout tag must NOT appear anywhere in the document
    assert "<\\/script><script>alert(1)<\\/script>" in html_no_js
    assert raw_xss not in html_no_js
    # Line/paragraph separators must be escaped inside the <script> block so JSON literals stay valid JS
    script_match = re.search(r"<script>\n(.*?)\n</script>", html_no_js, re.DOTALL)
    assert script_match is not None
    assert "\u2028" not in script_match.group(1)
    assert "\u2029" not in script_match.group(1)
    # Injected attribute payload must never appear in the Canvas HTML
    assert 'onload="alert(1)' not in html_no_js

    # Offline export is completely self-contained (zero CDN links) and compact (< 600 KB)
    html_doc = build_realtime_visualizer_html(res_evil, include_plotlyjs=True)
    assert 'src="https://cdn.plot.ly' not in html_doc
    assert 10_000 < len(html_doc) < 600_000

    static_html = save_3d_visualizer_html(res_evil, tmp_path / "offline_3d.html", animate=False)
    static_text = static_html.read_text(encoding="utf-8")
    assert 'src="https://cdn.plot.ly' not in static_text
    assert static_html.stat().st_size > 1_000_000


def test_realtime_visualizer_performance_optimizations(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify 2D marker decimation, Canvas cockpit controls, and decimated Plotly telemetry traces."""
    res_5orb = run_simulation(spacecraft_cfg, load_preset("easy"), num_orbits=5.0)

    fig_2d = build_2d_ground_track_figure(res_5orb, step_idx=0)
    assert len(fig_2d.data) == 5
    assert fig_2d.layout.paper_bgcolor == "#0b1220"
    assert fig_2d.layout.plot_bgcolor == "#060b19"
    # Static orbit & ground-track background traces are decimated instead of 5,600+ DOM nodes
    assert len(fig_2d.data[1].x) <= 600
    assert len(fig_2d.data[3].x) <= 600

    html_doc = build_realtime_visualizer_html(res_5orb)
    assert "canvas3d" in html_doc
    assert "canvas2d" in html_doc
    assert "sampleFrameAtTime" in html_doc
    assert "pendingIdx" in html_doc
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
        include_plotlyjs=False,
    )
    script_match = re.search(r"<script>\n(.*?)\n</script>", html_doc, re.DOTALL)
    assert script_match is not None

    js_file = tmp_path / "player_check.js"
    js_file.write_text(script_match.group(1), encoding="utf-8")
    proc = subprocess.run([node_exe, "--check", str(js_file)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"JS syntax check failed: {proc.stderr}"
