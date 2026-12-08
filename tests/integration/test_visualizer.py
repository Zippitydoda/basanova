"""Integration tests for Plotly telemetry charts and Stage 3 3D/2D visualizers."""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from spacecraft_power.dashboard_helpers import comparison_summary_df, component_energy_breakdown_df
from spacecraft_power.models import ScenarioConfig, SpacecraftConfig
from spacecraft_power.plotly_charts import build_comparison_figure, build_telemetry_figure
from spacecraft_power.simulation import run_simulation
from spacecraft_power.visualizer import (
    build_2d_ground_track_figure,
    build_3d_orbit_visualizer,
    build_realtime_visualizer_html,
    save_3d_visualizer_html,
)


def test_plotly_telemetry_and_comparison_figures(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify Plotly single-run telemetry, component breakdown, and multi-run comparison figures."""
    res_easy = run_simulation(spacecraft_cfg, load_preset("easy"), num_orbits=1.0)
    res_too_much = run_simulation(spacecraft_cfg, load_preset("too_much"), num_orbits=1.0)

    fig_tel = build_telemetry_figure(res_easy, x_mode="minutes")
    assert len(fig_tel.data) >= 12

    breakdown_df = component_energy_breakdown_df(res_easy)
    assert len(breakdown_df) == len(spacecraft_cfg.components)
    assert abs(float(breakdown_df["Share of Total Load (%)"].sum()) - 100.0) < 0.5

    named = [("Easy", res_easy), ("Too Much", res_too_much)]
    comp_df = comparison_summary_df(named)
    assert len(comp_df) == 2
    fig_comp = build_comparison_figure(named, x_mode="orbits")
    assert len(fig_comp.data) == 6  # 3 traces (SoC, Solar, Load) per run * 2 runs


def test_3d_orbit_visualizer_and_ground_track(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
    tmp_path: Path,
) -> None:
    """Verify static/animated 3D scenes, 2D ground track traces, and standalone HTML export."""
    res = run_simulation(spacecraft_cfg, load_preset("easy"), inclination_deg=51.6, num_orbits=1.0)

    r_km = res.r_BN_N_m / 1000.0
    lat_deg = np.degrees(np.arcsin(r_km[:, 2] / np.linalg.norm(r_km, axis=1)))
    assert abs(float(np.max(lat_deg)) - 51.6) < 0.5
    assert abs(float(np.min(lat_deg)) + 51.6) < 0.5

    fig_static = build_3d_orbit_visualizer(res, step_idx=150, animate=False)
    assert len(fig_static.data) >= 10
    assert len(fig_static.frames) == 0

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
    """Verify the 3D scene and realtime player mark timesteps at/after breach as DEAD (LOW BATTERY)."""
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

    html_doc = build_realtime_visualizer_html(res_continue, include_plotlyjs=False)
    assert '"dead":1' in html_doc


def test_realtime_visualizer_xss_escaping_and_self_contained_html(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
    tmp_path: Path,
) -> None:
    """Verify </script> breakout escaping, DOM textContent safety, and offline inline plotly.js."""
    basic = load_preset("basic")
    evil_act = dataclasses.replace(spacecraft_cfg.activities["charging"], name="</script><script>alert(1)</script>")
    sc_evil = dataclasses.replace(spacecraft_cfg, activities={**spacecraft_cfg.activities, evil_act.name: evil_act})
    scen_evil = dataclasses.replace(basic, default_activity=evil_act.name)
    res_evil = run_simulation(sc_evil, scen_evil)

    html_no_js = build_realtime_visualizer_html(res_evil, include_plotlyjs=False)
    assert "Plotly.restyle" in html_no_js
    assert "requestAnimationFrame" in html_no_js
    assert ".textContent" in html_no_js
    assert ".innerHTML" not in html_no_js
    assert "<\\/script><script>alert(1)<\\/script>" in html_no_js

    # Offline export must inline plotly.js instead of pulling from external CDNs
    html_doc = build_realtime_visualizer_html(res_evil, include_plotlyjs=True)
    assert 'src="https://cdn.plot.ly' not in html_doc
    assert len(html_doc) > 1_000_000

    static_html = save_3d_visualizer_html(res_evil, tmp_path / "offline_3d.html", animate=False)
    static_text = static_html.read_text(encoding="utf-8")
    assert 'src="https://cdn.plot.ly' not in static_text
    assert static_html.stat().st_size > 1_000_000


def test_realtime_visualizer_performance_optimizations(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify 2D marker decimation and batched/interpolated realtime JS loop hooks are present."""
    res_5orb = run_simulation(spacecraft_cfg, load_preset("easy"), num_orbits=5.0)

    fig_2d = build_2d_ground_track_figure(res_5orb, step_idx=0)
    assert len(fig_2d.data) == 5
    # Static orbit & ground-track background traces are decimated instead of 5,600+ DOM nodes
    assert len(fig_2d.data[1].x) <= 600
    assert len(fig_2d.data[3].x) <= 600

    html_doc = build_realtime_visualizer_html(res_5orb, include_plotlyjs=False)
    assert "META.dyn3d" in html_doc
    assert "sampleFrameAtTime" in html_doc
    assert "lastStyleKey" in html_doc
    assert "pendingIdx" in html_doc


def _extract_embedded_json(html_doc: str, var_name: str) -> dict:
    match = re.search(rf"const {var_name} = (.*?);\n", html_doc)
    assert match is not None
    return json.loads(match.group(1).replace("<\\/", "</").replace("<\\!--", "<!--"))


def test_realtime_visualizer_placeholder_safety_trace_names_and_js_syntax(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
    tmp_path: Path,
) -> None:
    """Verify single-pass template substitution, dynamic trace-name resolution, and valid JS syntax."""
    tricky_sc = dataclasses.replace(spacecraft_cfg, name="Sat __FIG3D_JSON__ <!--test-->")
    html_doc = build_realtime_visualizer_html(
        run_simulation(tricky_sc, load_preset("basic")),
        include_plotlyjs=False,
    )
    assert "<title>Sat __FIG3D_JSON__ &lt;!--test--&gt; — 3D Orbit &amp; Attitude Visualizer</title>" in html_doc
    assert "<\\!--test-->" in html_doc

    fig3d_obj = _extract_embedded_json(html_doc, "FIG3D")
    fig2d_obj = _extract_embedded_json(html_doc, "FIG2D")
    meta_obj = _extract_embedded_json(html_doc, "META")

    dyn3d_names = [fig3d_obj["data"][idx]["name"] for idx in meta_obj["dyn3d"]]
    assert dyn3d_names[0] == "Spacecraft"
    assert dyn3d_names[1] == "Solar Array Normal"
    assert dyn3d_names[2] in {"Target / Downlink Beam", "Nadir Sub-Sat Line"}
    assert [fig2d_obj["data"][idx]["name"] for idx in meta_obj["dyn2d"]] == ["Spacecraft Now", "Sub-Sat Point"]

    script_match = re.search(r"<script>\n(.*?)\n</script>", html_doc, re.DOTALL)
    assert script_match is not None
    node_exe = shutil.which("node")
    if node_exe is not None:
        js_file = tmp_path / "player_check.js"
        js_file.write_text(script_match.group(1), encoding="utf-8")
        proc = subprocess.run([node_exe, "--check", str(js_file)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"JS syntax check failed: {proc.stderr}"
