"""Automated tests for Stage 3 3D orbit/attitude visualizer, inclined/SSO orbits, and Vizard export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

from spacecraft_power.cli import main as cli_main
from spacecraft_power.models import load_scenario, load_spacecraft
from spacecraft_power.plotly_charts import build_telemetry_figure
from spacecraft_power.simulation import run_simulation
from spacecraft_power.visualizer import (
    build_2d_ground_track_figure,
    build_3d_orbit_visualizer,
    build_realtime_visualizer_html,
    save_3d_visualizer_html,
)

ROOT = Path(__file__).resolve().parent.parent
SPACECRAFT_YAML = ROOT / "configs" / "spacecraft.yaml"
SCENARIOS_DIR = ROOT / "configs" / "scenarios"


def test_3d_orbit_visualizer_and_ground_track(tmp_path: Path):
    sc = load_spacecraft(SPACECRAFT_YAML)
    scen = load_scenario(SCENARIOS_DIR / "easy.yaml")
    res = run_simulation(sc, scen, inclination_deg=51.6, num_orbits=1.0)

    # Check latitude excursion on 51.6 deg inclined ISS-like orbit
    r_km = res.r_BN_N_m / 1000.0
    lat_deg = np.degrees(np.arcsin(r_km[:, 2] / np.linalg.norm(r_km, axis=1)))
    assert abs(float(np.max(lat_deg)) - 51.6) < 0.5
    assert abs(float(np.min(lat_deg)) + 51.6) < 0.5

    # Static & animated 3D visualizer
    fig_static = build_3d_orbit_visualizer(res, step_idx=150, animate=False)
    assert len(fig_static.data) >= 10
    assert len(fig_static.frames) == 0

    fig_anim = build_3d_orbit_visualizer(res, step_idx=0, animate=True, max_anim_frames=40)
    assert len(fig_anim.frames) >= 20

    # 2D companion figure
    fig_2d = build_2d_ground_track_figure(res, step_idx=150)
    assert len(fig_2d.data) == 5

    # Standalone HTML export
    html_file = save_3d_visualizer_html(res, tmp_path / "orbit_3d.html", animate=True)
    assert html_file.exists() and html_file.stat().st_size > 20_000


def test_dawn_dusk_sso_eliminates_eclipse():
    sc = load_spacecraft(SPACECRAFT_YAML)
    scen = load_scenario(SCENARIOS_DIR / "basic.yaml")

    res_eq = run_simulation(sc, scen, altitude_km=500.0, inclination_deg=0.0, raan_deg=0.0)
    res_sso = run_simulation(sc, scen, altitude_km=500.0, inclination_deg=97.4, raan_deg=90.0)

    assert 0.60 < res_eq.summary.sunlight_fraction < 0.65
    # Dawn-dusk terminator plane (RAAN=90 deg) at 500 km clears Earth's shadow completely
    assert res_sso.summary.sunlight_fraction > 0.999
    assert res_sso.summary.eclipse_duration_min_per_orbit < 0.05


def test_cli_exports_viz_html_and_vizard_bin(tmp_path: Path):
    html_out = tmp_path / "viz3d.html"
    bin_out = tmp_path / "vizard_sim.bin"
    rc = cli_main(
        [
            "--spacecraft",
            str(SPACECRAFT_YAML),
            "--scenario",
            str(SCENARIOS_DIR / "easy.yaml"),
            "--orbits",
            "1",
            "--inclination-deg",
            "51.6",
            "--no-plot",
            "--viz-html",
            str(html_out),
            "--vizard-bin",
            str(bin_out),
        ]
    )
    assert rc == 0
    assert html_out.exists() and html_out.stat().st_size > 20_000
    assert bin_out.exists() and bin_out.stat().st_size > 10_000


def test_streamlit_stage3_visualizer_and_vizard_button():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=35)
    at.run()
    assert not at.exception

    # Click Vizard binary generator button inside Stage 3 tab
    viz_buttons = [b for b in at.button if "Generate Basilisk Vizard Binary" in b.label]
    assert len(viz_buttons) == 1
    viz_buttons[0].click().run()
    assert not at.exception
    assert len(at.session_state["vizard_bin_bytes"]) > 10_000


def test_eclipse_standby_label_in_visualizer_and_charts():
    sc = load_spacecraft(SPACECRAFT_YAML)
    easy = load_scenario(SCENARIOS_DIR / "easy.yaml")
    res = run_simulation(sc, easy, num_orbits=1.0)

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

    edge = load_scenario(SCENARIOS_DIR / "on_the_edge.yaml")
    res_edge = run_simulation(sc, edge, num_orbits=1.0)
    dl_idx = next(
        i for i, (act, ecl) in enumerate(zip(res_edge.activity_series, res_edge.in_eclipse))
        if act == "downlinking" and ecl
    )
    fig_dl = build_3d_orbit_visualizer(res_edge, step_idx=dl_idx, animate=False)
    assert "DOWNLINKING" in fig_dl.data[-3].text[0]
    assert "ECLIPSE STANDBY" not in fig_dl.data[-3].text[0]


def test_realtime_visualizer_performance_optimizations():
    sc = load_spacecraft(SPACECRAFT_YAML)
    easy = load_scenario(SCENARIOS_DIR / "easy.yaml")
    res_5orb = run_simulation(sc, easy, num_orbits=5.0)

    fig_2d = build_2d_ground_track_figure(res_5orb, step_idx=0)
    assert len(fig_2d.data) == 5
    # Static background orbit & ground-track traces are decimated instead of 5,600+ DOM markers
    assert len(fig_2d.data[1].x) <= 600
    assert len(fig_2d.data[3].x) <= 600

    html_doc = build_realtime_visualizer_html(res_5orb, include_plotlyjs=False)
    assert "META.dyn3d" in html_doc
    assert "sampleFrameAtTime" in html_doc
    assert "lastStyleKey" in html_doc
