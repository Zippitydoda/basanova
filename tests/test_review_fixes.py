"""Regression tests covering all P0, P1, and P2 code review fixes."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from spacecraft_power.dashboard_helpers import (
    dataframe_to_events,
    events_to_dataframe,
    scenario_to_yaml_string,
)
from spacecraft_power.kinematics import circular_position_N, off_sun_dcm_BN
from spacecraft_power.models import (
    ComponentSpec,
    OrbitSpec,
    ScenarioConfig,
    ScheduledEvent,
    load_scenario,
    load_spacecraft,
)
from spacecraft_power.simulation import compute_orbit_parameters, run_simulation
from spacecraft_power.telemetry_utils import export_timeseries_csv, sanitize_csv_cell
from spacecraft_power.verification import verify_constant_load_single_orbit
from spacecraft_power.visualizer import (
    build_3d_orbit_visualizer,
    build_realtime_visualizer_html,
    save_3d_visualizer_html,
)

ROOT = Path(__file__).resolve().parent.parent
SPACECRAFT_YAML = ROOT / "configs" / "spacecraft.yaml"
SCENARIOS_DIR = ROOT / "configs" / "scenarios"


def test_off_sun_dcm_collinear_z_sun_does_not_crash():
    panel_B = np.array([0.0, 0.0, 1.0])
    for sz in (1.0, -1.0):
        sun_N = np.array([0.0, 0.0, sz])
        dcm = off_sun_dcm_BN(panel_B, sun_N, math.radians(30.0))
        assert np.allclose(dcm @ dcm.T, np.eye(3), atol=1e-9)
        panel_N = dcm.T @ panel_B
        assert abs(float(np.dot(panel_N, sun_N)) - math.cos(math.radians(30.0))) < 1e-6


def test_compute_orbit_parameters_3d_inclined_and_raan():
    # ISS-like inclined orbit with RAAN=45 deg
    _, req, r_orb, _, f0_dawn = compute_orbit_parameters(
        500.0, start_at="dawn", inclination_deg=51.6, raan_deg=45.0
    )
    _, _, _, _, f0_noon = compute_orbit_parameters(
        500.0, start_at="noon", inclination_deg=51.6, raan_deg=45.0
    )
    r_noon = circular_position_N(r_orb, math.radians(51.6), f0_noon, raan_rad=math.radians(45.0))
    # Noon must be on sunward side (x > 0) and maximize r_x over the orbit
    assert r_noon[0] > 0.0
    samples_x = [
        circular_position_N(r_orb, math.radians(51.6), th, raan_rad=math.radians(45.0))[0]
        for th in np.linspace(0.0, 2.0 * math.pi, 360)
    ]
    assert r_noon[0] >= max(samples_x) - 10.0

    # Dawn must be on night/terminator boundary: x <= 0 and perpendicular distance ~ req
    r_dawn = circular_position_N(r_orb, math.radians(51.6), f0_dawn, raan_rad=math.radians(45.0))
    assert r_dawn[0] <= 1e-6
    perp_dist = math.hypot(r_dawn[1], r_dawn[2])
    assert abs(perp_dist - req) < 1.0

    # Dawn-dusk SSO (no eclipse): dawn starts on morning terminator x == 0
    _, _, _, _, f0_sso = compute_orbit_parameters(
        500.0, start_at="dawn", inclination_deg=97.4, raan_deg=90.0
    )
    r_sso = circular_position_N(r_orb, math.radians(97.4), f0_sso, raan_rad=math.radians(90.0))
    assert abs(r_sso[0]) < 1.0


def test_many_components_above_30_no_priority_inversion():
    base_sc = load_spacecraft(SPACECRAFT_YAML)
    basic_scen = load_scenario(SCENARIOS_DIR / "basic.yaml")

    # Replace components with 35 x 2 W constant sinks = 70 W total
    many_comps = {
        f"sensor_{i:02d}": ComponentSpec(
            name=f"sensor_{i:02d}",
            modes={"on": 2.0},
            default_mode="on",
        )
        for i in range(35)
    }
    sc_35 = dataclasses.replace(
        base_sc,
        components=many_comps,
        activities={"charging": base_sc.activities["charging"]},
    )
    scen_35 = dataclasses.replace(
        basic_scen,
        default_component_modes={},
        events=[],
    )
    res = run_simulation(sc_35, scen_35)
    assert np.allclose(res.total_load_w, 70.0, atol=1e-6)
    expected_load_wh = 70.0 * (res.time_sec[-1] / 3600.0)
    assert abs(res.summary.total_energy_consumed_wh - expected_load_wh) < 0.05


def test_overlapping_events_rejected_while_adjacent_allowed():
    sc = load_spacecraft(SPACECRAFT_YAML)
    easy = load_scenario(SCENARIOS_DIR / "easy.yaml")

    # Adjacent events (end == next start) in easy.yaml must pass
    easy.validate_against(sc)

    # Overlapping events must raise ValueError
    overlapping = dataclasses.replace(
        easy,
        events=[
            ScheduledEvent(activity="imaging", start_sec=600.0, duration_sec=300.0, orbit=1, label="A"),
            ScheduledEvent(activity="downlinking", start_sec=720.0, duration_sec=240.0, orbit=1, label="B"),
        ],
    )
    with pytest.raises(ValueError, match="Overlapping"):
        overlapping.validate_against(sc)


def test_max_steps_dos_guard():
    sc = load_spacecraft(SPACECRAFT_YAML)
    basic = load_scenario(SCENARIOS_DIR / "basic.yaml")
    huge_orbit = dataclasses.replace(basic.orbit, num_orbits=10000.0, time_step_sec=0.01)
    huge_scen = dataclasses.replace(basic, orbit=huge_orbit)
    with pytest.raises(ValueError, match="exceeds safety limit"):
        huge_scen.validate_against(sc)


def test_verification_rejects_non_constant_and_inclined_scenarios():
    sc = load_spacecraft(SPACECRAFT_YAML)
    easy = load_scenario(SCENARIOS_DIR / "easy.yaml")
    basic = load_scenario(SCENARIOS_DIR / "basic.yaml")

    with pytest.raises(ValueError, match="no scheduled events"):
        verify_constant_load_single_orbit(sc, easy)

    inclined = dataclasses.replace(
        basic,
        orbit=dataclasses.replace(basic.orbit, inclination_deg=51.6),
    )
    with pytest.raises(ValueError, match="equatorial"):
        verify_constant_load_single_orbit(sc, inclined)


def test_csv_formula_sanitization_and_self_contained_html(tmp_path: Path):
    assert sanitize_csv_cell("=CMD|'/C calc'!A0") == "'=CMD|'/C calc'!A0"
    assert sanitize_csv_cell("+1+1") == "'+1+1"
    assert sanitize_csv_cell("-1+1") == "'-1+1"
    assert sanitize_csv_cell("@SUM(A1)") == "'@SUM(A1)"
    assert sanitize_csv_cell(-50.0) == -50.0

    sc = load_spacecraft(SPACECRAFT_YAML)
    basic = load_scenario(SCENARIOS_DIR / "basic.yaml")
    # Inject a formula-like activity name to verify CSV output sanitization
    evil_act = dataclasses.replace(sc.activities["charging"], name="=1+1")
    sc_evil = dataclasses.replace(sc, activities={**sc.activities, "=1+1": evil_act})
    scen_evil = dataclasses.replace(basic, default_activity="=1+1")
    res = run_simulation(sc_evil, scen_evil)

    csv_path = export_timeseries_csv(res, tmp_path / "safe.csv")
    csv_text = csv_path.read_text(encoding="utf-8")
    assert "'=1+1" in csv_text
    assert ",-50.0," in csv_text  # numeric negative power untouched

    # Self-contained HTML export must embed plotly.js inline instead of <script src="https://cdn.plot.ly/...">
    html_path = save_3d_visualizer_html(res, tmp_path / "offline_3d.html", animate=False)
    html_text = html_path.read_text(encoding="utf-8")
    assert 'src="https://cdn.plot.ly' not in html_text
    assert html_path.stat().st_size > 1_000_000


def test_vizard_requires_bin_extension(tmp_path: Path):
    sc = load_spacecraft(SPACECRAFT_YAML)
    basic = load_scenario(SCENARIOS_DIR / "basic.yaml")
    with pytest.raises(ValueError, match=r"\.bin"):
        run_simulation(sc, basic, vizard_save_path=tmp_path / "not_a_bin.txt")


def test_lossless_event_roundtrip_preserves_optional_fields(tmp_path: Path):
    sc = load_spacecraft(SPACECRAFT_YAML)
    base_events = [
        ScheduledEvent(
            activity="imaging",
            start_sec=600.0,
            duration_sec=300.0,
            orbit=1,
            pointing="ground_target",
            boresight="camera",
            target_lon_deg=42.5,
            target_lat_deg=12.0,
            component_modes={"camera": "high", "radio": "idle"},
            label="Target Alpha",
        )
    ]
    df = events_to_dataframe(base_events)
    df.loc[0, "start_min"] = 12.0  # simulate user editing start time in UI
    rebuilt = dataframe_to_events(df, base_events=base_events)

    assert len(rebuilt) == 1
    assert rebuilt[0].start_sec == 720.0
    assert rebuilt[0].target_lon_deg == 42.5
    assert rebuilt[0].target_lat_deg == 12.0
    assert rebuilt[0].pointing == "ground_target"
    assert rebuilt[0].component_modes == {"camera": "high", "radio": "idle"}

    scen = ScenarioConfig(
        name="Lossless Test",
        description="",
        orbit=OrbitSpec(),
        events=rebuilt,
    )
    yaml_path = tmp_path / "lossless.yaml"
    yaml_path.write_text(scenario_to_yaml_string(scen), encoding="utf-8")
    reloaded = load_scenario(yaml_path)
    assert reloaded.events[0].target_lon_deg == 42.5
    assert reloaded.events[0].target_lat_deg == 12.0
    assert reloaded.events[0].component_modes == {"camera": "high", "radio": "idle"}
    reloaded.validate_against(sc)


def test_no_unsafe_html_and_vizard_invalidated_on_param_change():
    dashboard_src = (ROOT / "src" / "spacecraft_power" / "dashboard.py").read_text(encoding="utf-8")
    assert "unsafe_allow_html" not in dashboard_src

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=35)
    at.run()
    assert not at.exception

    # Generate Vizard binary for current settings
    viz_buttons = [b for b in at.button if "Generate Basilisk Vizard Binary" in b.label]
    viz_buttons[0].click().run()
    assert not at.exception
    assert "vizard_bin_bytes" in at.session_state

    # Change solar array wattage slider -> stale Vizard bytes must be invalidated
    solar_sliders = [s for s in at.slider if "Solar Array Max Power" in s.label]
    assert len(solar_sliders) == 1
    solar_sliders[0].set_value(300.0).run()
    assert not at.exception
    assert "vizard_bin_bytes" not in at.session_state


def test_3d_visualizer_readability_hud_and_trace_consolidation():
    sc = load_spacecraft(SPACECRAFT_YAML)
    edge = load_scenario(SCENARIOS_DIR / "on_the_edge.yaml")
    res = run_simulation(sc, edge)

    fig = build_3d_orbit_visualizer(res, step_idx=20, animate=True, max_anim_frames=25)

    # Consolidated traces: 5-orbit on_the_edge has dozens of segments, but <= 25 traces total
    assert len(fig.data) <= 25

    # Spacecraft marker is the 3rd-to-last dynamic trace
    sc_marker = fig.data[-3]
    assert sc_marker.textfont.size >= 15
    assert fig.layout.legend.font.size >= 13
    assert fig.layout.scene.xaxis.tickfont.size >= 12
    assert fig.layout.uirevision == "orbit_3d_scene"

    # High-contrast live HUD annotation on initial figure and animation frames
    assert len(fig.layout.annotations) == 1
    assert "SoC:" in fig.layout.annotations[0].text
    assert len(fig.frames) > 5
    assert len(fig.frames[0].layout.annotations) == 1
    assert "SoC:" in fig.frames[0].layout.annotations[0].text


def test_realtime_client_restyle_player_and_dashboard_integration():
    sc = load_spacecraft(SPACECRAFT_YAML)
    basic = load_scenario(SCENARIOS_DIR / "basic.yaml")
    # Verify </script> breakout is safely escaped in embedded JSON
    evil_act = dataclasses.replace(sc.activities["charging"], name="</script><script>alert(1)</script>")
    sc_evil = dataclasses.replace(sc, activities={**sc.activities, evil_act.name: evil_act})
    scen_evil = dataclasses.replace(basic, default_activity=evil_act.name)
    res_evil = run_simulation(sc_evil, scen_evil)

    html_no_js = build_realtime_visualizer_html(res_evil, include_plotlyjs=False)
    assert "Plotly.restyle" in html_no_js
    assert "requestAnimationFrame" in html_no_js
    assert ".textContent" in html_no_js
    assert ".innerHTML" not in html_no_js
    assert "<\\/script><script>alert(1)<\\/script>" in html_no_js

    html_doc = build_realtime_visualizer_html(res_evil, include_plotlyjs=True)
    assert 'src="https://cdn.plot.ly' not in html_doc
    assert len(html_doc) > 1_000_000

    dashboard_src = (ROOT / "src" / "spacecraft_power" / "dashboard.py").read_text(encoding="utf-8")
    assert "components.html" in dashboard_src
    assert "@st.fragment" not in dashboard_src
    assert "unsafe_allow_html" not in dashboard_src

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=35)
    at.run()
    assert not at.exception

    prep_buttons = [b for b in at.button if "Prepare Standalone 3D Visualizer" in b.label]
    assert len(prep_buttons) == 1
    prep_buttons[0].click().run()
    assert not at.exception
    assert b"Plotly.restyle" in at.session_state["viz_html_bytes"]
