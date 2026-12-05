"""Automated tests for Stage 2 interactive Plotly charts, dashboard helpers, and Streamlit UI."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from spacecraft_power.dashboard_helpers import (
    apply_bus_overrides,
    build_updated_scenario,
    comparison_summary_df,
    component_energy_breakdown_df,
    components_to_dataframe,
    dataframe_to_component_overrides,
    dataframe_to_events,
    events_to_dataframe,
    scenario_to_yaml_string,
)
from spacecraft_power.models import load_scenario, load_spacecraft
from spacecraft_power.plotly_charts import build_comparison_figure, build_telemetry_figure
from spacecraft_power.simulation import run_simulation

ROOT = Path(__file__).resolve().parent.parent
SPACECRAFT_YAML = ROOT / "configs" / "spacecraft.yaml"
SCENARIOS_DIR = ROOT / "configs" / "scenarios"


def test_dashboard_helpers_roundtrip_and_overrides(tmp_path: Path):
    sc = load_spacecraft(SPACECRAFT_YAML)
    scen = load_scenario(SCENARIOS_DIR / "easy.yaml")

    # Schedule DataFrame round-trip
    ev_df = events_to_dataframe(scen.events)
    assert len(ev_df) == len(scen.events)
    rebuilt_events = dataframe_to_events(ev_df)
    assert len(rebuilt_events) == len(scen.events)
    assert rebuilt_events[0].activity == scen.events[0].activity

    # Component DataFrame override round-trip
    comp_df = components_to_dataframe(sc)
    comp_df.loc[(comp_df["component"] == "radio") & (comp_df["mode"] == "high"), "watts"] = 65.0
    overrides = dataframe_to_component_overrides(comp_df)
    updated_sc = apply_bus_overrides(
        sc,
        max_solar_power_w=260.0,
        battery_capacity_wh=600.0,
        min_soc_pct=25.0,
        component_watt_overrides=overrides,
    )
    assert updated_sc.solar_array.max_power_w == 260.0
    assert updated_sc.battery.capacity_wh == 600.0
    assert updated_sc.battery.min_soc_pct == 25.0
    assert updated_sc.components["radio"].power_for_mode("high") == 65.0

    # Updated scenario + YAML export round-trip
    updated_scen = build_updated_scenario(
        scen,
        altitude_km=750.0,
        num_orbits=2.0,
        start_at="dawn",
        time_step_sec=10.0,
        initial_soc_pct=75.0,
        solar_mode="fixed_fraction",
        auto_eclipse_heaters=True,
        events=rebuilt_events,
    )
    yaml_out = tmp_path / "exported.yaml"
    yaml_out.write_text(scenario_to_yaml_string(updated_scen), encoding="utf-8")
    reloaded = load_scenario(yaml_out)
    assert reloaded.orbit.altitude_km == 750.0
    assert reloaded.solar_mode == "fixed_fraction"
    assert len(reloaded.events) == len(scen.events)


def test_plotly_telemetry_and_comparison_figures():
    sc = load_spacecraft(SPACECRAFT_YAML)
    res_easy = run_simulation(sc, load_scenario(SCENARIOS_DIR / "easy.yaml"), num_orbits=1.0)
    res_too_much = run_simulation(sc, load_scenario(SCENARIOS_DIR / "too_much.yaml"), num_orbits=1.0)

    fig_tel = build_telemetry_figure(res_easy, x_mode="minutes")
    assert len(fig_tel.data) >= 12

    breakdown_df = component_energy_breakdown_df(res_easy)
    assert len(breakdown_df) == len(sc.components)
    assert abs(float(breakdown_df["Share of Total Load (%)"].sum()) - 100.0) < 0.5

    named = [("Easy", res_easy), ("Too Much", res_too_much)]
    comp_df = comparison_summary_df(named)
    assert len(comp_df) == 2
    fig_comp = build_comparison_figure(named, x_mode="orbits")
    assert len(fig_comp.data) == 6  # 3 traces per run * 2 runs


def test_streamlit_app_renders_and_compares_runs():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception

    # Pin the initial run to comparison
    pin_buttons = [b for b in at.button if "Save Run to Comparison" in b.label]
    assert len(pin_buttons) == 1
    pin_buttons[0].click().run()
    assert not at.exception
    assert len(at.session_state["pinned_runs"]) == 1

    # Load all 4 starter scenarios in Compare Runs tab
    load_all_buttons = [b for b in at.button if "Load All 4 Starter Scenarios" in b.label]
    assert len(load_all_buttons) == 1
    load_all_buttons[0].click().run()
    assert not at.exception
    assert len(at.session_state["pinned_runs"]) == 4
