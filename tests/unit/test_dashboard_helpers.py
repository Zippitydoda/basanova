"""Unit tests for dashboard DataFrame transformations, bus overrides, summary tables, and YAML roundtrips."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from basanova.dashboard_helpers import (
    ScenarioUpdate,
    apply_bus_overrides,
    build_updated_scenario,
    comparison_summary_df,
    component_energy_breakdown_df,
    components_to_dataframe,
    config_cache_key,
    dataframe_to_component_overrides,
    dataframe_to_events,
    events_to_dataframe,
    scenario_to_yaml_string,
)
from basanova.models import (
    ActivityTemplate,
    OrbitSpec,
    ScenarioConfig,
    ScheduledEvent,
    SpacecraftConfig,
    load_scenario,
)
from basanova.simulation import SimulationResult


def test_dashboard_helpers_roundtrip_and_overrides(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
    tmp_path: Path,
) -> None:
    """Verify schedule/component UI table edits apply immutably and round-trip all scenario flags through YAML."""
    scen = load_preset("easy")

    # Full schedule DataFrame round-trip: verify EVERY event's timing, activity, orbit, and label
    ev_df = events_to_dataframe(scen.events)
    assert len(ev_df) == len(scen.events)
    rebuilt_events = dataframe_to_events(ev_df)
    assert len(rebuilt_events) == len(scen.events)
    for orig, rebuilt in zip(scen.events, rebuilt_events):
        assert rebuilt.activity == orig.activity
        assert rebuilt.orbit == orig.orbit
        assert rebuilt.start_sec == pytest.approx(orig.start_sec, abs=1.0)
        assert rebuilt.duration_sec == pytest.approx(orig.duration_sec, abs=1.0)
        assert rebuilt.label == (orig.label or orig.activity)

    # Component DataFrame override round-trip including negative wattage clamping to 0.0 W
    orig_radio_high = spacecraft_cfg.components["radio"].power_for_mode("high")
    comp_df = components_to_dataframe(spacecraft_cfg)
    comp_df.loc[(comp_df["component"] == "radio") & (comp_df["mode"] == "high"), "watts"] = 65.0
    comp_df.loc[(comp_df["component"] == "camera") & (comp_df["mode"] == "low"), "watts"] = -15.0
    overrides = dataframe_to_component_overrides(comp_df)
    updated_sc = apply_bus_overrides(
        spacecraft_cfg,
        max_solar_power_w=260.0,
        battery_capacity_wh=600.0,
        min_soc_pct=25.0,
        component_watt_overrides=overrides,
    )
    assert updated_sc.solar_array.max_power_w == 260.0
    assert updated_sc.battery.capacity_wh == 600.0
    assert updated_sc.battery.min_soc_pct == 25.0
    assert updated_sc.components["radio"].power_for_mode("high") == 65.0
    assert updated_sc.components["camera"].power_for_mode("low") == 0.0
    # Original session-scoped spacecraft_cfg must remain unmutated
    assert spacecraft_cfg.components["radio"].power_for_mode("high") == orig_radio_high

    # Export updated scenario with halt_on_breach, auto_slew, and custom modes enabled, then verify reload
    updated_scen = build_updated_scenario(
        scen,
        ScenarioUpdate(
            orbit=OrbitSpec(
                altitude_km=750.0,
                inclination_deg=51.6,
                raan_deg=30.0,
                num_orbits=2.0,
                start_at="dawn",
                time_step_sec=10.0,
            ),
            initial_soc_pct=75.0,
            solar_mode="fixed_fraction",
            auto_eclipse_heaters=False,
            halt_on_breach=True,
            auto_slew=True,
            auto_slew_duration_sec=90.0,
            events=rebuilt_events,
            name="Exported Custom",
        ),
    )
    yaml_out = tmp_path / "exported.yaml"
    yaml_out.write_text(scenario_to_yaml_string(updated_scen), encoding="utf-8")
    reloaded = load_scenario(yaml_out)
    assert reloaded.name == "Exported Custom"
    assert reloaded.orbit.altitude_km == 750.0
    assert reloaded.orbit.inclination_deg == 51.6
    assert reloaded.orbit.raan_deg == 30.0
    assert reloaded.orbit.num_orbits == 2.0
    assert reloaded.orbit.time_step_sec == 10.0
    assert reloaded.initial_soc_pct == 75.0
    assert reloaded.solar_mode == "fixed_fraction"
    assert reloaded.auto_eclipse_heaters is False
    assert reloaded.halt_on_breach is True
    assert reloaded.auto_slew is True
    assert reloaded.auto_slew_duration_sec == pytest.approx(90.0)
    assert len(reloaded.events) == len(scen.events)


def test_lossless_event_roundtrip_preserves_optional_fields(
    spacecraft_cfg: SpacecraftConfig,
    tmp_path: Path,
) -> None:
    """Ensure editing events in the UI table preserves all hidden pointing, target, and mode overrides."""
    base_events = [
        ScheduledEvent(
            activity="imaging",
            start_sec=600.0,
            duration_sec=300.0,
            orbit=2,
            pointing="ground_target",
            boresight="camera",
            off_sun_deg=25.0,
            solar_fraction=0.55,
            target_lon_deg=42.5,
            target_lat_deg=12.0,
            component_modes={"camera": "high", "radio": "idle"},
            label="Target Alpha",
        )
    ]
    df = events_to_dataframe(base_events)
    df.loc[0, "start_min"] = 12.0  # Simulate user shifting start time in UI editor
    rebuilt = dataframe_to_events(df, base_events=base_events)

    assert len(rebuilt) == 1
    assert rebuilt[0].start_sec == 720.0
    assert rebuilt[0].pointing == "ground_target"
    assert rebuilt[0].boresight == "camera"
    assert rebuilt[0].off_sun_deg == 25.0
    assert rebuilt[0].solar_fraction == 0.55
    assert rebuilt[0].target_lon_deg == 42.5
    assert rebuilt[0].target_lat_deg == 12.0
    assert rebuilt[0].component_modes == {"camera": "high", "radio": "idle"}

    # Confirm preserved optional fields survive YAML serialization and schema validation
    scen = ScenarioConfig(
        name="Lossless Test",
        description="",
        orbit=OrbitSpec(),
        events=rebuilt,
    )
    yaml_path = tmp_path / "lossless.yaml"
    yaml_path.write_text(scenario_to_yaml_string(scen), encoding="utf-8")
    reloaded = load_scenario(yaml_path)
    assert reloaded.events[0].boresight == "camera"
    assert reloaded.events[0].off_sun_deg == 25.0
    assert reloaded.events[0].solar_fraction == 0.55
    assert reloaded.events[0].target_lon_deg == 42.5
    assert reloaded.events[0].target_lat_deg == 12.0
    assert reloaded.events[0].component_modes == {"camera": "high", "radio": "idle"}
    reloaded.validate_against(spacecraft_cfg)


def test_deleting_first_event_does_not_leak_metadata_to_shifted_row() -> None:
    """Verify deleting row 0 preserves row 1's own overrides instead of inheriting row 0's."""
    base_events = [
        ScheduledEvent(
            activity="imaging",
            start_sec=300.0,
            duration_sec=180.0,
            orbit=1,
            pointing="ground_target",
            boresight="camera",
            target_lon_deg=11.0,
            target_lat_deg=22.0,
            component_modes={"radio": "idle"},
            label="Target One",
        ),
        ScheduledEvent(
            activity="imaging",
            start_sec=900.0,
            duration_sec=240.0,
            orbit=1,
            pointing="nadir",
            boresight="camera",
            target_lon_deg=None,
            target_lat_deg=0.0,
            component_modes={},
            label="Target Two",
        ),
    ]
    df = events_to_dataframe(base_events)
    df_after_delete = df.iloc[1:].reset_index(drop=True)
    rebuilt = dataframe_to_events(df_after_delete, base_events=base_events)

    assert len(rebuilt) == 1
    assert rebuilt[0].label == "Target Two"
    assert rebuilt[0].pointing == "nadir"
    assert rebuilt[0].target_lon_deg is None
    assert rebuilt[0].component_modes == {}


def test_dataframe_to_events_fallback_matching_list_orbits_and_skipped_rows() -> None:
    """Verify fallback matching without _base_idx, list/absolute/blank orbits, new rows, and invalid row skipping."""
    base_events = [
        ScheduledEvent(
            activity="imaging",
            start_sec=300.0,
            duration_sec=120.0,
            orbit=[1, 3],
            target_lon_deg=15.0,
            label="Multi-Orbit Pass",
        )
    ]
    # Test empty events_to_dataframe schema and dataframe_to_events on empty table
    empty_df = events_to_dataframe([])
    assert list(empty_df.columns) == ["orbit", "start_min", "duration_min", "activity", "label", "_base_idx"]
    assert not dataframe_to_events(empty_df)

    # Drop _base_idx to exercise the fallback (orbit, activity, label) matcher plus valid orbit selectors
    df = pd.DataFrame(
        [
            {
                "orbit": "1, 3",
                "start_min": 6.0,
                "duration_min": 2.0,
                "activity": "imaging",
                "label": "Multi-Orbit Pass",
            },
            {"orbit": "absolute", "start_min": 10.0, "duration_min": 3.0, "activity": "downlinking", "label": "Abs DL"},
            {"orbit": None, "start_min": -2.0, "duration_min": 1.0, "activity": "warmup", "label": "Blank Orbit"},
            # Rows below should be silently skipped (blank activity, zero duration, NaN duration)
            {"orbit": "all", "start_min": 1.0, "duration_min": 2.0, "activity": "", "label": "Blank Act"},
            {"orbit": "all", "start_min": 1.0, "duration_min": 0.0, "activity": "warmup", "label": "Zero Dur"},
            {"orbit": "all", "start_min": 1.0, "duration_min": np.nan, "activity": "warmup", "label": "NaN Dur"},
        ]
    )
    rebuilt = dataframe_to_events(df, base_events=base_events)
    assert len(rebuilt) == 3
    # First row matched base_events[0] via fallback matcher and preserved target_lon_deg=15.0
    assert rebuilt[0].orbit == [1, 3]
    assert rebuilt[0].target_lon_deg == 15.0
    assert rebuilt[1].orbit == "absolute"
    # None orbit defaults to 'all' and negative start_min clamps to 0.0 s
    assert rebuilt[2].orbit == "all"
    assert rebuilt[2].start_sec == 0.0

    # Changing activity on an existing _base_idx row must drop the old base metadata
    df_with_idx = events_to_dataframe(base_events)
    df_with_idx.loc[0, "activity"] = "downlinking"
    rebuilt_changed = dataframe_to_events(df_with_idx, base_events=base_events)
    assert rebuilt_changed[0].target_lon_deg is None


@pytest.mark.parametrize("bad_orbit", ["abc", "1, bad", ",", "0", "-2", "1.5", "1, 0", "1, -2"])
def test_invalid_orbit_selector_raises_value_error(bad_orbit: str) -> None:
    """Verify malformed orbit selectors fail loudly instead of silently coercing to 'all'."""
    df = events_to_dataframe([ScheduledEvent(activity="imaging", start_sec=60.0, duration_sec=60.0)])
    df.loc[0, "orbit"] = bad_orbit
    with pytest.raises(ValueError, match="Invalid orbit selector"):
        dataframe_to_events(df)


def test_yaml_export_preserves_custom_activities_and_true_anomaly(
    spacecraft_cfg: SpacecraftConfig,
    tmp_path: Path,
) -> None:
    """Ensure scenario_to_yaml_string retains scenario-defined activities and initial_true_anomaly_deg."""
    custom_act = ActivityTemplate(
        name="calibration",
        pointing="off_sun",
        boresight="camera",
        solar_fraction=0.75,
        off_sun_deg=35.0,
        component_modes={"camera": "low"},
        description="Sensor dark-frame calibration",
    )
    scen = ScenarioConfig(
        name="Custom Activity Roundtrip",
        description="Test custom activity export.",
        orbit=OrbitSpec(start_at="angle", initial_true_anomaly_deg=123.5),
        activities={"calibration": custom_act},
        events=[ScheduledEvent(activity="calibration", start_sec=120.0, duration_sec=180.0, orbit=1)],
    )
    yaml_path = tmp_path / "custom_act.yaml"
    yaml_path.write_text(scenario_to_yaml_string(scen), encoding="utf-8")

    reloaded = load_scenario(yaml_path)
    reloaded.validate_against(spacecraft_cfg)
    assert reloaded.orbit.start_at == "angle"
    assert reloaded.orbit.initial_true_anomaly_deg == 123.5
    assert "calibration" in reloaded.activities
    assert reloaded.activities["calibration"].off_sun_deg == 35.0
    assert reloaded.activities["calibration"].component_modes == {"camera": "low"}


def test_config_cache_key_order_independent() -> None:
    """Verify config_cache_key yields identical keys regardless of dict insertion order."""
    s1 = ScenarioConfig(
        name="Order Test",
        description="",
        orbit=OrbitSpec(),
        default_component_modes={"radio": "idle", "camera": "off"},
    )
    s2 = ScenarioConfig(
        name="Order Test",
        description="",
        orbit=OrbitSpec(),
        default_component_modes={"camera": "off", "radio": "idle"},
    )
    assert config_cache_key(s1) == config_cache_key(s2)


def test_component_breakdown_and_comparison_summary_tables(
    make_stub_result: Callable[..., SimulationResult],
) -> None:
    """Verify exact energy share calculations, single-step fallback, and healthy/dead comparison table rows."""
    t_1hr = np.array([0.0, 1800.0, 3600.0])
    comps_1hr = {"flight_computer": np.full(3, 20.0), "radio": np.full(3, 30.0)}
    res_ok = make_stub_result(
        time_sec=t_1hr,
        component_power_w=comps_1hr,
        healthy=True,
        power_positive=True,
        breach_min=None,
        num_orbits=2.0,
    )
    res_dead = make_stub_result(
        time_sec=t_1hr,
        component_power_w=comps_1hr,
        healthy=False,
        power_positive=False,
        breach_min=142.34,
        num_orbits=2.0,
    )
    res_single = make_stub_result(
        time_sec=np.array([0.0]),
        component_power_w={"flight_computer": np.array([20.0]), "radio": np.array([30.0])},
    )

    # 1-hour stub: radio=30 W (30 Wh, 60%) sorts ahead of flight_computer=20 W (20 Wh, 40%)
    breakdown = component_energy_breakdown_df(res_ok)
    assert list(breakdown["Component"]) == ["Radio", "Flight Computer"]
    assert list(breakdown["Energy Used (Wh)"]) == [30.0, 20.0]
    assert list(breakdown["Share of Total Load (%)"]) == [60.0, 40.0]

    # Single-step edge case must not divide by zero
    single_df = component_energy_breakdown_df(res_single)
    assert len(single_df) == 2
    assert list(single_df["Energy Used (Wh)"]) == [0.0, 0.0]

    # Comparison summary must surface HEALTHY vs DEAD status, Power Positive flags, and Breach Time
    comp = comparison_summary_df([("Nominal", res_ok), ("Overloaded", res_dead)])
    assert list(comp["Status"]) == ["HEALTHY", "DEAD (<Limit)"]
    assert list(comp["Power Positive"]) == ["Yes", "No"]
    assert pd.isna(comp.loc[0, "Breach Time (min)"])
    assert comp.loc[1, "Breach Time (min)"] == pytest.approx(142.3)
