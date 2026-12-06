"""Unit tests for dashboard DataFrame transformations, bus overrides, and YAML roundtrips."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from spacecraft_power.dashboard_helpers import (
    ScenarioUpdate,
    apply_bus_overrides,
    build_updated_scenario,
    components_to_dataframe,
    dataframe_to_component_overrides,
    dataframe_to_events,
    events_to_dataframe,
    scenario_to_yaml_string,
)
from spacecraft_power.models import (
    OrbitSpec,
    ScenarioConfig,
    ScheduledEvent,
    SpacecraftConfig,
    load_scenario,
)


def test_dashboard_helpers_roundtrip_and_overrides(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
    tmp_path: Path,
) -> None:
    """Verify schedule/component UI table edits apply cleanly and round-trip through YAML export."""
    scen = load_preset("easy")

    # Schedule DataFrame round-trip
    ev_df = events_to_dataframe(scen.events)
    assert len(ev_df) == len(scen.events)
    rebuilt_events = dataframe_to_events(ev_df)
    assert len(rebuilt_events) == len(scen.events)
    assert rebuilt_events[0].activity == scen.events[0].activity

    # Component DataFrame power override round-trip
    comp_df = components_to_dataframe(spacecraft_cfg)
    comp_df.loc[(comp_df["component"] == "radio") & (comp_df["mode"] == "high"), "watts"] = 65.0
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

    # Export updated scenario to YAML and confirm values reload intact
    updated_scen = build_updated_scenario(
        scen,
        ScenarioUpdate(
            orbit=OrbitSpec(altitude_km=750.0, num_orbits=2.0, start_at="dawn", time_step_sec=10.0),
            initial_soc_pct=75.0,
            solar_mode="fixed_fraction",
            auto_eclipse_heaters=True,
            events=rebuilt_events,
        ),
    )
    yaml_out = tmp_path / "exported.yaml"
    yaml_out.write_text(scenario_to_yaml_string(updated_scen), encoding="utf-8")
    reloaded = load_scenario(yaml_out)
    assert reloaded.orbit.altitude_km == 750.0
    assert reloaded.solar_mode == "fixed_fraction"
    assert len(reloaded.events) == len(scen.events)


def test_lossless_event_roundtrip_preserves_optional_fields(
    spacecraft_cfg: SpacecraftConfig,
    tmp_path: Path,
) -> None:
    """Ensure editing events in the UI table preserves hidden target coordinates and mode overrides."""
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
    df.loc[0, "start_min"] = 12.0  # Simulate user shifting start time in UI editor
    rebuilt = dataframe_to_events(df, base_events=base_events)

    assert len(rebuilt) == 1
    assert rebuilt[0].start_sec == 720.0
    assert rebuilt[0].target_lon_deg == 42.5
    assert rebuilt[0].target_lat_deg == 12.0
    assert rebuilt[0].pointing == "ground_target"
    assert rebuilt[0].component_modes == {"camera": "high", "radio": "idle"}

    # Confirm preserved optional fields survive YAML serialization and validation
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
    reloaded.validate_against(spacecraft_cfg)
