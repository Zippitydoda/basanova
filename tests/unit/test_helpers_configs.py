"""Unit tests for bus/scenario overrides, cache keys, YAML export, and comparison summaries."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")

# pylint: disable=wrong-import-position
from basanova.helpers.components import (
    components_to_dataframe,
    dataframe_to_component_overrides,
)
from basanova.helpers.configs import (
    BusOverrides,
    ScenarioUpdate,
    apply_bus_overrides,
    build_updated_scenario,
    comparison_summary_df,
    config_cache_key,
    spacecraft_to_yaml,
)
from basanova.helpers.schedule import dataframe_to_events, events_to_dataframe
from basanova.models import (
    ActivityTemplate,
    ComponentSpec,
    OrbitSpec,
    ScenarioConfig,
    SpacecraftConfig,
    load_spacecraft,
)
from basanova.results import SimulationResult
# pylint: enable=wrong-import-position


def test_dashboard_helpers_roundtrip_and_overrides(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify schedule/component UI table edits apply immutably to spacecraft and scenario configs."""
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
        BusOverrides(
            max_solar_power_w=260.0,
            battery_capacity_wh=600.0,
            min_soc_pct=25.0,
            component_watt_overrides=overrides,
        ),
    )
    assert updated_sc.solar_array.max_power_w == 260.0
    assert updated_sc.battery.capacity_wh == 600.0
    assert updated_sc.battery.min_soc_pct == 25.0
    assert updated_sc.components["radio"].power_for_mode("high") == 65.0
    assert updated_sc.components["camera"].power_for_mode("low") == 0.0
    # Original session-scoped spacecraft_cfg must remain unmutated
    assert spacecraft_cfg.components["radio"].power_for_mode("high") == orig_radio_high

    # Build updated scenario with custom orbit, initial SoC, and edited event list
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
            auto_eclipse_heaters=False,
            events=rebuilt_events,
            name="Exported Custom",
        ),
    )
    updated_scen.validate_against(updated_sc)
    assert updated_scen.name == "Exported Custom"
    assert updated_scen.orbit.altitude_km == 750.0
    assert updated_scen.orbit.inclination_deg == 51.6
    assert updated_scen.orbit.raan_deg == 30.0
    assert updated_scen.orbit.num_orbits == 2.0
    assert updated_scen.orbit.time_step_sec == 10.0
    assert updated_scen.initial_soc_pct == 75.0
    assert updated_scen.auto_eclipse_heaters is False
    assert len(updated_scen.events) == len(scen.events)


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


def test_comparison_summary_table(
    make_stub_result: Callable[..., SimulationResult],
) -> None:
    """Verify healthy vs dead status, Power Positive flags, and Breach Time in comparison_summary_df."""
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

    comp = comparison_summary_df([("Nominal", res_ok), ("Overloaded", res_dead)])
    assert list(comp["Status"]) == ["HEALTHY", "DEAD (<Limit)"]
    assert list(comp["Power Positive"]) == ["Yes", "No"]
    assert pd.isna(comp.loc[0, "Breach Time (min)"])
    assert comp.loc[1, "Breach Time (min)"] == pytest.approx(142.3)


def test_spacecraft_to_yaml_roundtrip(
    spacecraft_cfg: SpacecraftConfig,
    tmp_path: Path,
) -> None:
    """Serialized spacecraft YAML round-trips cleanly through load_spacecraft."""
    custom_components = dict(spacecraft_cfg.components)
    custom_components["aux_beacon"] = ComponentSpec(
        name="aux_beacon",
        modes={"off": 0.0, "on": 7.5},
        default_mode="off",
        eclipse_mode="on",
        notes="YAML 1.1 boolean-like mode names",
    )
    custom_activities = dict(spacecraft_cfg.activities)
    custom_activities["tilted_charge"] = ActivityTemplate(
        name="tilted_charge",
        pointing="off_sun",
        boresight="panel",
        off_sun_deg=15.0,
        component_modes={"aux_beacon": "on"},
        description="Off-sun thermal relief",
    )
    edited_sc = apply_bus_overrides(
        spacecraft_cfg,
        BusOverrides(
            max_solar_power_w=275.0,
            battery_capacity_wh=640.0,
            min_soc_pct=22.5,
            components_override=custom_components,
            activities_override=custom_activities,
        ),
    )

    yaml_text = spacecraft_to_yaml(edited_sc)
    out_file = tmp_path / "spacecraft.yaml"
    out_file.write_text(yaml_text, encoding="utf-8")

    reloaded = load_spacecraft(out_file)
    assert reloaded == edited_sc
