"""Unit tests for dashboard DataFrame transformations, bus overrides, and summary tables."""
# pylint: disable=too-many-lines

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")

# pylint: disable=wrong-import-position
from basanova.dashboard_helpers import (
    ACTIVITY_SUMMARY_COLUMNS,
    COMPONENT_TABLE_COLUMNS,
    EVENT_TABLE_COLUMNS,
    MAX_ORBIT_SELECTOR_ITEMS,
    BusOverrides,
    ComponentTableResolution,
    NewEventInput,
    NewModeInput,
    ScenarioUpdate,
    activities_to_summary_dataframe,
    append_event_to_dataframe,
    append_mode_to_component_dataframe,
    append_new_component_to_dataframe,
    apply_bus_overrides,
    build_updated_scenario,
    comparison_summary_df,
    components_to_dataframe,
    config_cache_key,
    dataframe_to_component_overrides,
    dataframe_to_events,
    default_new_component_modes_df,
    delete_activity_template,
    delete_component_from_dataframe,
    delete_events_from_dataframe,
    delete_mode_from_dataframe,
    events_to_dataframe,
    reconcile_activities_against_components,
    reconcile_scenario_component_refs,
    reconcile_schedule_df_for_activity_change,
    resolve_component_table_edits,
    spacecraft_to_yaml,
    upsert_activity_template,
)
from basanova.models import (
    MAX_EVENTS,
    MAX_ORBITS,
    ActivityTemplate,
    ComponentSpec,
    OrbitSpec,
    ScenarioConfig,
    ScheduledEvent,
    SpacecraftConfig,
    load_spacecraft,
)
from basanova.simulation import SimulationResult
from basanova.telemetry_utils import ACTIVITY_COLORS, AUTO_COLOR_LABEL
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


def test_lossless_event_roundtrip_preserves_optional_fields(
    spacecraft_cfg: SpacecraftConfig,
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
    assert rebuilt[0].target_lon_deg == 42.5
    assert rebuilt[0].target_lat_deg == 12.0
    assert rebuilt[0].component_modes == {"camera": "high", "radio": "idle"}

    # Confirm preserved optional fields survive schema validation
    scen = ScenarioConfig(
        name="Lossless Test",
        description="",
        orbit=OrbitSpec(),
        events=rebuilt,
    )
    scen.validate_against(spacecraft_cfg)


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
    assert list(empty_df.columns) == EVENT_TABLE_COLUMNS == [
        "orbit", "start_min", "duration_min", "activity", "color", "label", "_base_idx",
    ]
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


def test_dashboard_helpers_reject_non_finite_and_oversized_orbit_inputs() -> None:
    """Reject inf/nan numeric entries, oversized orbit lists, and out-of-bounds orbit indices."""
    inf_event_df = pd.DataFrame(
        [{"orbit": "all", "start_min": float("inf"), "duration_min": 5.0, "activity": "imaging"}]
    )
    with pytest.raises(ValueError, match="finite"):
        dataframe_to_events(inf_event_df)

    inf_comp_df = pd.DataFrame([{"component": "radio", "mode": "high", "watts": float("inf")}])
    with pytest.raises(ValueError, match="finite"):
        dataframe_to_component_overrides(inf_comp_df)

    oversized_orbits = ",".join("1" for _ in range(MAX_ORBIT_SELECTOR_ITEMS + 1))
    df_many = pd.DataFrame(
        [{"orbit": oversized_orbits, "start_min": 1.0, "duration_min": 2.0, "activity": "imaging"}]
    )
    with pytest.raises(ValueError, match="Invalid orbit selector"):
        dataframe_to_events(df_many)

    df_huge_orb = pd.DataFrame(
        [{"orbit": str(int(MAX_ORBITS) + 1), "start_min": 1.0, "duration_min": 2.0, "activity": "imaging"}]
    )
    with pytest.raises(ValueError, match="Invalid orbit selector"):
        dataframe_to_events(df_huge_orb)


def test_components_to_dataframe_schema_and_flags(spacecraft_cfg: SpacecraftConfig) -> None:
    """Verify components_to_dataframe returns full schema including eclipse and tracking columns."""
    df = components_to_dataframe(spacecraft_cfg)
    assert list(df.columns) == COMPONENT_TABLE_COLUMNS

    heaters_low = df[(df["component"] == "heaters") & (df["mode"] == "low")].iloc[0]
    heaters_off = df[(df["component"] == "heaters") & (df["mode"] == "off")].iloc[0]
    assert bool(heaters_low["is_eclipse"]) is True
    assert bool(heaters_low["is_default"]) is False
    assert bool(heaters_off["is_eclipse"]) is False
    assert bool(heaters_off["is_default"]) is True
    assert heaters_low["_orig_component"] == "heaters"
    assert heaters_low["_orig_mode"] == "low"

    # Empty components dict still returns the expected column schema
    empty_sc = SpacecraftConfig(
        name="Empty",
        mass_kg=10.0,
        solar_array=spacecraft_cfg.solar_array,
        geometry=spacecraft_cfg.geometry,
        battery=spacecraft_cfg.battery,
        components={},
        activities={},
    )
    empty_df = components_to_dataframe(empty_sc)
    assert empty_df.empty
    assert list(empty_df.columns) == COMPONENT_TABLE_COLUMNS


def test_resolve_component_table_add_and_gentle_defaults(spacecraft_cfg: SpacecraftConfig) -> None:
    """Adding components/modes applies gentle default_mode and normalizes component notes."""
    df = components_to_dataframe(spacecraft_cfg)
    # Add a brand-new component with no default checked, one eclipse mode, and notes on row 2 only
    extra_rows = pd.DataFrame(
        [
            {
                "component": "star_camera",
                "mode": "standby",
                "watts": 4.5,
                "is_default": False,
                "is_eclipse": False,
                "notes": "",
                "_orig_component": None,
                "_orig_mode": None,
            },
            {
                "component": "star_camera",
                "mode": "active",
                "watts": 18.0,
                "is_default": False,
                "is_eclipse": True,
                "notes": "  Auxiliary optical tracker  ",
                "_orig_component": np.nan,
                "_orig_mode": np.nan,
            },
            # Add a new mode to an existing component with blank notes
            {
                "component": "radio",
                "mode": "beacon",
                "watts": 5.0,
                "is_default": np.nan,
                "is_eclipse": np.nan,
                "notes": np.nan,
                "_orig_component": "",
                "_orig_mode": "",
            },
        ]
    )
    edited_df = pd.concat([df, extra_rows], ignore_index=True)

    res = resolve_component_table_edits(edited_df, spacecraft_cfg)
    assert isinstance(res, ComponentTableResolution)
    assert not res.warnings
    assert not res.mode_renames

    star_cam = res.components["star_camera"]
    assert star_cam.default_mode == "standby"
    assert star_cam.eclipse_mode == "active"
    assert star_cam.notes == "Auxiliary optical tracker"
    assert star_cam.modes == {"standby": 4.5, "active": 18.0}
    assert res.components["radio"].modes["beacon"] == 5.0

    # Normalized DataFrame must reflect auto-default, unified notes, and refreshed _orig columns
    norm = res.normalized_df
    assert list(norm.columns) == COMPONENT_TABLE_COLUMNS
    sc_rows = norm[norm["component"] == "star_camera"]
    assert list(sc_rows["is_default"]) == [True, False]
    assert list(sc_rows["is_eclipse"]) == [False, True]
    assert list(sc_rows["notes"]) == ["Auxiliary optical tracker", "Auxiliary optical tracker"]
    assert list(sc_rows["_orig_component"]) == ["star_camera", "star_camera"]
    assert list(sc_rows["_orig_mode"]) == ["standby", "active"]

    updated_sc = apply_bus_overrides(
        spacecraft_cfg,
        BusOverrides(
            components_override=res.components,
            activities_override=res.activities,
        ),
    )
    assert "star_camera" in updated_sc.components
    assert updated_sc.components["radio"].power_for_mode("beacon") == 5.0


def test_resolve_component_table_renames_and_deletes_reconcile_activities(
    spacecraft_cfg: SpacecraftConfig,
) -> None:
    """Renaming updates activity refs via mode_renames; deleting prunes refs with clear warnings."""
    df = components_to_dataframe(spacecraft_cfg)

    # Rename camera.high -> camera.burst and radio (all modes) -> xband_radio
    df.loc[(df["component"] == "camera") & (df["mode"] == "high"), "mode"] = "burst"
    df.loc[df["component"] == "radio", "component"] = "xband_radio"
    # Delete data_processor.high (referenced by 'processing' activity)
    df = df[~((df["component"] == "data_processor") & (df["mode"] == "high"))].reset_index(drop=True)

    res = resolve_component_table_edits(df, spacecraft_cfg)
    assert res.mode_renames[("camera", "high")] == ("camera", "burst")
    assert res.mode_renames[("radio", "high")] == ("xband_radio", "high")
    assert res.activities["imaging"].component_modes["camera"] == "burst"
    assert res.activities["downlinking"].component_modes["xband_radio"] == "high"
    assert "radio" not in res.activities["downlinking"].component_modes
    assert "data_processor" not in res.activities["processing"].component_modes

    assert len(res.warnings) == 1
    assert "processing" in res.warnings[0]
    assert "data_processor" in res.warnings[0]
    assert "high" in res.warnings[0]

    # Normalized df refreshes _orig_* to the new names
    burst_row = res.normalized_df[
        (res.normalized_df["component"] == "camera") & (res.normalized_df["mode"] == "burst")
    ].iloc[0]
    assert burst_row["_orig_component"] == "camera"
    assert burst_row["_orig_mode"] == "burst"

    # Resulting spacecraft passes full validation
    updated_sc = apply_bus_overrides(
        spacecraft_cfg,
        BusOverrides(
            components_override=res.components,
            activities_override=res.activities,
        ),
    )
    assert updated_sc.activities["imaging"].component_modes["camera"] == "burst"


def test_resolve_component_table_ignores_ambiguous_orig_claims(
    spacecraft_cfg: SpacecraftConfig,
) -> None:
    """When two rows claim the same (_orig_component, _orig_mode), no rename mapping is emitted."""
    df = components_to_dataframe(spacecraft_cfg)
    mask = (df["component"] == "camera") & (df["mode"] == "high")
    dup_row = df[mask].copy()
    df.loc[mask, "mode"] = "burst_a"
    dup_row["mode"] = "burst_b"
    edited = pd.concat([df, dup_row], ignore_index=True)

    res = resolve_component_table_edits(edited, spacecraft_cfg)
    assert ("camera", "high") not in res.mode_renames
    assert "camera" not in res.activities["imaging"].component_modes
    assert any("camera" in w and "high" in w and "imaging" in w for w in res.warnings)


def test_resolve_component_table_validation_errors(spacecraft_cfg: SpacecraftConfig) -> None:
    """Verify invalid edits raise ValueError with clear messages."""
    base_df = components_to_dataframe(spacecraft_cfg)

    with pytest.raises(ValueError, match="empty"):
        resolve_component_table_edits(pd.DataFrame(columns=COMPONENT_TABLE_COLUMNS), spacecraft_cfg)
    with pytest.raises(ValueError, match="empty"):
        resolve_component_table_edits(None, spacecraft_cfg)

    # Blank component name
    df_blank_comp = base_df.copy()
    df_blank_comp.loc[0, "component"] = "   "
    with pytest.raises(ValueError, match="component name cannot be blank"):
        resolve_component_table_edits(df_blank_comp, spacecraft_cfg)

    # NaN mode name
    df_nan_mode = base_df.copy()
    df_nan_mode.loc[0, "mode"] = np.nan
    with pytest.raises(ValueError, match="mode name cannot be blank"):
        resolve_component_table_edits(df_nan_mode, spacecraft_cfg)

    # Negative, NaN, and infinite wattage
    for bad_watts in (-1.0, float("nan"), float("inf"), True):
        df_bad_w = base_df.copy()
        df_bad_w["watts"] = df_bad_w["watts"].astype(object)
        df_bad_w.loc[0, "watts"] = bad_watts
        with pytest.raises(ValueError, match="wattage"):
            resolve_component_table_edits(df_bad_w, spacecraft_cfg)

    # Duplicate (component, mode)
    df_dup = pd.concat([base_df, base_df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate"):
        resolve_component_table_edits(df_dup, spacecraft_cfg)

    # Multiple default modes for one component
    df_multi_def = base_df.copy()
    df_multi_def.loc[df_multi_def["component"] == "camera", "is_default"] = True
    with pytest.raises(ValueError, match="multiple default modes"):
        resolve_component_table_edits(df_multi_def, spacecraft_cfg)

    # Multiple eclipse modes for one component
    df_multi_ecl = base_df.copy()
    df_multi_ecl.loc[df_multi_ecl["component"] == "heaters", "is_eclipse"] = True
    with pytest.raises(ValueError, match="multiple eclipse modes"):
        resolve_component_table_edits(df_multi_ecl, spacecraft_cfg)


def test_reconcile_scenario_component_refs(spacecraft_cfg: SpacecraftConfig) -> None:
    """Reconcile renames and deletions across scenario default_component_modes, activities, and events."""
    df = components_to_dataframe(spacecraft_cfg)
    df.loc[(df["component"] == "camera") & (df["mode"] == "high"), "mode"] = "burst"
    df = df[df["component"] != "gps_receiver"].reset_index(drop=True)

    res = resolve_component_table_edits(df, spacecraft_cfg)
    updated_sc = apply_bus_overrides(
        spacecraft_cfg,
        BusOverrides(
            components_override=res.components,
            activities_override=res.activities,
        ),
    )

    scenario = ScenarioConfig(
        name="Reconcile Scenario",
        description="",
        orbit=OrbitSpec(),
        default_component_modes={"gps_receiver": "low", "radio": "idle"},
        activities={
            "custom_img": ActivityTemplate(
                name="custom_img",
                pointing="nadir",
                boresight="camera",
                component_modes={"camera": "high", "gps_receiver": "low"},
            )
        },
        events=[
            ScheduledEvent(
                activity="custom_img",
                start_sec=60.0,
                duration_sec=120.0,
                component_modes={"camera": "high", "gps_receiver": "low"},
                label="Pass 1",
            )
        ],
    )

    reconciled, extra_warnings = reconcile_scenario_component_refs(scenario, res)
    assert reconciled.default_component_modes == {"radio": "idle"}
    assert reconciled.activities["custom_img"].component_modes == {"camera": "burst"}
    assert reconciled.events[0].component_modes == {"camera": "burst"}
    assert len(extra_warnings) == 3
    assert all("gps_receiver" in w for w in extra_warnings)

    # Reconciled scenario must validate cleanly against updated spacecraft
    reconciled.validate_against(updated_sc)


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


def test_activities_to_summary_dataframe_loads_and_formatting() -> None:
    """Verify summary DataFrame columns, override formatting, and sunlit/eclipse wattage totals."""
    components = {
        "bus": ComponentSpec(
            name="bus",
            modes={"nominal": 12.34, "safe": 5.0},
            default_mode="nominal",
        ),
        "heaters": ComponentSpec(
            name="heaters",
            modes={"off": 0.0, "low": 8.22, "high": 20.0},
            default_mode="off",
            eclipse_mode="low",
        ),
        "camera": ComponentSpec(
            name="camera",
            modes={"off": 0.0, "high": 35.11},
            default_mode="off",
        ),
    }
    activities = {
        "charging": ActivityTemplate(
            name="charging",
            pointing="sun",
            boresight="panel",
            off_sun_deg=0.0,
            component_modes={},
            description="Nominal sun-pointing charge",
        ),
        "imaging": ActivityTemplate(
            name="imaging",
            pointing="nadir",
            boresight="camera",
            off_sun_deg=12.5,
            component_modes={"camera": "high", "heaters": "high"},
            description="High-power imaging with active thermal",
        ),
    }

    summary_df = activities_to_summary_dataframe(activities, components)
    expected_cols = [
        "Activity", "Pointing", "Boresight", "Off-sun (°)",
        "Component overrides", "Sunlit load (W)", "Eclipse load (W)", "Description",
    ]
    assert list(summary_df.columns) == ACTIVITY_SUMMARY_COLUMNS == expected_cols
    assert len(summary_df) == 2

    charge_row = summary_df.iloc[0]
    assert charge_row["Activity"] == "charging"
    assert charge_row["Pointing"] == "sun"
    assert charge_row["Boresight"] == "panel"
    assert charge_row["Off-sun (°)"] == pytest.approx(0.0)
    assert charge_row["Component overrides"] == "—"
    assert charge_row["Sunlit load (W)"] == pytest.approx(12.3)
    assert charge_row["Eclipse load (W)"] == pytest.approx(20.6)
    assert charge_row["Description"] == "Nominal sun-pointing charge"

    img_row = summary_df.iloc[1]
    assert img_row["Activity"] == "imaging"
    assert img_row["Off-sun (°)"] == pytest.approx(12.5)
    assert img_row["Component overrides"] == "camera: high, heaters: high"
    # Overriding heaters to high applies in both sunlit and eclipse
    assert img_row["Sunlit load (W)"] == pytest.approx(67.5)
    assert img_row["Eclipse load (W)"] == pytest.approx(67.5)

    empty_df = activities_to_summary_dataframe({}, components)
    assert empty_df.empty
    assert list(empty_df.columns) == ACTIVITY_SUMMARY_COLUMNS


def test_reconcile_activities_against_components_and_active_activities(
    spacecraft_cfg: SpacecraftConfig,
) -> None:
    """Reconcile custom activities on component renames/deletes and via resolve_component_table_edits."""
    custom_activities = dict(spacecraft_cfg.activities)
    custom_activities["beacon_pass"] = ActivityTemplate(
        name="beacon_pass",
        pointing="nadir",
        boresight="antenna",
        component_modes={"radio": "high", "aux_sensor": "on"},
        description="Custom activity referencing custom hardware",
    )

    # Reconciling against reset/base spacecraft components prunes missing aux_sensor.on
    reconciled, warnings = reconcile_activities_against_components(
        custom_activities,
        spacecraft_cfg.components,
    )
    assert reconciled["beacon_pass"].component_modes == {"radio": "high"}
    assert len(warnings) == 1
    assert "beacon_pass" in warnings[0]
    assert "aux_sensor.on" in warnings[0]

    # Reconciling with mode_renames remaps valid pairs and prunes missing ones
    df = components_to_dataframe(spacecraft_cfg)
    df.loc[(df["component"] == "radio") & (df["mode"] == "high"), "mode"] = "tx_high"

    res = resolve_component_table_edits(
        df,
        spacecraft_cfg,
        active_activities=custom_activities,
    )
    assert "beacon_pass" in res.activities
    assert res.activities["beacon_pass"].component_modes == {"radio": "tx_high"}
    assert res.activities["downlinking"].component_modes["radio"] == "tx_high"
    assert len(res.warnings) == 1
    assert "aux_sensor.on" in res.warnings[0]

    # Resulting spacecraft passes full validation
    updated_sc = apply_bus_overrides(
        spacecraft_cfg,
        BusOverrides(
            components_override=res.components,
            activities_override=res.activities,
        ),
    )
    assert updated_sc.activities["beacon_pass"].component_modes == {"radio": "tx_high"}


def test_upsert_activity_template_create_edit_rename_and_errors(
    spacecraft_cfg: SpacecraftConfig,
) -> None:
    """Verify activity upsert handles create, in-place edit/rename, order preservation, and validation."""
    base_acts = dict(spacecraft_cfg.activities)
    orig_order = list(base_acts.keys())

    # Create appends at the end and strips name/description whitespace
    created = upsert_activity_template(
        base_acts,
        spacecraft_cfg.components,
        original_name=None,
        template=ActivityTemplate(
            name="  thermal_safe  ",
            pointing="off_sun",
            boresight="panel",
            off_sun_deg=20.0,
            component_modes={"heaters": "low"},
            description="  Thermal relief  ",
        ),
    )
    assert list(created.keys()) == orig_order + ["thermal_safe"]
    assert created["thermal_safe"].name == "thermal_safe"
    assert created["thermal_safe"].description == "Thermal relief"
    assert "thermal_safe" not in base_acts  # input dict not mutated

    # Edit in place preserves exact dict insertion order
    edited = upsert_activity_template(
        created,
        spacecraft_cfg.components,
        original_name="imaging",
        template=ActivityTemplate(
            name="imaging",
            pointing="ground_target",
            boresight="camera",
            off_sun_deg=5.0,
            component_modes={"camera": "high"},
            description="Updated imaging",
        ),
    )
    assert list(edited.keys()) == list(created.keys())
    assert edited["imaging"].pointing == "ground_target"
    assert edited["imaging"].off_sun_deg == pytest.approx(5.0)

    # Rename in place preserves slot position
    img_idx = list(edited.keys()).index("imaging")
    renamed = upsert_activity_template(
        edited,
        spacecraft_cfg.components,
        original_name="imaging",
        template=ActivityTemplate(
            name="hi_res_imaging",
            pointing="nadir",
            boresight="camera",
            off_sun_deg=0.0,
            component_modes={"camera": "high"},
            description="Renamed imaging",
        ),
    )
    expected_keys = list(edited.keys())
    expected_keys[img_idx] = "hi_res_imaging"
    assert list(renamed.keys()) == expected_keys
    assert "imaging" not in renamed
    assert renamed["hi_res_imaging"].name == "hi_res_imaging"

    # Validation errors
    with pytest.raises(ValueError, match="blank"):
        upsert_activity_template(
            base_acts,
            spacecraft_cfg.components,
            original_name=None,
            template=ActivityTemplate(name="   "),
        )
    with pytest.raises(ValueError, match="invalid pointing"):
        upsert_activity_template(
            base_acts,
            spacecraft_cfg.components,
            original_name=None,
            template=ActivityTemplate(name="bad_pt", pointing="zenith"),
        )
    with pytest.raises(ValueError, match="invalid boresight"):
        upsert_activity_template(
            base_acts,
            spacecraft_cfg.components,
            original_name=None,
            template=ActivityTemplate(name="bad_bs", boresight="thruster"),
        )
    for bad_off_sun in (float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="off_sun_deg"):
            upsert_activity_template(
                base_acts,
                spacecraft_cfg.components,
                original_name=None,
                template=ActivityTemplate(name="bad_ang", off_sun_deg=bad_off_sun),
            )
    with pytest.raises(ValueError, match="unknown component"):
        upsert_activity_template(
            base_acts,
            spacecraft_cfg.components,
            original_name=None,
            template=ActivityTemplate(name="bad_comp", component_modes={"lidar": "on"}),
        )
    with pytest.raises(ValueError, match="unknown mode"):
        upsert_activity_template(
            base_acts,
            spacecraft_cfg.components,
            original_name=None,
            template=ActivityTemplate(name="bad_mode", component_modes={"camera": "turbo"}),
        )
    with pytest.raises(ValueError, match="already exists"):
        upsert_activity_template(
            base_acts,
            spacecraft_cfg.components,
            original_name=None,
            template=ActivityTemplate(name="imaging"),
        )
    with pytest.raises(ValueError, match="already exists"):
        upsert_activity_template(
            base_acts,
            spacecraft_cfg.components,
            original_name="imaging",
            template=ActivityTemplate(name="downlinking"),
        )
    with pytest.raises(ValueError, match="does not exist"):
        upsert_activity_template(
            base_acts,
            spacecraft_cfg.components,
            original_name="nonexistent",
            template=ActivityTemplate(name="new_name"),
        )


def test_delete_activity_template_normal_and_protected(spacecraft_cfg: SpacecraftConfig) -> None:
    """Delete removes unprotected activities and rejects protected or missing names."""
    base_acts = dict(spacecraft_cfg.activities)

    after_delete = delete_activity_template(
        base_acts,
        "processing",
        protected_names={"charging"},
    )
    assert "processing" not in after_delete
    assert "processing" in base_acts  # input dict not mutated
    assert list(after_delete.keys()) == [k for k in base_acts if k != "processing"]

    with pytest.raises(ValueError, match="protected"):
        delete_activity_template(
            base_acts,
            "charging",
            protected_names={"charging"},
        )

    with pytest.raises(ValueError, match="does not exist"):
        delete_activity_template(base_acts, "missing_activity")


def test_reconcile_schedule_df_for_activity_change() -> None:
    """Verify schedule DataFrame updates activity names on rename and drops rows on delete."""
    events_df = events_to_dataframe(
        [
            ScheduledEvent(activity="imaging", start_sec=60.0, duration_sec=120.0, label="Img 1"),
            ScheduledEvent(activity="downlinking", start_sec=300.0, duration_sec=180.0, label="DL 1"),
            ScheduledEvent(activity="imaging", start_sec=600.0, duration_sec=120.0, label="Img 2"),
        ]
    )

    # Rename updates matching rows without mutating original DataFrame
    renamed_df, renamed_count = reconcile_schedule_df_for_activity_change(
        events_df,
        old_name="imaging",
        new_name="hi_res_imaging",
    )
    assert renamed_count == 2
    assert list(renamed_df["activity"]) == ["hi_res_imaging", "downlinking", "hi_res_imaging"]
    assert list(events_df["activity"]) == ["imaging", "downlinking", "imaging"]

    # No-op rename returns count 0
    noop_df, noop_count = reconcile_schedule_df_for_activity_change(
        events_df,
        old_name="imaging",
        new_name="imaging",
    )
    assert noop_count == 0
    assert list(noop_df["activity"]) == ["imaging", "downlinking", "imaging"]

    # Delete drops matching rows and resets index
    deleted_df, removed_count = reconcile_schedule_df_for_activity_change(
        events_df,
        old_name="imaging",
        new_name=None,
    )
    assert removed_count == 2
    assert list(deleted_df["activity"]) == ["downlinking"]
    assert list(deleted_df.index) == [0]
    assert len(events_df) == 3

    # Empty DataFrame is handled safely
    empty_df = events_to_dataframe([])
    res_empty, cnt_empty = reconcile_schedule_df_for_activity_change(
        empty_df,
        old_name="imaging",
        new_name=None,
    )
    assert cnt_empty == 0
    assert res_empty.empty


def test_default_new_component_modes_df() -> None:
    """Verify starter operating-modes DataFrame schema and default row values."""
    df = default_new_component_modes_df()
    assert list(df.columns) == ["mode", "watts", "is_default", "is_eclipse"]
    assert len(df) == 2

    row0 = df.iloc[0]
    assert row0["mode"] == "off"
    assert row0["watts"] == pytest.approx(0.0)
    assert bool(row0["is_default"]) is True
    assert bool(row0["is_eclipse"]) is False

    row1 = df.iloc[1]
    assert row1["mode"] == "active"
    assert row1["watts"] == pytest.approx(25.0)
    assert bool(row1["is_default"]) is False
    assert bool(row1["is_eclipse"]) is False


def test_append_new_component_to_dataframe_roundtrip_and_immutability(
    spacecraft_cfg: SpacecraftConfig,
) -> None:
    """Adding a new component appends rows matching COMPONENT_TABLE_COLUMNS and resolves cleanly."""
    base_df = components_to_dataframe(spacecraft_cfg)
    orig_len = len(base_df)

    modes_df = pd.DataFrame(
        [
            {"mode": "off", "watts": 0.0, "is_default": True, "is_eclipse": False},
            {"mode": "scan", "watts": 42.5, "is_default": False, "is_eclipse": False},
            {"mode": "heater_keepalive", "watts": 5.0, "is_default": False, "is_eclipse": True},
        ]
    )
    updated_df = append_new_component_to_dataframe(
        base_df,
        component_name="  lidar  ",
        notes="  3D altimeter payload  ",
        modes_df=modes_df,
    )

    assert len(base_df) == orig_len  # original DataFrame is not mutated
    assert list(updated_df.columns) == COMPONENT_TABLE_COLUMNS
    assert len(updated_df) == orig_len + 3

    lidar_rows = updated_df[updated_df["component"] == "lidar"]
    assert list(lidar_rows["mode"]) == ["off", "scan", "heater_keepalive"]
    assert list(lidar_rows["watts"]) == [0.0, 42.5, 5.0]
    assert list(lidar_rows["is_default"]) == [True, False, False]
    assert list(lidar_rows["is_eclipse"]) == [False, False, True]
    assert list(lidar_rows["notes"]) == ["3D altimeter payload"] * 3
    assert list(lidar_rows["_orig_component"]) == ["", "", ""]
    assert list(lidar_rows["_orig_mode"]) == ["", "", ""]

    # Round-trip through resolve_component_table_edits and apply_bus_overrides
    res = resolve_component_table_edits(updated_df, spacecraft_cfg)
    assert not res.warnings
    assert "lidar" in res.components
    lidar_spec = res.components["lidar"]
    assert lidar_spec.modes == {"off": 0.0, "scan": 42.5, "heater_keepalive": 5.0}
    assert lidar_spec.default_mode == "off"
    assert lidar_spec.eclipse_mode == "heater_keepalive"
    assert lidar_spec.notes == "3D altimeter payload"

    updated_sc = apply_bus_overrides(
        spacecraft_cfg,
        BusOverrides(
            components_override=res.components,
            activities_override=res.activities,
        ),
    )
    assert updated_sc.components["lidar"].power_for_mode("scan") == pytest.approx(42.5)

    # Works cleanly when starting from an empty component DataFrame
    from_empty = append_new_component_to_dataframe(
        pd.DataFrame(columns=COMPONENT_TABLE_COLUMNS),
        component_name="beacon",
        notes="",
        modes_df=default_new_component_modes_df(),
    )
    assert list(from_empty.columns) == COMPONENT_TABLE_COLUMNS
    assert len(from_empty) == 2
    assert list(from_empty["component"]) == ["beacon", "beacon"]


def test_append_new_component_to_dataframe_validation_errors(
    spacecraft_cfg: SpacecraftConfig,
) -> None:
    """Reject blank component names, duplicate component names, and empty modes_df."""
    base_df = components_to_dataframe(spacecraft_cfg)
    starter_modes = default_new_component_modes_df()

    for blank_name in ("", "   "):
        with pytest.raises(ValueError, match="blank"):
            append_new_component_to_dataframe(
                base_df,
                component_name=blank_name,
                notes="",
                modes_df=starter_modes,
            )

    with pytest.raises(ValueError, match="Component 'radio' already exists."):
        append_new_component_to_dataframe(
            base_df,
            component_name="  radio  ",
            notes="",
            modes_df=starter_modes,
        )

    # Case-sensitive: 'Radio' is distinct from 'radio'
    distinct_case = append_new_component_to_dataframe(
        base_df,
        component_name="Radio",
        notes="",
        modes_df=starter_modes,
    )
    assert "Radio" in set(distinct_case["component"])

    with pytest.raises(ValueError, match="at least one operating mode"):
        append_new_component_to_dataframe(
            base_df,
            component_name="lidar",
            notes="",
            modes_df=pd.DataFrame(columns=["mode", "watts", "is_default", "is_eclipse"]),
        )


def test_append_mode_to_component_dataframe_flags_notes_and_roundtrip(
    spacecraft_cfg: SpacecraftConfig,
) -> None:
    """Adding a mode toggles default/eclipse flags cleanly, preserves notes, and resolves."""
    base_df = components_to_dataframe(spacecraft_cfg)
    # Give 'heaters' an explicit note on its second row only to verify first non-empty lookup
    base_df.loc[base_df["component"] == "heaters", "notes"] = ""
    heaters_idx = base_df.index[base_df["component"] == "heaters"].tolist()
    base_df.loc[heaters_idx[-1], "notes"] = "  Thermal survival heaters  "
    orig_len = len(base_df)

    # Add a mode that becomes both the new default and new eclipse mode
    updated_df = append_mode_to_component_dataframe(
        base_df,
        NewModeInput(
            component_name="  heaters ",
            mode_name="  boost ",
            watts=35.0,
            is_default=True,
            is_eclipse=True,
        ),
    )

    assert len(base_df) == orig_len  # input DataFrame not mutated
    assert list(updated_df.columns) == COMPONENT_TABLE_COLUMNS
    assert len(updated_df) == orig_len + 1

    heaters_rows = updated_df[updated_df["component"] == "heaters"]
    boost_row = heaters_rows[heaters_rows["mode"] == "boost"].iloc[0]
    other_rows = heaters_rows[heaters_rows["mode"] != "boost"]

    assert boost_row["watts"] == pytest.approx(35.0)
    assert bool(boost_row["is_default"]) is True
    assert bool(boost_row["is_eclipse"]) is True
    assert boost_row["notes"] == "Thermal survival heaters"
    assert boost_row["_orig_component"] == ""
    assert boost_row["_orig_mode"] == ""
    assert not other_rows["is_default"].any()
    assert not other_rows["is_eclipse"].any()

    # Adding a non-default, non-eclipse mode leaves existing flags untouched
    second_df = append_mode_to_component_dataframe(
        updated_df,
        NewModeInput(
            component_name="heaters",
            mode_name="standby",
            watts=2.5,
            is_default=False,
            is_eclipse=False,
        ),
    )
    second_heaters = second_df[second_df["component"] == "heaters"]
    assert list(second_heaters.loc[second_heaters["is_default"], "mode"]) == ["boost"]
    assert list(second_heaters.loc[second_heaters["is_eclipse"], "mode"]) == ["boost"]

    # Round-trip through resolve_component_table_edits
    res = resolve_component_table_edits(second_df, spacecraft_cfg)
    assert not res.warnings
    assert res.components["heaters"].default_mode == "boost"
    assert res.components["heaters"].eclipse_mode == "boost"
    assert res.components["heaters"].modes["standby"] == pytest.approx(2.5)
    assert res.components["heaters"].notes == "Thermal survival heaters"


def test_append_mode_to_component_dataframe_validation_errors(
    spacecraft_cfg: SpacecraftConfig,
) -> None:
    """Reject unknown/blank components, blank/duplicate modes, and invalid wattages."""
    base_df = components_to_dataframe(spacecraft_cfg)

    with pytest.raises(ValueError, match="blank"):
        append_mode_to_component_dataframe(
            base_df,
            NewModeInput(component_name="   ", mode_name="beacon", watts=5.0),
        )

    with pytest.raises(ValueError, match="does not exist"):
        append_mode_to_component_dataframe(
            base_df,
            NewModeInput(component_name="nonexistent_comp", mode_name="beacon", watts=5.0),
        )

    with pytest.raises(ValueError, match="does not exist"):
        append_mode_to_component_dataframe(
            pd.DataFrame(columns=COMPONENT_TABLE_COLUMNS),
            NewModeInput(component_name="radio", mode_name="beacon", watts=5.0),
        )

    with pytest.raises(ValueError, match="blank"):
        append_mode_to_component_dataframe(
            base_df,
            NewModeInput(component_name="radio", mode_name="   ", watts=5.0),
        )

    with pytest.raises(ValueError, match="already exists"):
        append_mode_to_component_dataframe(
            base_df,
            NewModeInput(component_name="radio", mode_name="  high  ", watts=50.0),
        )

    for bad_watts in (-0.1, float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError, match="[Ww]attage"):
            append_mode_to_component_dataframe(
                base_df,
                NewModeInput(component_name="radio", mode_name="beacon", watts=bad_watts),
            )


def test_schedule_dataframe_color_roundtrip() -> None:
    """Verify schedule DataFrame color column round-trips Auto/named colors and preserves missing column."""
    base_events = [
        ScheduledEvent(activity="imaging", start_sec=60.0, duration_sec=120.0, label="Default Pass"),
        ScheduledEvent(
            activity="imaging",
            start_sec=300.0,
            duration_sec=120.0,
            label="Cyan Pass",
            color="#06b6d4",
        ),
    ]
    df = events_to_dataframe(base_events)
    assert list(df["color"]) == [AUTO_COLOR_LABEL, "Cyan"]

    rebuilt = dataframe_to_events(df, base_events=base_events)
    assert [ev.color for ev in rebuilt] == [None, "#06b6d4"]

    df.loc[0, "color"] = "Cyan"
    df.loc[1, "color"] = AUTO_COLOR_LABEL
    swapped = dataframe_to_events(df, base_events=base_events)
    assert [ev.color for ev in swapped] == ["#06b6d4", None]

    df_no_color = df.drop(columns=["color"])
    preserved = dataframe_to_events(df_no_color, base_events=base_events)
    assert [ev.color for ev in preserved] == [None, "#06b6d4"]


def test_upsert_activity_auto_color_preservation_and_yaml_roundtrip(
    spacecraft_cfg: SpacecraftConfig,
    tmp_path: Path,
) -> None:
    """New activities auto-assign high-contrast colors, edits preserve them, and YAML round-trips."""
    created = upsert_activity_template(
        dict(spacecraft_cfg.activities),
        spacecraft_cfg.components,
        original_name=None,
        template=ActivityTemplate(name="custom_scan", pointing="nadir", boresight="camera"),
    )
    color1 = created["custom_scan"].color
    assert isinstance(color1, str) and color1.startswith("#") and len(color1) == 7
    forbidden = {c.lower() for c in ACTIVITY_COLORS.values()} | {"#eab308", "#facc15", "#94a3b8", "#64748b"}
    assert color1.lower() not in forbidden

    created2 = upsert_activity_template(
        created,
        spacecraft_cfg.components,
        original_name=None,
        template=ActivityTemplate(name="custom_relay", pointing="nadir", boresight="antenna"),
    )
    assert created2["custom_relay"].color != color1

    renamed = upsert_activity_template(
        created2,
        spacecraft_cfg.components,
        original_name="custom_scan",
        template=ActivityTemplate(name="custom_scan_v2", pointing="sun", boresight="panel"),
    )
    assert renamed["custom_scan_v2"].color == color1

    updated_sc = apply_bus_overrides(spacecraft_cfg, BusOverrides(activities_override=renamed))
    out_file = tmp_path / "spacecraft_color.yaml"
    out_file.write_text(spacecraft_to_yaml(updated_sc), encoding="utf-8")
    reloaded = load_spacecraft(out_file)
    assert reloaded.activities["custom_scan_v2"].color == color1


def test_append_event_to_dataframe_valid_and_roundtrip() -> None:
    """Appending events normalizes fields, handles empty schedules, and round-trips cleanly."""
    # Starting from an empty schedule with default color and blank label
    empty_df = events_to_dataframe([])
    df1 = append_event_to_dataframe(
        empty_df,
        NewEventInput(
            orbit="  1, 3 ",
            start_min=0.0,
            duration_min=5.5,
            activity="  imaging  ",
        ),
    )
    assert empty_df.empty  # input DataFrame not mutated
    assert list(df1.columns) == EVENT_TABLE_COLUMNS
    assert len(df1) == 1
    row0 = df1.iloc[0]
    assert row0["orbit"] == "1,3"
    assert row0["start_min"] == pytest.approx(0.0)
    assert row0["duration_min"] == pytest.approx(5.5)
    assert row0["activity"] == "imaging"
    assert row0["color"] == AUTO_COLOR_LABEL
    assert row0["label"] == "imaging"
    assert pd.isna(row0["_base_idx"])

    # Append a second event with named color, custom label, and absolute orbit
    df2 = append_event_to_dataframe(
        df1,
        NewEventInput(
            orbit=" ABSOLUTE ",
            start_min=15.0,
            duration_min=10.0,
            activity="downlinking",
            color="cyan",
            label="  X-Band Pass  ",
        ),
    )
    assert len(df1) == 1
    assert len(df2) == 2
    row1 = df2.iloc[1]
    assert row1["orbit"] == "absolute"
    assert row1["color"] == "Cyan"
    assert row1["label"] == "X-Band Pass"
    assert pd.isna(row1["_base_idx"])

    # Round-trip through dataframe_to_events
    rebuilt = dataframe_to_events(df2)
    assert len(rebuilt) == 2
    assert rebuilt[0].orbit == [1, 3]
    assert rebuilt[0].start_sec == pytest.approx(0.0)
    assert rebuilt[0].duration_sec == pytest.approx(330.0)
    assert rebuilt[0].color is None
    assert rebuilt[1].orbit == "absolute"
    assert rebuilt[1].start_sec == pytest.approx(900.0)
    assert rebuilt[1].duration_sec == pytest.approx(600.0)
    assert rebuilt[1].color == "#06b6d4"
    assert rebuilt[1].label == "X-Band Pass"


def test_append_event_to_dataframe_preserves_existing_base_metadata() -> None:
    """Appending to a populated schedule keeps existing _base_idx metadata intact."""
    base_events = [
        ScheduledEvent(
            activity="imaging",
            start_sec=120.0,
            duration_sec=180.0,
            orbit=2,
            pointing="ground_target",
            target_lon_deg=45.0,
            label="Base Target",
        )
    ]
    base_df = events_to_dataframe(base_events)
    updated_df = append_event_to_dataframe(
        base_df,
        NewEventInput(
            orbit="2",
            start_min=10.0,
            duration_min=4.0,
            activity="downlinking",
            color="#ec4899",
            label="New DL",
        ),
    )
    assert len(updated_df) == 2
    assert updated_df.loc[1, "orbit"] == "2"
    assert updated_df.loc[1, "color"] == "Magenta"

    rebuilt = dataframe_to_events(updated_df, base_events=base_events)
    assert len(rebuilt) == 2
    assert rebuilt[0].pointing == "ground_target"
    assert rebuilt[0].target_lon_deg == pytest.approx(45.0)
    assert rebuilt[1].pointing is None
    assert rebuilt[1].orbit == 2
    assert rebuilt[1].color == "#ec4899"


@pytest.mark.parametrize("bad_orbit", ["abc", "0", "-1", "1.5", "1, bad", ","])
def test_append_event_to_dataframe_invalid_orbit(bad_orbit: str) -> None:
    """Reject malformed orbit selectors with ValueError."""
    with pytest.raises(ValueError, match="Invalid orbit selector"):
        append_event_to_dataframe(
            events_to_dataframe([]),
            NewEventInput(
                orbit=bad_orbit,
                start_min=1.0,
                duration_min=2.0,
                activity="imaging",
            ),
        )


def test_append_event_to_dataframe_validation_errors() -> None:
    """Reject invalid start_min, duration_min, activity, color, and MAX_EVENTS overflow."""
    empty_df = events_to_dataframe([])

    for bad_start in (-0.1, float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError, match="start_min"):
            append_event_to_dataframe(
                empty_df,
                NewEventInput(orbit="all", start_min=bad_start, duration_min=5.0, activity="imaging"),
            )

    for bad_dur in (0.0, -2.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="duration_min"):
            append_event_to_dataframe(
                empty_df,
                NewEventInput(orbit="all", start_min=1.0, duration_min=bad_dur, activity="imaging"),
            )

    with pytest.raises(ValueError, match="activity"):
        append_event_to_dataframe(
            empty_df,
            NewEventInput(orbit="all", start_min=1.0, duration_min=5.0, activity="   "),
        )

    with pytest.raises(ValueError, match="Invalid color"):
        append_event_to_dataframe(
            empty_df,
            NewEventInput(
                orbit="all",
                start_min=1.0,
                duration_min=5.0,
                activity="imaging",
                color="chartreuse",
            ),
        )

    full_df = pd.DataFrame(
        [{"orbit": "all", "start_min": 0.0, "duration_min": 1.0, "activity": "imaging"}] * MAX_EVENTS
    )
    with pytest.raises(ValueError, match="safety limit"):
        append_event_to_dataframe(
            full_df,
            NewEventInput(orbit="all", start_min=1.0, duration_min=5.0, activity="imaging"),
        )


def test_delete_component_and_mode_from_dataframe(spacecraft_cfg: SpacecraftConfig) -> None:
    """Verify deleting a component or mode updates the table and guards against last-remaining deletes."""
    base_df = components_to_dataframe(spacecraft_cfg)

    without_gps = delete_component_from_dataframe(base_df, component_name="gps_receiver")
    assert "gps_receiver" not in set(without_gps["component"])
    assert "radio" in set(without_gps["component"])

    single_comp_df = base_df[base_df["component"] == "heaters"].reset_index(drop=True)
    with pytest.raises(ValueError, match="last remaining"):
        delete_component_from_dataframe(single_comp_df, component_name="heaters")

    without_radio_high = delete_mode_from_dataframe(base_df, component_name="radio", mode_name="high")
    radio_modes = set(without_radio_high.loc[without_radio_high["component"] == "radio", "mode"])
    assert "high" not in radio_modes and "low" in radio_modes

    single_mode_df = single_comp_df.iloc[[0]].copy()
    with pytest.raises(ValueError, match="only has one mode"):
        delete_mode_from_dataframe(single_mode_df, component_name="heaters", mode_name="off")


def test_delete_events_from_dataframe(load_preset: Callable[[str], ScenarioConfig]) -> None:
    """Verify deleting single, multiple, or all events preserves columns and rejects bad indices."""
    df = events_to_dataframe(load_preset("easy").events)
    assert len(df) >= 2

    dropped_one = delete_events_from_dataframe(df, [0])
    assert len(dropped_one) == len(df) - 1

    dropped_all = delete_events_from_dataframe(df, list(range(len(df))))
    assert dropped_all.empty
    assert list(dropped_all.columns) == list(df.columns)

    with pytest.raises(ValueError, match="at least one"):
        delete_events_from_dataframe(df, [])
    with pytest.raises(ValueError, match="out of range"):
        delete_events_from_dataframe(df, [len(df) + 5])
