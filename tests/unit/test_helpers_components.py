"""Unit tests for spacecraft component table helpers, CRUD, and reference reconciliation."""

from __future__ import annotations

import numpy as np
import pytest

pd = pytest.importorskip("pandas")

# pylint: disable=wrong-import-position
from basanova.helpers.components import (
    COMPONENT_TABLE_COLUMNS,
    ComponentTableResolution,
    NewModeInput,
    append_mode_to_component_dataframe,
    append_new_component_to_dataframe,
    components_to_dataframe,
    default_new_component_modes_df,
    delete_component_from_dataframe,
    delete_mode_from_dataframe,
    reconcile_scenario_component_refs,
    resolve_component_table_edits,
)
from basanova.helpers.configs import BusOverrides, apply_bus_overrides
from basanova.models import (
    ActivityTemplate,
    OrbitSpec,
    ScenarioConfig,
    ScheduledEvent,
    SpacecraftConfig,
)
# pylint: enable=wrong-import-position


def _apply_resolution(
    spacecraft_cfg: SpacecraftConfig,
    res: ComponentTableResolution,
) -> SpacecraftConfig:
    return apply_bus_overrides(
        spacecraft_cfg,
        BusOverrides(components_override=res.components, activities_override=res.activities),
    )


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

    updated_sc = _apply_resolution(spacecraft_cfg, res)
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
    updated_sc = _apply_resolution(spacecraft_cfg, res)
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
    updated_sc = _apply_resolution(spacecraft_cfg, res)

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

    updated_sc = _apply_resolution(spacecraft_cfg, res)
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
