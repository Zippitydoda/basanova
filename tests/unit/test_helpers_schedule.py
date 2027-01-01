"""Unit tests for mission schedule DataFrame helpers, orbit parsing, and event CRUD."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

pd = pytest.importorskip("pandas")

# pylint: disable=wrong-import-position
from basanova.helpers.components import dataframe_to_component_overrides
from basanova.helpers.schedule import (
    EVENT_TABLE_COLUMNS,
    MAX_ORBIT_SELECTOR_ITEMS,
    NewEventInput,
    append_event_to_dataframe,
    dataframe_to_events,
    delete_events_from_dataframe,
    events_to_dataframe,
    reconcile_schedule_df_for_activity_change,
)
from basanova.models import (
    MAX_EVENTS,
    MAX_ORBITS,
    OrbitSpec,
    ScenarioConfig,
    ScheduledEvent,
    SpacecraftConfig,
)
from basanova.telemetry_utils import AUTO_COLOR_LABEL
# pylint: enable=wrong-import-position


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
