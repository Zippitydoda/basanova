"""Pure-Python helpers for mission schedule DataFrames, orbit parsing, and event CRUD."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..models import MAX_EVENTS, MAX_ORBITS, ScheduledEvent
from ..telemetry_utils import AUTO_COLOR_LABEL, color_hex_to_label, normalize_color_value
from ._parsing import clean_optional_str

MAX_ORBIT_SELECTOR_ITEMS = 500
EVENT_TABLE_COLUMNS = [
    "orbit",
    "start_min",
    "duration_min",
    "activity",
    "color",
    "label",
    "_base_idx",
]


@dataclass(frozen=True)
class NewEventInput:
    """Validated input bundle for appending a new scheduled event row."""

    orbit: str
    start_min: float
    duration_min: float
    activity: str
    color: str = AUTO_COLOR_LABEL
    label: str = ""


def _format_orbit_value(orbit_val: str | int | list[int]) -> str:
    if isinstance(orbit_val, list):
        return ",".join(str(x) for x in orbit_val)
    return str(orbit_val)


def events_to_dataframe(events: list[ScheduledEvent]) -> pd.DataFrame:
    """Convert ScheduledEvent list into an editable DataFrame for st.data_editor."""
    rows = []
    for idx, event in enumerate(events):
        rows.append(
            {
                "orbit": _format_orbit_value(event.orbit),
                "start_min": round(event.start_sec / 60.0, 2),
                "duration_min": round(event.duration_sec / 60.0, 2),
                "activity": event.activity,
                "color": color_hex_to_label(event.color),
                "label": event.label or event.activity,
                "_base_idx": idx,
            }
        )
    if not rows:
        return pd.DataFrame(columns=EVENT_TABLE_COLUMNS)
    return pd.DataFrame(rows, columns=EVENT_TABLE_COLUMNS)


def _parse_event_minutes(raw_val: float, field_name: str, *, allow_zero: bool) -> float:
    bound = ">= 0.0" if allow_zero else "> 0.0"
    if raw_val is None or isinstance(raw_val, bool):
        raise ValueError(f"Event {field_name} must be a finite number {bound}, got {raw_val!r}.")
    try:
        val = float(raw_val)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Event {field_name} must be a finite number {bound}, got {raw_val!r}."
        ) from exc
    if not math.isfinite(val) or (val < 0.0 if allow_zero else val <= 0.0):
        raise ValueError(f"Event {field_name} must be a finite number {bound}, got {raw_val!r}.")
    return val


def _parse_orbit_field(raw_val: Any) -> str | int | list[int]:
    if raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val)):
        return "all"
    text = str(raw_val).strip().lower()
    if not text or text == "all":
        return "all"
    if text == "absolute":
        return "absolute"
    if "," in text:
        parts = [part.strip() for part in text.split(",")]
        if len(parts) > MAX_ORBIT_SELECTOR_ITEMS:
            raise ValueError(
                f"Invalid orbit selector; at most {MAX_ORBIT_SELECTOR_ITEMS} comma-separated orbits are allowed."
            )
        if not parts or any(not p for p in parts):
            raise ValueError(
                f"Invalid orbit selector {raw_val!r}; expected comma-separated positive integers (e.g. '1,2')."
            )
        parsed: list[int] = []
        for part in parts:
            try:
                num = int(part)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid orbit selector {raw_val!r}; '{part}' is not a positive integer."
                ) from exc
            if num <= 0 or num > int(MAX_ORBITS):
                raise ValueError(
                    f"Invalid orbit selector {raw_val!r}; orbit numbers must be in [1, {int(MAX_ORBITS)}]."
                )
            parsed.append(num)
        return parsed
    try:
        fval = float(text)
    except ValueError as exc:
        raise ValueError(
            f"Invalid orbit selector {raw_val!r}; expected 'all', 'absolute', a positive integer, or '1,2'."
        ) from exc
    if not math.isfinite(fval) or not fval.is_integer() or int(fval) <= 0 or int(fval) > int(MAX_ORBITS):
        raise ValueError(
            f"Invalid orbit selector {raw_val!r}; orbit number must be a positive integer in [1, {int(MAX_ORBITS)}]."
        )
    return int(fval)


def append_event_to_dataframe(
    events_df: pd.DataFrame,
    event: NewEventInput,
) -> pd.DataFrame:
    """Validate and append a new scheduled event row to the mission schedule DataFrame."""
    existing_count = 0 if events_df is None else len(events_df)
    if existing_count + 1 > MAX_EVENTS:
        raise ValueError(
            f"Scheduled event row count ({existing_count + 1}) exceeds safety limit of {MAX_EVENTS}."
        )

    orbit_text = _format_orbit_value(_parse_orbit_field(event.orbit))
    start_f = _parse_event_minutes(event.start_min, "start_min", allow_zero=True)
    duration_f = _parse_event_minutes(event.duration_min, "duration_min", allow_zero=False)

    activity_name = clean_optional_str(event.activity)
    if not activity_name:
        raise ValueError("Event activity cannot be blank.")

    color_label = color_hex_to_label(normalize_color_value(event.color))
    clean_label = clean_optional_str(event.label) or activity_name

    new_row = pd.DataFrame(
        [
            {
                "orbit": orbit_text,
                "start_min": start_f,
                "duration_min": duration_f,
                "activity": activity_name,
                "color": color_label,
                "label": clean_label,
                "_base_idx": None,
            }
        ],
        columns=EVENT_TABLE_COLUMNS,
    )
    if events_df is None or events_df.empty:
        return new_row
    return pd.concat([events_df.copy(), new_row], ignore_index=True)


def delete_events_from_dataframe(
    events_df: pd.DataFrame,
    indices: Sequence[int],
) -> pd.DataFrame:
    """Remove the selected positional row ``indices`` from the mission schedule DataFrame."""
    if not indices:
        raise ValueError("Select at least one scheduled event to delete.")
    if events_df is None or events_df.empty:
        raise ValueError("Mission schedule has no events to delete.")
    unique_indices = sorted({int(idx) for idx in indices})
    if any(idx < 0 or idx >= len(events_df) for idx in unique_indices):
        raise ValueError("Selected event index is out of range.")
    keep_mask = [pos not in unique_indices for pos in range(len(events_df))]
    remaining = events_df.iloc[keep_mask].reset_index(drop=True)
    if remaining.empty:
        return pd.DataFrame(columns=list(events_df.columns))
    return remaining


def reconcile_schedule_df_for_activity_change(
    events_df: pd.DataFrame,
    *,
    old_name: str,
    new_name: str | None,
) -> tuple[pd.DataFrame, int]:
    """Update or drop rows in a schedule DataFrame when an activity is renamed or deleted."""
    if events_df is None or events_df.empty or "activity" not in events_df.columns:
        return (events_df.copy() if events_df is not None else pd.DataFrame()), 0

    updated = events_df.copy()
    mask = updated["activity"] == old_name
    count = int(mask.sum())

    if new_name is not None:
        if new_name == old_name or count == 0:
            return updated, 0
        updated.loc[mask, "activity"] = new_name
        return updated, count

    filtered = updated.loc[~mask].reset_index(drop=True)
    return filtered, count


def _find_matching_base(
    base_idx_raw: Any,
    has_base_idx_col: bool,
    match_key: tuple[str | int | list[int], str, str],
    state: tuple[list[ScheduledEvent] | None, set[int]],
) -> ScheduledEvent | None:
    """Match an edited table row back to its original ScheduledEvent to preserve hidden YAML overrides.

    Uses the hidden ``_base_idx`` column when present so deleting an earlier row never leaks its
    metadata onto shifted rows; falls back to ``(orbit, activity, label)`` matching otherwise.
    """
    base_events, used_base = state
    if not base_events:
        return None
    orbit_val, activity_name, label_str = match_key
    if has_base_idx_col:
        if base_idx_raw is None or pd.isna(base_idx_raw):
            return None
        base_idx = int(base_idx_raw)
        if 0 <= base_idx < len(base_events) and base_idx not in used_base:
            candidate = base_events[base_idx]
            if candidate.activity == activity_name:
                used_base.add(base_idx)
                return candidate
        return None
    for base_idx, candidate in enumerate(base_events):
        if base_idx in used_base:
            continue
        if (
            candidate.activity == activity_name
            and (candidate.label or candidate.activity) == label_str
            and candidate.orbit == orbit_val
        ):
            used_base.add(base_idx)
            return candidate
    return None


def _row_to_scheduled_event(
    row: pd.Series,
    has_base_idx_col: bool,
    state: tuple[list[ScheduledEvent] | None, set[int]],
) -> ScheduledEvent | None:
    raw_activity = row.get("activity")
    if (
        raw_activity is None
        or (isinstance(raw_activity, float) and np.isnan(raw_activity))
        or not str(raw_activity).strip()
    ):
        return None
    start_min = row.get("start_min", 0.0)
    duration_min = row.get("duration_min", 1.0)
    if pd.isna(start_min) or pd.isna(duration_min):
        return None
    start_min_f = float(start_min)
    duration_min_f = float(duration_min)
    if not math.isfinite(start_min_f) or not math.isfinite(duration_min_f):
        raise ValueError("Scheduled event start_min and duration_min must be finite numbers.")
    duration_sec = duration_min_f * 60.0
    if duration_sec <= 0:
        return None

    activity_name = str(raw_activity).strip()
    raw_label = row.get("label")
    label = (
        str(raw_label).strip() if raw_label is not None and not pd.isna(raw_label) else activity_name
    ) or activity_name
    orbit_val = _parse_orbit_field(row.get("orbit", "all"))
    matched = _find_matching_base(
        row.get("_base_idx") if has_base_idx_col else None,
        has_base_idx_col,
        (orbit_val, activity_name, label),
        state,
    )

    return ScheduledEvent(
        activity=activity_name,
        start_sec=max(0.0, start_min_f * 60.0),
        duration_sec=duration_sec,
        orbit=orbit_val,
        pointing=matched.pointing if matched else None,
        boresight=matched.boresight if matched else None,
        off_sun_deg=matched.off_sun_deg if matched else None,
        target_lon_deg=matched.target_lon_deg if matched else None,
        target_lat_deg=matched.target_lat_deg if matched else 0.0,
        component_modes=dict(matched.component_modes) if matched else {},
        label=label,
        color=(
            normalize_color_value(row.get("color"))
            if "color" in row.index
            else (matched.color if matched else None)
        ),
    )


def dataframe_to_events(
    df: pd.DataFrame,
    base_events: list[ScheduledEvent] | None = None,
) -> list[ScheduledEvent]:
    """Convert edited DataFrame rows back into ScheduledEvent instances.

    When ``base_events`` is provided, optional per-event overrides (pointing,
    boresight, off_sun_deg, target_lon_deg, target_lat_deg, component_modes)
    are preserved across edits and exports.
    """
    if df is None or df.empty:
        return []
    if len(df) > MAX_EVENTS:
        raise ValueError(f"Scheduled event row count ({len(df)}) exceeds safety limit of {MAX_EVENTS}")

    events: list[ScheduledEvent] = []
    has_base_idx_col = "_base_idx" in df.columns
    state = (base_events, set[int]())
    for _, row in df.iterrows():
        event = _row_to_scheduled_event(row, has_base_idx_col, state)
        if event is not None:
            events.append(event)
    return events
