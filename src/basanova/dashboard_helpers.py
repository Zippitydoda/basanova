"""Pure data transformation helpers for the interactive mission dashboard."""
# pylint: disable=too-many-lines

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .models import (
    MAX_EVENTS,
    MAX_ORBITS,
    VALID_BORESIGHTS,
    VALID_POINTING_MODES,
    ActivityTemplate,
    ComponentSpec,
    OrbitSpec,
    ScenarioConfig,
    ScheduledEvent,
    SpacecraftConfig,
)
from .results import SimulationResult
from .telemetry_utils import (
    AUTO_COLOR_LABEL,
    color_hex_to_label,
    normalize_color_value,
    pick_contrasting_activity_color,
)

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
COMPONENT_TABLE_COLUMNS = [
    "component",
    "mode",
    "watts",
    "is_default",
    "is_eclipse",
    "notes",
    "_orig_component",
    "_orig_mode",
]
ACTIVITY_SUMMARY_COLUMNS = [
    "Activity",
    "Pointing",
    "Boresight",
    "Off-sun (°)",
    "Component overrides",
    "Sunlit load (W)",
    "Eclipse load (W)",
    "Description",
]


def config_cache_key(*configs: object) -> str:
    """Return a canonical, order-independent JSON key for one or more dataclass configs."""
    serialized = [
        dataclasses.asdict(cfg) if dataclasses.is_dataclass(cfg) and not isinstance(cfg, type) else cfg
        for cfg in configs
    ]
    return json.dumps(serialized, sort_keys=True, separators=(",", ":"))


def _apply_component_watt_overrides(
    components: dict[str, ComponentSpec],
    component_watt_overrides: dict[tuple[str, str], float] | None,
) -> dict[str, ComponentSpec]:
    if not component_watt_overrides:
        return components
    updated = dict(components)
    for (component_name, mode_name), watts in component_watt_overrides.items():
        if component_name in updated and mode_name in updated[component_name].modes:
            previous = updated[component_name]
            updated_modes = dict(previous.modes)
            updated_modes[mode_name] = max(0.0, float(watts))
            updated[component_name] = ComponentSpec(
                name=previous.name,
                modes=updated_modes,
                default_mode=previous.default_mode,
                eclipse_mode=previous.eclipse_mode,
                notes=previous.notes,
            )
    return updated


def apply_bus_overrides(  # pylint: disable=too-many-arguments
    spacecraft_cfg: SpacecraftConfig,
    *,
    max_solar_power_w: float | None = None,
    battery_capacity_wh: float | None = None,
    min_soc_pct: float | None = None,
    component_watt_overrides: dict[tuple[str, str], float] | None = None,
    components_override: dict[str, ComponentSpec] | None = None,
    activities_override: dict[str, ActivityTemplate] | None = None,
) -> SpacecraftConfig:
    """Return a validated copy of SpacecraftConfig with interactive UI overrides applied."""
    solar_array = spacecraft_cfg.solar_array
    if max_solar_power_w is not None:
        solar_array = dataclasses.replace(solar_array, max_power_w=float(max_solar_power_w))

    battery = spacecraft_cfg.battery
    battery_updates: dict[str, Any] = {}
    if battery_capacity_wh is not None:
        battery_updates["capacity_wh"] = float(battery_capacity_wh)
    if min_soc_pct is not None:
        battery_updates["min_soc_pct"] = float(min_soc_pct)
    if battery_updates:
        battery = dataclasses.replace(battery, **battery_updates)

    base_components = (
        dict(components_override) if components_override is not None else dict(spacecraft_cfg.components)
    )
    components = _apply_component_watt_overrides(base_components, component_watt_overrides)
    activities = (
        dict(activities_override) if activities_override is not None else dict(spacecraft_cfg.activities)
    )
    updated = dataclasses.replace(
        spacecraft_cfg,
        solar_array=solar_array,
        battery=battery,
        components=components,
        activities=activities,
    )
    updated.validate()
    return updated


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


def append_event_to_dataframe(  # pylint: disable=too-many-arguments
    events_df: pd.DataFrame,
    *,
    orbit: str,
    start_min: float,
    duration_min: float,
    activity: str,
    color: str = AUTO_COLOR_LABEL,
    label: str = "",
) -> pd.DataFrame:
    """Validate and append a new scheduled event row to the mission schedule DataFrame."""
    existing_count = 0 if events_df is None else len(events_df)
    if existing_count + 1 > MAX_EVENTS:
        raise ValueError(
            f"Scheduled event row count ({existing_count + 1}) exceeds safety limit of {MAX_EVENTS}."
        )

    orbit_text = _format_orbit_value(_parse_orbit_field(orbit))
    start_f = _parse_event_minutes(start_min, "start_min", allow_zero=True)
    duration_f = _parse_event_minutes(duration_min, "duration_min", allow_zero=False)

    activity_name = _clean_optional_str(activity)
    if not activity_name:
        raise ValueError("Event activity cannot be blank.")

    color_label = color_hex_to_label(normalize_color_value(color))
    clean_label = _clean_optional_str(label) or activity_name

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


def _components_dict_to_dataframe(components: dict[str, ComponentSpec]) -> pd.DataFrame:
    rows = []
    for component_name, component in components.items():
        for mode_name, watts in component.modes.items():
            rows.append(
                {
                    "component": component_name,
                    "mode": mode_name,
                    "watts": float(watts),
                    "is_default": mode_name == component.default_mode,
                    "is_eclipse": component.eclipse_mode is not None and mode_name == component.eclipse_mode,
                    "notes": component.notes,
                    "_orig_component": component_name,
                    "_orig_mode": mode_name,
                }
            )
    if not rows:
        return pd.DataFrame(columns=COMPONENT_TABLE_COLUMNS)
    return pd.DataFrame(rows, columns=COMPONENT_TABLE_COLUMNS)


def components_to_dataframe(spacecraft_cfg: SpacecraftConfig) -> pd.DataFrame:
    """Represent component power modes as a tidy editable table."""
    return _components_dict_to_dataframe(spacecraft_cfg.components)


@dataclass(frozen=True)
class ComponentTableResolution:
    """Validated component specs, reconciled activities, rename map, and normalized table."""

    components: dict[str, ComponentSpec]
    activities: dict[str, ActivityTemplate]
    mode_renames: dict[tuple[str, str], tuple[str, str]]
    normalized_df: pd.DataFrame
    warnings: list[str]


def _clean_optional_str(val: Any) -> str:
    if val is None or (not isinstance(val, str) and pd.isna(val)):
        return ""
    return str(val).strip()


def _parse_bool_flag(val: Any) -> bool:
    if val is None or (not isinstance(val, str) and pd.isna(val)):
        return False
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, str):
        return val.strip().lower() in {"true", "1", "yes"}
    return bool(val)


def _parse_non_negative_watts(raw_val: Any, comp_name: str, mode_name: str, row_num: int) -> float:
    if raw_val is None or isinstance(raw_val, bool) or (not isinstance(raw_val, str) and pd.isna(raw_val)):
        raise ValueError(
            f"Row {row_num} ('{comp_name}' / '{mode_name}'): wattage must be a finite number >= 0."
        )
    try:
        watts = float(raw_val)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Row {row_num} ('{comp_name}' / '{mode_name}'): wattage must be a finite number >= 0, got {raw_val!r}."
        ) from exc
    if not math.isfinite(watts) or watts < 0.0:
        raise ValueError(
            f"Row {row_num} ('{comp_name}' / '{mode_name}'): wattage must be finite and >= 0, got {watts}."
        )
    return watts


def _build_components_from_grouped(grouped: dict[str, dict[str, Any]]) -> dict[str, ComponentSpec]:
    components: dict[str, ComponentSpec] = {}
    for comp_name, bucket in grouped.items():
        if len(bucket["defaults"]) > 1:
            raise ValueError(
                f"Component '{comp_name}' has multiple default modes checked "
                f"({', '.join(bucket['defaults'])}); select at most one."
            )
        if len(bucket["eclipses"]) > 1:
            raise ValueError(
                f"Component '{comp_name}' has multiple eclipse modes checked "
                f"({', '.join(bucket['eclipses'])}); select at most one."
            )
        default_mode = bucket["defaults"][0] if bucket["defaults"] else next(iter(bucket["modes"].keys()))
        eclipse_mode = bucket["eclipses"][0] if bucket["eclipses"] else None
        components[comp_name] = ComponentSpec(
            name=comp_name,
            modes=bucket["modes"],
            default_mode=default_mode,
            eclipse_mode=eclipse_mode,
            notes=bucket["notes"],
        )
    return components


def _parse_component_rows(
    df: pd.DataFrame,
) -> tuple[dict[str, ComponentSpec], dict[tuple[str, str], tuple[str, str]]]:
    if df is None or df.empty:
        raise ValueError("Component table cannot be empty; at least one component mode is required.")

    grouped: dict[str, dict[str, Any]] = {}
    orig_claims: dict[tuple[str, str], list[tuple[str, str]]] = {}

    for row_num, (_, row) in enumerate(df.iterrows(), start=1):
        comp_name = _clean_optional_str(row.get("component"))
        if not comp_name:
            raise ValueError(f"Row {row_num}: component name cannot be blank.")
        mode_name = _clean_optional_str(row.get("mode"))
        if not mode_name:
            raise ValueError(f"Row {row_num} (component '{comp_name}'): mode name cannot be blank.")
        watts = _parse_non_negative_watts(row.get("watts"), comp_name, mode_name, row_num)

        bucket = grouped.setdefault(
            comp_name,
            {"modes": {}, "defaults": [], "eclipses": [], "notes": ""},
        )
        if mode_name in bucket["modes"]:
            raise ValueError(f"Duplicate component/mode row: '{comp_name}' / '{mode_name}'.")
        bucket["modes"][mode_name] = watts

        if _parse_bool_flag(row.get("is_default")):
            bucket["defaults"].append(mode_name)
        if _parse_bool_flag(row.get("is_eclipse")):
            bucket["eclipses"].append(mode_name)
        row_note = _clean_optional_str(row.get("notes"))
        if row_note and not bucket["notes"]:
            bucket["notes"] = row_note

        orig_comp = _clean_optional_str(row.get("_orig_component"))
        orig_mode = _clean_optional_str(row.get("_orig_mode"))
        if orig_comp and orig_mode:
            orig_claims.setdefault((orig_comp, orig_mode), []).append((comp_name, mode_name))

    components = _build_components_from_grouped(grouped)
    mode_renames = {
        orig_key: targets[0]
        for orig_key, targets in orig_claims.items()
        if len(targets) == 1 and targets[0] != orig_key
    }
    return components, mode_renames


def _reconcile_component_modes(
    component_modes: dict[str, str],
    components: dict[str, ComponentSpec],
    mode_renames: dict[tuple[str, str], tuple[str, str]],
    context_label: str,
) -> tuple[dict[str, str], list[str]]:
    updated: dict[str, str] = {}
    warnings: list[str] = []
    for comp_name, mode_name in component_modes.items():
        target_comp, target_mode = mode_renames.get((comp_name, mode_name), (comp_name, mode_name))
        if target_comp in components and target_mode in components[target_comp].modes:
            updated[target_comp] = target_mode
        else:
            warnings.append(
                f"{context_label}: pruned reference to missing component mode '{comp_name}.{mode_name}'."
            )
    return updated, warnings


def reconcile_activities_against_components(
    activities: dict[str, ActivityTemplate],
    components: dict[str, ComponentSpec],
    mode_renames: dict[tuple[str, str], tuple[str, str]] | None = None,
) -> tuple[dict[str, ActivityTemplate], list[str]]:
    """Reconcile activity component-mode overrides against components and optional renames."""
    renames = mode_renames or {}
    reconciled_activities: dict[str, ActivityTemplate] = {}
    warnings: list[str] = []
    for act_name, act in activities.items():
        new_modes, act_warnings = _reconcile_component_modes(
            act.component_modes,
            components,
            renames,
            f"Activity '{act_name}'",
        )
        warnings.extend(act_warnings)
        reconciled_activities[act_name] = dataclasses.replace(act, component_modes=new_modes)
    return reconciled_activities, warnings


def activities_to_summary_dataframe(
    activities: dict[str, ActivityTemplate],
    components: dict[str, ComponentSpec],
) -> pd.DataFrame:
    """Build a summary table of activity definitions with sunlit and eclipse bus loads."""
    rows = []
    for act_name, act in activities.items():
        overrides = (
            ", ".join(f"{comp_name}: {mode_name}" for comp_name, mode_name in act.component_modes.items())
            if act.component_modes
            else "—"
        )
        sunlit_w = sum(
            comp.power_for_mode(act.component_modes.get(comp.name, comp.default_mode))
            for comp in components.values()
        )
        eclipse_w = sum(
            comp.power_for_mode(
                act.component_modes.get(comp.name, comp.eclipse_mode or comp.default_mode)
            )
            for comp in components.values()
        )
        rows.append(
            {
                "Activity": act_name,
                "Pointing": act.pointing,
                "Boresight": act.boresight,
                "Off-sun (°)": float(act.off_sun_deg),
                "Component overrides": overrides,
                "Sunlit load (W)": round(sunlit_w, 1),
                "Eclipse load (W)": round(eclipse_w, 1),
                "Description": act.description,
            }
        )
    if not rows:
        return pd.DataFrame(columns=ACTIVITY_SUMMARY_COLUMNS)
    return pd.DataFrame(rows, columns=ACTIVITY_SUMMARY_COLUMNS)


def _validate_activity_template(
    template: ActivityTemplate,
    components: dict[str, ComponentSpec],
) -> ActivityTemplate:
    new_name = template.name.strip()
    if not new_name:
        raise ValueError("Activity name cannot be blank.")
    if template.pointing not in VALID_POINTING_MODES:
        valid = ", ".join(sorted(VALID_POINTING_MODES))
        raise ValueError(
            f"Activity '{new_name}' has invalid pointing '{template.pointing}'; expected one of [{valid}]."
        )
    if template.boresight not in VALID_BORESIGHTS:
        valid = ", ".join(sorted(VALID_BORESIGHTS))
        raise ValueError(
            f"Activity '{new_name}' has invalid boresight '{template.boresight}'; expected one of [{valid}]."
        )
    if isinstance(template.off_sun_deg, bool) or not math.isfinite(float(template.off_sun_deg)):
        raise ValueError(f"Activity '{new_name}' off_sun_deg must be a finite number.")

    clean_modes: dict[str, str] = {}
    for comp_name, mode_name in template.component_modes.items():
        if comp_name not in components:
            raise ValueError(f"Activity '{new_name}' references unknown component '{comp_name}'.")
        if mode_name not in components[comp_name].modes:
            valid_modes = ", ".join(sorted(components[comp_name].modes))
            raise ValueError(
                f"Activity '{new_name}' references unknown mode '{mode_name}' for component "
                f"'{comp_name}'; valid modes: [{valid_modes}]."
            )
        clean_modes[comp_name] = mode_name

    return ActivityTemplate(
        name=new_name,
        pointing=template.pointing,
        boresight=template.boresight,
        component_modes=clean_modes,
        off_sun_deg=float(template.off_sun_deg),
        description=template.description.strip(),
        color=normalize_color_value(template.color),
    )


def upsert_activity_template(
    activities: dict[str, ActivityTemplate],
    components: dict[str, ComponentSpec],
    *,
    original_name: str | None,
    template: ActivityTemplate,
) -> dict[str, ActivityTemplate]:
    """Validate and create, update, or rename an ActivityTemplate while preserving dict order."""
    clean_template = _validate_activity_template(template, components)
    new_name = clean_template.name

    if original_name is not None and original_name not in activities:
        raise ValueError(f"Activity '{original_name}' does not exist.")
    if (original_name is None or new_name != original_name) and new_name in activities:
        raise ValueError(f"Activity '{new_name}' already exists.")

    if original_name is None:
        if clean_template.color is None:
            used_colors = [a.color for a in activities.values() if a.color]
            clean_template = dataclasses.replace(
                clean_template,
                color=pick_contrasting_activity_color(used_colors),
            )
        return {**activities, new_name: clean_template}

    if clean_template.color is None and activities[original_name].color is not None:
        clean_template = dataclasses.replace(
            clean_template,
            color=activities[original_name].color,
        )

    updated: dict[str, ActivityTemplate] = {}
    for existing_name, existing_act in activities.items():
        if existing_name == original_name:
            updated[new_name] = clean_template
        else:
            updated[existing_name] = existing_act
    return updated


def delete_activity_template(
    activities: dict[str, ActivityTemplate],
    name: str,
    *,
    protected_names: set[str] | None = None,
) -> dict[str, ActivityTemplate]:
    """Delete an ActivityTemplate by name, rejecting missing or protected activities."""
    if protected_names and name in protected_names:
        raise ValueError(f"Activity '{name}' is protected and cannot be deleted.")
    if name not in activities:
        raise ValueError(f"Activity '{name}' does not exist.")
    return {act_name: act for act_name, act in activities.items() if act_name != name}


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


def resolve_component_table_edits(
    df: pd.DataFrame,
    base_spacecraft: SpacecraftConfig,
    active_activities: dict[str, ActivityTemplate] | None = None,
) -> ComponentTableResolution:
    """Validate an edited component table, apply gentle defaults, and reconcile activity references."""
    components, mode_renames = _parse_component_rows(df)
    source_activities = (
        active_activities if active_activities is not None else base_spacecraft.activities
    )
    reconciled_activities, warnings = reconcile_activities_against_components(
        source_activities,
        components,
        mode_renames=mode_renames,
    )

    normalized_df = _components_dict_to_dataframe(components)
    return ComponentTableResolution(
        components=components,
        activities=reconciled_activities,
        mode_renames=mode_renames,
        normalized_df=normalized_df,
        warnings=warnings,
    )


def default_new_component_modes_df() -> pd.DataFrame:
    """Return a starter operating-modes DataFrame for the Add Component dialog."""
    return pd.DataFrame(
        [
            {"mode": "off", "watts": 0.0, "is_default": True, "is_eclipse": False},
            {"mode": "active", "watts": 25.0, "is_default": False, "is_eclipse": False},
        ],
        columns=["mode", "watts", "is_default", "is_eclipse"],
    )


def append_new_component_to_dataframe(
    comp_df: pd.DataFrame,
    *,
    component_name: str,
    notes: str,
    modes_df: pd.DataFrame,
) -> pd.DataFrame:
    """Validate and append a new component's operating modes to the component table DataFrame."""
    name = _clean_optional_str(component_name)
    if not name:
        raise ValueError("Component name cannot be blank.")
    if comp_df is not None and not comp_df.empty and "component" in comp_df.columns:
        existing_components = {_clean_optional_str(val) for val in comp_df["component"]}
        if name in existing_components:
            raise ValueError(f"Component '{name}' already exists.")
    if modes_df is None or modes_df.empty:
        raise ValueError("Provide at least one operating mode for the new component.")

    clean_notes = _clean_optional_str(notes)
    rows = [
        {
            "component": name,
            "mode": _clean_optional_str(row.get("mode")),
            "watts": row.get("watts"),
            "is_default": _parse_bool_flag(row.get("is_default")),
            "is_eclipse": _parse_bool_flag(row.get("is_eclipse")),
            "notes": clean_notes,
            "_orig_component": "",
            "_orig_mode": "",
        }
        for _, row in modes_df.iterrows()
    ]
    new_rows_df = pd.DataFrame(rows, columns=COMPONENT_TABLE_COLUMNS)
    if comp_df is None or comp_df.empty:
        return new_rows_df
    return pd.concat([comp_df.copy(), new_rows_df], ignore_index=True)


def _parse_mode_watts(raw_val: Any, comp: str, mode: str) -> float:
    if raw_val is None or isinstance(raw_val, bool) or (not isinstance(raw_val, str) and pd.isna(raw_val)):
        raise ValueError(f"Wattage for '{comp}' / '{mode}' must be a finite number >= 0.")
    try:
        watts_f = float(raw_val)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Wattage for '{comp}' / '{mode}' must be a finite number >= 0, got {raw_val!r}."
        ) from exc
    if not math.isfinite(watts_f) or watts_f < 0.0:
        raise ValueError(f"Wattage for '{comp}' / '{mode}' must be finite and >= 0, got {watts_f}.")
    return watts_f


def _first_non_empty_note(df: pd.DataFrame, comp_mask: pd.Series) -> str:
    if "notes" not in df.columns:
        return ""
    for raw_note in df.loc[comp_mask, "notes"]:
        cleaned = _clean_optional_str(raw_note)
        if cleaned:
            return cleaned
    return ""


def append_mode_to_component_dataframe(  # pylint: disable=too-many-arguments
    comp_df: pd.DataFrame,
    *,
    component_name: str,
    mode_name: str,
    watts: float,
    is_default: bool = False,
    is_eclipse: bool = False,
) -> pd.DataFrame:
    """Validate and append a new operating mode row to an existing component in the table DataFrame."""
    comp = _clean_optional_str(component_name)
    if not comp:
        raise ValueError("Component name cannot be blank.")
    if comp_df is None or comp_df.empty or "component" not in comp_df.columns:
        raise ValueError(f"Component '{comp}' does not exist.")

    updated = comp_df.copy()
    comp_mask = updated["component"].map(_clean_optional_str) == comp
    if not bool(comp_mask.any()):
        raise ValueError(f"Component '{comp}' does not exist.")

    mode = _clean_optional_str(mode_name)
    if not mode:
        raise ValueError("Mode name cannot be blank.")

    existing_modes = {_clean_optional_str(val) for val in updated.loc[comp_mask, "mode"]}
    if mode in existing_modes:
        raise ValueError(f"Mode '{mode}' already exists for component '{comp}'.")

    watts_f = _parse_mode_watts(watts, comp, mode)

    if is_default:
        updated.loc[comp_mask, "is_default"] = False
    if is_eclipse:
        updated.loc[comp_mask, "is_eclipse"] = False

    new_row = pd.DataFrame(
        [
            {
                "component": comp,
                "mode": mode,
                "watts": watts_f,
                "is_default": bool(is_default),
                "is_eclipse": bool(is_eclipse),
                "notes": _first_non_empty_note(updated, comp_mask),
                "_orig_component": "",
                "_orig_mode": "",
            }
        ],
        columns=COMPONENT_TABLE_COLUMNS,
    )
    return pd.concat([updated, new_row], ignore_index=True)


def reconcile_scenario_component_refs(
    scenario: ScenarioConfig,
    resolution: ComponentTableResolution,
) -> tuple[ScenarioConfig, list[str]]:
    """Reconcile scenario default modes, custom activities, and event overrides against component edits."""
    new_default_modes, extra_warnings = _reconcile_component_modes(
        scenario.default_component_modes,
        resolution.components,
        resolution.mode_renames,
        "Scenario default_component_modes",
    )

    new_activities: dict[str, ActivityTemplate] = {}
    for act_name, act in scenario.activities.items():
        new_modes, warnings = _reconcile_component_modes(
            act.component_modes,
            resolution.components,
            resolution.mode_renames,
            f"Scenario activity '{act_name}'",
        )
        extra_warnings.extend(warnings)
        new_activities[act_name] = dataclasses.replace(act, component_modes=new_modes)

    new_events: list[ScheduledEvent] = []
    for idx, event in enumerate(scenario.events):
        new_modes, warnings = _reconcile_component_modes(
            event.component_modes,
            resolution.components,
            resolution.mode_renames,
            f"Event #{idx + 1} ('{event.label or event.activity}')",
        )
        extra_warnings.extend(warnings)
        new_events.append(dataclasses.replace(event, component_modes=new_modes))

    updated_scenario = dataclasses.replace(
        scenario,
        default_component_modes=new_default_modes,
        activities=new_activities,
        events=new_events,
    )
    return updated_scenario, extra_warnings


def spacecraft_to_yaml(spacecraft_cfg: SpacecraftConfig) -> str:
    """Serialize a full SpacecraftConfig to clean YAML compatible with load_spacecraft."""
    components_payload: dict[str, Any] = {}
    for comp_name, comp in spacecraft_cfg.components.items():
        comp_entry: dict[str, Any] = {"default_mode": comp.default_mode}
        if comp.eclipse_mode is not None:
            comp_entry["eclipse_mode"] = comp.eclipse_mode
        if comp.notes:
            comp_entry["notes"] = comp.notes
        comp_entry["modes"] = {str(mode): float(watts) for mode, watts in comp.modes.items()}
        components_payload[str(comp_name)] = comp_entry

    activities_payload: dict[str, Any] = {}
    for act_name, act in spacecraft_cfg.activities.items():
        act_entry: dict[str, Any] = {}
        if act.description:
            act_entry["description"] = act.description
        act_entry["pointing"] = act.pointing
        act_entry["boresight"] = act.boresight
        if act.off_sun_deg != 0.0:
            act_entry["off_sun_deg"] = float(act.off_sun_deg)
        if act.color is not None:
            act_entry["color"] = act.color
        act_entry["component_modes"] = {str(k): str(v) for k, v in act.component_modes.items()}
        activities_payload[str(act_name)] = act_entry

    payload: dict[str, Any] = {
        "name": spacecraft_cfg.name,
        "description": spacecraft_cfg.description,
        "mass_kg": float(spacecraft_cfg.mass_kg),
        "solar_array": {
            "max_power_w": float(spacecraft_cfg.solar_array.max_power_w),
            "efficiency": float(spacecraft_cfg.solar_array.efficiency),
            "panel_normal_B": [float(x) for x in spacecraft_cfg.solar_array.panel_normal_B],
        },
        "geometry": {
            "camera_boresight_B": [float(x) for x in spacecraft_cfg.geometry.camera_boresight_B],
            "antenna_boresight_B": [float(x) for x in spacecraft_cfg.geometry.antenna_boresight_B],
        },
        "battery": {
            "capacity_wh": float(spacecraft_cfg.battery.capacity_wh),
            "min_soc_pct": float(spacecraft_cfg.battery.min_soc_pct),
            "default_initial_soc_pct": float(spacecraft_cfg.battery.default_initial_soc_pct),
        },
        "components": components_payload,
        "activities": activities_payload,
    }
    return yaml.safe_dump(payload, sort_keys=False)


def delete_component_from_dataframe(comp_df: pd.DataFrame, *, component_name: str) -> pd.DataFrame:
    """Remove all rows for ``component_name`` from ``comp_df``, preserving at least one component."""
    target = str(component_name).strip()
    if not target:
        raise ValueError("Select a component to delete.")
    if comp_df is None or comp_df.empty:
        raise ValueError("Component table is already empty.")
    comp_series = comp_df["component"].astype(str).str.strip()
    if not (comp_series == target).any():
        raise ValueError(f"Component '{target}' was not found.")
    remaining = comp_df.loc[comp_series != target].reset_index(drop=True)
    if remaining.empty:
        raise ValueError("Cannot delete the last remaining spacecraft component.")
    return remaining


def delete_mode_from_dataframe(
    comp_df: pd.DataFrame,
    *,
    component_name: str,
    mode_name: str,
) -> pd.DataFrame:
    """Remove one ``(component_name, mode_name)`` row, requiring the component to keep >= 1 mode."""
    target_comp = str(component_name).strip()
    target_mode = str(mode_name).strip()
    if not target_comp or not target_mode:
        raise ValueError("Select both a component and a mode to delete.")
    if comp_df is None or comp_df.empty:
        raise ValueError("Component table is already empty.")
    comp_series = comp_df["component"].astype(str).str.strip()
    mode_series = comp_df["mode"].astype(str).str.strip()
    comp_mask = comp_series == target_comp
    row_mask = comp_mask & (mode_series == target_mode)
    if not row_mask.any():
        raise ValueError(f"Mode '{target_mode}' was not found on component '{target_comp}'.")
    if int(comp_mask.sum()) <= 1:
        raise ValueError(
            f"Component '{target_comp}' only has one mode; delete the component instead."
        )
    return comp_df.loc[~row_mask].reset_index(drop=True)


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


def dataframe_to_component_overrides(df: pd.DataFrame) -> dict[tuple[str, str], float]:
    """Extract edited component wattage overrides mapping ``(component, mode)`` to Watts."""
    overrides: dict[tuple[str, str], float] = {}
    if df is None or df.empty:
        return overrides
    for _, row in df.iterrows():
        component_name = str(row["component"])
        mode_name = str(row["mode"])
        watts = float(row["watts"]) if not pd.isna(row["watts"]) else 0.0
        if not math.isfinite(watts):
            raise ValueError(f"Component '{component_name}' mode '{mode_name}' wattage must be finite.")
        overrides[(component_name, mode_name)] = max(0.0, watts)
    return overrides


@dataclass(frozen=True)
class ScenarioUpdate:
    """Bundled orbit, initial SoC, and schedule edits applied to a ScenarioConfig."""

    orbit: OrbitSpec
    initial_soc_pct: float
    auto_eclipse_heaters: bool
    events: list[ScheduledEvent]
    name: str | None = None


def build_updated_scenario(
    base_scenario: ScenarioConfig,
    update: ScenarioUpdate,
) -> ScenarioConfig:
    """Return a copy of ``base_scenario`` updated with the interactive fields in ``update``."""
    return dataclasses.replace(
        base_scenario,
        name=update.name if update.name is not None else base_scenario.name,
        orbit=update.orbit,
        initial_soc_pct=float(update.initial_soc_pct),
        auto_eclipse_heaters=bool(update.auto_eclipse_heaters),
        events=update.events,
    )


def comparison_summary_df(named_runs: list[tuple[str, SimulationResult]]) -> pd.DataFrame:
    """Build a structured side-by-side comparison DataFrame across pinned runs."""
    rows = []
    for label, result in named_runs:
        summary = result.summary
        rows.append(
            {
                "Run": label,
                "Status": "HEALTHY" if summary.healthy else "DEAD (<Limit)",
                "Power Positive": "Yes" if summary.power_positive else "No",
                "Alt (km)": round(summary.altitude_km, 0),
                "Incl (°)": round(result.scenario.orbit.inclination_deg, 1),
                "Orbits": summary.num_orbits,
                "Array (W)": round(result.spacecraft.solar_array.max_power_w, 0),
                "Battery (Wh)": round(result.spacecraft.battery.capacity_wh, 0),
                "Init SoC (%)": round(summary.initial_soc_pct, 1),
                "Min SoC (%)": round(summary.min_soc_pct, 2),
                "Final SoC (%)": round(summary.final_soc_pct, 2),
                "Solar Gen (Wh)": round(summary.total_energy_generated_wh, 1),
                "Load Used (Wh)": round(summary.total_energy_consumed_wh, 1),
                "Net Margin (Wh/orb)": round(summary.net_energy_generated_minus_load_wh / summary.num_orbits, 2),
                "Breach Time (min)": round(summary.first_breach_time_min, 1)
                if summary.first_breach_time_min is not None
                else None,
            }
        )
    return pd.DataFrame(rows)
