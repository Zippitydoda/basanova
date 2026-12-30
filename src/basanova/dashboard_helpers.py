"""Pure data transformation helpers for the interactive mission dashboard."""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .models import (
    MAX_EVENTS,
    MAX_ORBITS,
    ActivityTemplate,
    ComponentSpec,
    OrbitSpec,
    ScenarioConfig,
    ScheduledEvent,
    SpacecraftConfig,
)
from .results import SimulationResult

MAX_ORBIT_SELECTOR_ITEMS = 500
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


def events_to_dataframe(events: list[ScheduledEvent]) -> pd.DataFrame:
    """Convert ScheduledEvent list into an editable DataFrame for st.data_editor."""
    rows = []
    for idx, event in enumerate(events):
        if isinstance(event.orbit, list):
            orbit_str = ",".join(str(x) for x in event.orbit)
        else:
            orbit_str = str(event.orbit)
        rows.append(
            {
                "orbit": orbit_str,
                "start_min": round(event.start_sec / 60.0, 2),
                "duration_min": round(event.duration_sec / 60.0, 2),
                "activity": event.activity,
                "label": event.label or event.activity,
                "_base_idx": idx,
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=["orbit", "start_min", "duration_min", "activity", "label", "_base_idx"]
        )
    return pd.DataFrame(rows)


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


def resolve_component_table_edits(
    df: pd.DataFrame,
    base_spacecraft: SpacecraftConfig,
) -> ComponentTableResolution:
    """Validate an edited component table, apply gentle defaults, and reconcile activity references."""
    components, mode_renames = _parse_component_rows(df)

    reconciled_activities: dict[str, ActivityTemplate] = {}
    warnings: list[str] = []
    for act_name, act in base_spacecraft.activities.items():
        new_modes, act_warnings = _reconcile_component_modes(
            act.component_modes,
            components,
            mode_renames,
            f"Activity '{act_name}'",
        )
        warnings.extend(act_warnings)
        reconciled_activities[act_name] = dataclasses.replace(act, component_modes=new_modes)

    normalized_df = _components_dict_to_dataframe(components)
    return ComponentTableResolution(
        components=components,
        activities=reconciled_activities,
        mode_renames=mode_renames,
        normalized_df=normalized_df,
        warnings=warnings,
    )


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
