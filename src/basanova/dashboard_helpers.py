"""Pure data transformation helpers for the interactive mission dashboard."""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .models import (
    MAX_EVENTS,
    MAX_ORBITS,
    ComponentSpec,
    OrbitSpec,
    ScenarioConfig,
    ScheduledEvent,
    SpacecraftConfig,
)
from .results import SimulationResult

MAX_ORBIT_SELECTOR_ITEMS = 500


def config_cache_key(*configs: object) -> str:
    """Return a canonical, order-independent JSON key for one or more dataclass configs."""
    serialized = [
        dataclasses.asdict(cfg) if dataclasses.is_dataclass(cfg) and not isinstance(cfg, type) else cfg
        for cfg in configs
    ]
    return json.dumps(serialized, sort_keys=True, separators=(",", ":"))


def apply_bus_overrides(
    spacecraft_cfg: SpacecraftConfig,
    *,
    max_solar_power_w: float | None = None,
    battery_capacity_wh: float | None = None,
    min_soc_pct: float | None = None,
    component_watt_overrides: dict[tuple[str, str], float] | None = None,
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

    components = dict(spacecraft_cfg.components)
    if component_watt_overrides:
        for (component_name, mode_name), watts in component_watt_overrides.items():
            if component_name in components and mode_name in components[component_name].modes:
                previous = components[component_name]
                updated_modes = dict(previous.modes)
                updated_modes[mode_name] = max(0.0, float(watts))
                components[component_name] = ComponentSpec(
                    name=previous.name,
                    modes=updated_modes,
                    default_mode=previous.default_mode,
                    eclipse_mode=previous.eclipse_mode,
                    notes=previous.notes,
                )

    updated = dataclasses.replace(
        spacecraft_cfg,
        solar_array=solar_array,
        battery=battery,
        components=components,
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


def components_to_dataframe(spacecraft_cfg: SpacecraftConfig) -> pd.DataFrame:
    """Represent component power modes as a tidy editable table."""
    rows = []
    for component_name, component in spacecraft_cfg.components.items():
        for mode_name, watts in component.modes.items():
            rows.append(
                {
                    "component": component_name,
                    "mode": mode_name,
                    "watts": float(watts),
                    "is_default": mode_name == component.default_mode,
                    "notes": component.notes,
                }
            )
    return pd.DataFrame(rows)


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
