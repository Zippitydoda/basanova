"""Pure data transformation helpers for the interactive mission dashboard."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .models import (
    ComponentSpec,
    OrbitSpec,
    ScenarioConfig,
    ScheduledEvent,
    SpacecraftConfig,
)
from .simulation import SimulationResult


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
            if num <= 0:
                raise ValueError(
                    f"Invalid orbit selector {raw_val!r}; orbit numbers must be >= 1."
                )
            parsed.append(num)
        return parsed
    try:
        fval = float(text)
    except ValueError as exc:
        raise ValueError(
            f"Invalid orbit selector {raw_val!r}; expected 'all', 'absolute', a positive integer, or '1,2'."
        ) from exc
    if not fval.is_integer() or int(fval) <= 0:
        raise ValueError(
            f"Invalid orbit selector {raw_val!r}; orbit number must be a positive integer."
        )
    return int(fval)


def _find_matching_base(
    base_idx_raw: Any,
    has_base_idx_col: bool,
    match_key: tuple[str | int | list[int], str, str],
    state: tuple[list[ScheduledEvent] | None, set[int]],
) -> ScheduledEvent | None:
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
    duration_sec = float(duration_min) * 60.0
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
        start_sec=max(0.0, float(start_min) * 60.0),
        duration_sec=duration_sec,
        orbit=orbit_val,
        pointing=matched.pointing if matched else None,
        boresight=matched.boresight if matched else None,
        off_sun_deg=matched.off_sun_deg if matched else None,
        solar_fraction=matched.solar_fraction if matched else None,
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
    boresight, off_sun_deg, solar_fraction, target_lon_deg, target_lat_deg,
    component_modes) are preserved across edits and exports.
    """
    if df is None or df.empty:
        return []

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
        overrides[(component_name, mode_name)] = max(0.0, watts)
    return overrides


@dataclass(frozen=True)
class ScenarioUpdate:  # pylint: disable=too-many-instance-attributes
    """Bundled orbit, simulation mode, and schedule edits applied to a ScenarioConfig."""

    orbit: OrbitSpec
    initial_soc_pct: float
    solar_mode: str
    auto_eclipse_heaters: bool
    events: list[ScheduledEvent]
    halt_on_breach: bool | None = None
    auto_slew: bool | None = None
    auto_slew_duration_sec: float | None = None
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
        solar_mode=str(update.solar_mode),
        auto_eclipse_heaters=bool(update.auto_eclipse_heaters),
        halt_on_breach=(
            bool(update.halt_on_breach)
            if update.halt_on_breach is not None
            else base_scenario.halt_on_breach
        ),
        auto_slew=(
            bool(update.auto_slew)
            if update.auto_slew is not None
            else base_scenario.auto_slew
        ),
        auto_slew_duration_sec=(
            float(update.auto_slew_duration_sec)
            if update.auto_slew_duration_sec is not None
            else base_scenario.auto_slew_duration_sec
        ),
        events=update.events,
    )


def _serialize_activity_template(template: Any) -> dict[str, Any]:
    activity_dict: dict[str, Any] = {
        "pointing": template.pointing,
        "boresight": template.boresight,
        "solar_fraction": template.solar_fraction,
    }
    if abs(template.off_sun_deg) > 1e-9:
        activity_dict["off_sun_deg"] = template.off_sun_deg
    if template.description:
        activity_dict["description"] = template.description
    if template.component_modes:
        activity_dict["component_modes"] = dict(template.component_modes)
    return activity_dict


def _serialize_scheduled_event(event: ScheduledEvent) -> dict[str, Any]:
    event_dict: dict[str, Any] = {
        "orbit": event.orbit,
        "start_min": round(event.start_sec / 60.0, 3),
        "duration_min": round(event.duration_sec / 60.0, 3),
        "activity": event.activity,
        "label": event.label or event.activity,
    }
    for attr in ("pointing", "boresight", "off_sun_deg", "solar_fraction"):
        value = getattr(event, attr)
        if value is not None:
            event_dict[attr] = value
    if event.target_lon_deg is not None:
        event_dict["target_lon_deg"] = event.target_lon_deg
        event_dict["target_lat_deg"] = event.target_lat_deg
    elif event.target_lat_deg != 0.0:
        event_dict["target_lat_deg"] = event.target_lat_deg
    if event.component_modes:
        event_dict["component_modes"] = dict(event.component_modes)
    return event_dict


def scenario_to_yaml_string(scenario_cfg: ScenarioConfig) -> str:
    """Serialize a ScenarioConfig to clean YAML so users can save custom dashboard scenarios."""
    orbit_payload: dict[str, Any] = {
        "altitude_km": scenario_cfg.orbit.altitude_km,
        "inclination_deg": scenario_cfg.orbit.inclination_deg,
        "raan_deg": scenario_cfg.orbit.raan_deg,
        "num_orbits": scenario_cfg.orbit.num_orbits,
        "start_at": scenario_cfg.orbit.start_at,
        "time_step_sec": scenario_cfg.orbit.time_step_sec,
    }
    if scenario_cfg.orbit.start_at == "angle" or abs(scenario_cfg.orbit.initial_true_anomaly_deg) > 1e-9:
        orbit_payload["initial_true_anomaly_deg"] = scenario_cfg.orbit.initial_true_anomaly_deg
    payload: dict[str, Any] = {
        "name": scenario_cfg.name,
        "description": scenario_cfg.description or "Custom scenario exported from interactive dashboard.",
        "orbit": orbit_payload,
        "initial_soc_pct": scenario_cfg.initial_soc_pct,
        "solar_mode": scenario_cfg.solar_mode,
        "normalize_solar_distance": scenario_cfg.normalize_solar_distance,
        "auto_eclipse_heaters": scenario_cfg.auto_eclipse_heaters,
        "default_activity": scenario_cfg.default_activity,
    }
    if scenario_cfg.halt_on_breach:
        payload["halt_on_breach"] = True
    if scenario_cfg.auto_slew:
        payload["auto_slew"] = True
        payload["auto_slew_duration_min"] = round(scenario_cfg.auto_slew_duration_sec / 60.0, 3)
    if scenario_cfg.default_component_modes:
        payload["default_component_modes"] = dict(scenario_cfg.default_component_modes)
    if scenario_cfg.activities:
        payload["activities"] = {
            name: _serialize_activity_template(template) for name, template in scenario_cfg.activities.items()
        }
    payload["events"] = [_serialize_scheduled_event(event) for event in scenario_cfg.events]
    return yaml.safe_dump(payload, sort_keys=False)


def component_energy_breakdown_df(result: SimulationResult) -> pd.DataFrame:
    """Compute energy (Wh), time-weighted average draw (W), peak draw (W), and load share (%) per component."""
    if len(result.time_sec) > 1:
        dt = np.diff(result.time_sec)
        total_sec = max(1e-9, float(result.time_sec[-1] - result.time_sec[0]))
    else:
        dt = np.array([1.0])
        total_sec = 1.0

    total_wh = max(1e-9, result.summary.total_energy_consumed_wh)
    rows = []
    for component_name, watts in result.component_power_w.items():
        if len(watts) > 1:
            energy_wh = float(np.sum(watts[1:] * dt) / 3600.0)
            avg_power_w = energy_wh * 3600.0 / total_sec
        else:
            energy_wh = 0.0
            avg_power_w = float(watts[0]) if len(watts) else 0.0
        rows.append(
            {
                "Component": component_name.replace("_", " ").title(),
                "Energy Used (Wh)": round(energy_wh, 2),
                "Avg Power (W)": round(avg_power_w, 2),
                "Peak Power (W)": round(float(np.max(watts)), 1),
                "Share of Total Load (%)": round(100.0 * energy_wh / total_wh, 1),
            }
        )
    df = pd.DataFrame(rows)
    return df.sort_values("Energy Used (Wh)", ascending=False).reset_index(drop=True)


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
                "Solar Mode": summary.solar_mode,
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
