"""Pure data transformation helpers for the Stage 2 interactive dashboard."""

from __future__ import annotations

import dataclasses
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


def apply_bus_overrides(
    spacecraft_cfg: SpacecraftConfig,
    *,
    max_solar_power_w: float | None = None,
    battery_capacity_wh: float | None = None,
    min_soc_pct: float | None = None,
    component_watt_overrides: dict[tuple[str, str], float] | None = None,
) -> SpacecraftConfig:
    """Return a validated copy of SpacecraftConfig with interactive UI overrides applied."""
    sa = spacecraft_cfg.solar_array
    if max_solar_power_w is not None:
        sa = dataclasses.replace(sa, max_power_w=float(max_solar_power_w))

    bat = spacecraft_cfg.battery
    bat_updates: dict[str, Any] = {}
    if battery_capacity_wh is not None:
        bat_updates["capacity_wh"] = float(battery_capacity_wh)
    if min_soc_pct is not None:
        bat_updates["min_soc_pct"] = float(min_soc_pct)
    if bat_updates:
        bat = dataclasses.replace(bat, **bat_updates)

    comps = dict(spacecraft_cfg.components)
    if component_watt_overrides:
        for (comp_name, mode_name), watts in component_watt_overrides.items():
            if comp_name in comps and mode_name in comps[comp_name].modes:
                old_comp = comps[comp_name]
                new_modes = dict(old_comp.modes)
                new_modes[mode_name] = max(0.0, float(watts))
                comps[comp_name] = ComponentSpec(
                    name=old_comp.name,
                    modes=new_modes,
                    default_mode=old_comp.default_mode,
                    eclipse_mode=old_comp.eclipse_mode,
                    notes=old_comp.notes,
                )

    updated = dataclasses.replace(
        spacecraft_cfg,
        solar_array=sa,
        battery=bat,
        components=comps,
    )
    updated.validate()
    return updated


def events_to_dataframe(events: list[ScheduledEvent]) -> pd.DataFrame:
    """Convert ScheduledEvent list into an editable DataFrame for st.data_editor."""
    rows = []
    for ev in events:
        if isinstance(ev.orbit, list):
            orbit_str = ",".join(str(x) for x in ev.orbit)
        else:
            orbit_str = str(ev.orbit)
        rows.append(
            {
                "orbit": orbit_str,
                "start_min": round(ev.start_sec / 60.0, 2),
                "duration_min": round(ev.duration_sec / 60.0, 2),
                "activity": ev.activity,
                "label": ev.label or ev.activity,
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=["orbit", "start_min", "duration_min", "activity", "label"]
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
        return [int(part.strip()) for part in text.split(",") if part.strip()]
    try:
        return int(float(text))
    except ValueError:
        return "all"


def dataframe_to_events(
    df: pd.DataFrame,
    base_events: list[ScheduledEvent] | None = None,
) -> list[ScheduledEvent]:
    """Convert edited DataFrame rows back into ScheduledEvent instances.

    When ``base_events`` is provided, optional per-event overrides (pointing,
    boresight, off_sun_deg, solar_fraction, target_lon_deg, target_lat_deg,
    component_modes) are preserved across edits and exports.
    """
    events: list[ScheduledEvent] = []
    if df is None or df.empty:
        return events

    used_base: set[int] = set()

    def _find_matching_base(
        row_pos: int,
        orbit_val: str | int | list[int],
        act_str: str,
        label_str: str,
    ) -> ScheduledEvent | None:
        if not base_events:
            return None
        # 1. Exact positional match with matching activity
        if row_pos < len(base_events) and row_pos not in used_base:
            cand = base_events[row_pos]
            if cand.activity == act_str:
                used_base.add(row_pos)
                return cand
        # 2. Match by (orbit, activity, label) in case rows were inserted/deleted
        for b_idx, cand in enumerate(base_events):
            if b_idx in used_base:
                continue
            if (
                cand.activity == act_str
                and (cand.label or cand.activity) == label_str
                and cand.orbit == orbit_val
            ):
                used_base.add(b_idx)
                return cand
        return None

    for row_pos, (_, row) in enumerate(df.iterrows()):
        act = row.get("activity")
        if act is None or (isinstance(act, float) and np.isnan(act)) or not str(act).strip():
            continue
        start_min = row.get("start_min", 0.0)
        dur_min = row.get("duration_min", 1.0)
        if pd.isna(start_min) or pd.isna(dur_min):
            continue
        dur_sec = float(dur_min) * 60.0
        if dur_sec <= 0:
            continue
        start_sec = max(0.0, float(start_min) * 60.0)
        act_str = str(act).strip()
        label_raw = row.get("label")
        label = (
            str(label_raw).strip()
            if label_raw is not None and not pd.isna(label_raw)
            else act_str
        ) or act_str
        orbit_val = _parse_orbit_field(row.get("orbit", "all"))
        matched = _find_matching_base(row_pos, orbit_val, act_str, label)

        events.append(
            ScheduledEvent(
                activity=act_str,
                start_sec=start_sec,
                duration_sec=dur_sec,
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
        )
    return events


def components_to_dataframe(spacecraft_cfg: SpacecraftConfig) -> pd.DataFrame:
    """Represent component power modes as a tidy editable table."""
    rows = []
    for comp_name, comp in spacecraft_cfg.components.items():
        for mode_name, watts in comp.modes.items():
            rows.append(
                {
                    "component": comp_name,
                    "mode": mode_name,
                    "watts": float(watts),
                    "is_default": mode_name == comp.default_mode,
                    "notes": comp.notes,
                }
            )
    return pd.DataFrame(rows)


def dataframe_to_component_overrides(df: pd.DataFrame) -> dict[tuple[str, str], float]:
    overrides: dict[tuple[str, str], float] = {}
    if df is None or df.empty:
        return overrides
    for _, row in df.iterrows():
        comp = str(row["component"])
        mode = str(row["mode"])
        watts = float(row["watts"]) if not pd.isna(row["watts"]) else 0.0
        overrides[(comp, mode)] = max(0.0, watts)
    return overrides


def build_updated_scenario(
    base_scenario: ScenarioConfig,
    *,
    altitude_km: float,
    num_orbits: float,
    start_at: str,
    time_step_sec: float,
    initial_soc_pct: float,
    solar_mode: str,
    auto_eclipse_heaters: bool,
    events: list[ScheduledEvent],
    inclination_deg: float | None = None,
    raan_deg: float | None = None,
    halt_on_breach: bool | None = None,
    auto_slew: bool | None = None,
    auto_slew_duration_sec: float | None = None,
    name: str | None = None,
) -> ScenarioConfig:
    new_orbit = OrbitSpec(
        altitude_km=float(altitude_km),
        inclination_deg=float(inclination_deg)
        if inclination_deg is not None
        else base_scenario.orbit.inclination_deg,
        raan_deg=float(raan_deg) if raan_deg is not None else base_scenario.orbit.raan_deg,
        num_orbits=float(num_orbits),
        start_at=str(start_at),
        initial_true_anomaly_deg=base_scenario.orbit.initial_true_anomaly_deg,
        time_step_sec=float(time_step_sec),
    )
    return dataclasses.replace(
        base_scenario,
        name=name if name is not None else base_scenario.name,
        orbit=new_orbit,
        initial_soc_pct=float(initial_soc_pct),
        solar_mode=str(solar_mode),
        auto_eclipse_heaters=bool(auto_eclipse_heaters),
        halt_on_breach=bool(halt_on_breach)
        if halt_on_breach is not None
        else base_scenario.halt_on_breach,
        auto_slew=bool(auto_slew) if auto_slew is not None else base_scenario.auto_slew,
        auto_slew_duration_sec=float(auto_slew_duration_sec)
        if auto_slew_duration_sec is not None
        else base_scenario.auto_slew_duration_sec,
        events=events,
    )


def scenario_to_yaml_string(scenario_cfg: ScenarioConfig) -> str:
    """Serialize a ScenarioConfig to clean YAML so users can save custom dashboard scenarios."""
    payload: dict[str, Any] = {
        "name": scenario_cfg.name,
        "description": scenario_cfg.description or "Custom scenario exported from interactive dashboard.",
        "orbit": {
            "altitude_km": scenario_cfg.orbit.altitude_km,
            "inclination_deg": scenario_cfg.orbit.inclination_deg,
            "raan_deg": scenario_cfg.orbit.raan_deg,
            "num_orbits": scenario_cfg.orbit.num_orbits,
            "start_at": scenario_cfg.orbit.start_at,
            "time_step_sec": scenario_cfg.orbit.time_step_sec,
        },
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
    serialized_events: list[dict[str, Any]] = []
    for ev in scenario_cfg.events:
        ev_dict: dict[str, Any] = {
            "orbit": ev.orbit,
            "start_min": round(ev.start_sec / 60.0, 3),
            "duration_min": round(ev.duration_sec / 60.0, 3),
            "activity": ev.activity,
            "label": ev.label or ev.activity,
        }
        if ev.pointing is not None:
            ev_dict["pointing"] = ev.pointing
        if ev.boresight is not None:
            ev_dict["boresight"] = ev.boresight
        if ev.off_sun_deg is not None:
            ev_dict["off_sun_deg"] = ev.off_sun_deg
        if ev.solar_fraction is not None:
            ev_dict["solar_fraction"] = ev.solar_fraction
        if ev.target_lon_deg is not None:
            ev_dict["target_lon_deg"] = ev.target_lon_deg
            ev_dict["target_lat_deg"] = ev.target_lat_deg
        elif ev.target_lat_deg != 0.0:
            ev_dict["target_lat_deg"] = ev.target_lat_deg
        if ev.component_modes:
            ev_dict["component_modes"] = dict(ev.component_modes)
        serialized_events.append(ev_dict)
    payload["events"] = serialized_events
    return yaml.safe_dump(payload, sort_keys=False)


def component_energy_breakdown_df(res: SimulationResult) -> pd.DataFrame:
    """Compute energy (Wh), time-weighted average draw (W), peak draw (W), and load share (%) per component."""
    if len(res.time_sec) > 1:
        dt = np.diff(res.time_sec)
        total_sec = max(1e-9, float(res.time_sec[-1] - res.time_sec[0]))
    else:
        dt = np.array([1.0])
        total_sec = 1.0

    total_wh = max(1e-9, res.summary.total_energy_consumed_wh)
    rows = []
    for comp_name, watts in res.component_power_w.items():
        if len(watts) > 1:
            wh = float(np.sum(watts[1:] * dt) / 3600.0)
            avg_w = wh * 3600.0 / total_sec
        else:
            wh = 0.0
            avg_w = float(watts[0]) if len(watts) else 0.0
        rows.append(
            {
                "Component": comp_name.replace("_", " ").title(),
                "Energy Used (Wh)": round(wh, 2),
                "Avg Power (W)": round(avg_w, 2),
                "Peak Power (W)": round(float(np.max(watts)), 1),
                "Share of Total Load (%)": round(100.0 * wh / total_wh, 1),
            }
        )
    df = pd.DataFrame(rows)
    return df.sort_values("Energy Used (Wh)", ascending=False).reset_index(drop=True)


def comparison_summary_df(named_runs: list[tuple[str, SimulationResult]]) -> pd.DataFrame:
    """Build a structured side-by-side comparison DataFrame across pinned runs."""
    rows = []
    for label, res in named_runs:
        s = res.summary
        rows.append(
            {
                "Run": label,
                "Status": "HEALTHY" if s.healthy else "DEAD (<Limit)",
                "Power Positive": "Yes" if s.power_positive else "No",
                "Alt (km)": round(s.altitude_km, 0),
                "Incl (°)": round(res.scenario.orbit.inclination_deg, 1),
                "Orbits": s.num_orbits,
                "Solar Mode": s.solar_mode,
                "Array (W)": round(res.spacecraft.solar_array.max_power_w, 0),
                "Battery (Wh)": round(res.spacecraft.battery.capacity_wh, 0),
                "Init SoC (%)": round(s.initial_soc_pct, 1),
                "Min SoC (%)": round(s.min_soc_pct, 2),
                "Final SoC (%)": round(s.final_soc_pct, 2),
                "Solar Gen (Wh)": round(s.total_energy_generated_wh, 1),
                "Load Used (Wh)": round(s.total_energy_consumed_wh, 1),
                "Net Margin (Wh/orb)": round(s.net_energy_generated_minus_load_wh / s.num_orbits, 2),
                "Breach Time (min)": round(s.first_breach_time_min, 1)
                if s.first_breach_time_min is not None
                else None,
            }
        )
    return pd.DataFrame(rows)
