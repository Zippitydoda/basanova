"""Pure-Python helpers for config caching, bus/scenario overrides, YAML export, and run summaries."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from typing import Any

import pandas as pd
import yaml

from ..models import (
    ActivityTemplate,
    ComponentSpec,
    OrbitSpec,
    ScenarioConfig,
    ScheduledEvent,
    SpacecraftConfig,
)
from ..results import SimulationResult


@dataclass(frozen=True)
class BusOverrides:
    """Bundled solar, battery, component, and activity overrides for a SpacecraftConfig."""

    max_solar_power_w: float | None = None
    battery_capacity_wh: float | None = None
    min_soc_pct: float | None = None
    component_watt_overrides: dict[tuple[str, str], float] | None = None
    components_override: dict[str, ComponentSpec] | None = None
    activities_override: dict[str, ActivityTemplate] | None = None


@dataclass(frozen=True)
class ScenarioUpdate:
    """Bundled orbit, initial SoC, and schedule edits applied to a ScenarioConfig."""

    orbit: OrbitSpec
    initial_soc_pct: float
    auto_eclipse_heaters: bool
    events: list[ScheduledEvent]
    name: str | None = None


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


def apply_bus_overrides(
    spacecraft_cfg: SpacecraftConfig,
    overrides: BusOverrides,
) -> SpacecraftConfig:
    """Return a validated copy of SpacecraftConfig with interactive UI overrides applied."""
    solar_array = spacecraft_cfg.solar_array
    if overrides.max_solar_power_w is not None:
        solar_array = dataclasses.replace(solar_array, max_power_w=float(overrides.max_solar_power_w))

    battery = spacecraft_cfg.battery
    battery_updates: dict[str, Any] = {}
    if overrides.battery_capacity_wh is not None:
        battery_updates["capacity_wh"] = float(overrides.battery_capacity_wh)
    if overrides.min_soc_pct is not None:
        battery_updates["min_soc_pct"] = float(overrides.min_soc_pct)
    if battery_updates:
        battery = dataclasses.replace(battery, **battery_updates)

    base_components = (
        dict(overrides.components_override)
        if overrides.components_override is not None
        else dict(spacecraft_cfg.components)
    )
    components = _apply_component_watt_overrides(base_components, overrides.component_watt_overrides)
    activities = (
        dict(overrides.activities_override)
        if overrides.activities_override is not None
        else dict(spacecraft_cfg.activities)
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
