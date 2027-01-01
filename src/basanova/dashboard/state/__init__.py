"""Shared Streamlit session-state subpackage, widget keys, DTOs, and config assembly."""

from __future__ import annotations

import dataclasses
from pathlib import Path

from ...dashboard_helpers import (
    BusOverrides,
    ScenarioUpdate,
    apply_bus_overrides,
    build_updated_scenario,
    dataframe_to_events,
    reconcile_activities_against_components,
    reconcile_scenario_component_refs,
)
from ...models import ScenarioConfig, SpacecraftConfig
from ..cache import (
    PRESET_ORDER,
    cached_capacity_sweep_figure,
    cached_comparison_figure,
    cached_load_scenario,
    cached_load_spacecraft,
    cached_pass_capacity_sweep,
    cached_realtime_viz_html,
    cached_run_simulation,
    cached_telemetry_figure,
    cached_verify,
    discover_presets,
)
from .activities import ACTIVITY_STATE, ActivitySpecState
from .components import COMPONENT_STATE, ComponentSpecState
from .dtos import BusSizingSettings, MissionConfig, OrbitSettings, OrbitSummaryInfo
from .keys import (
    DEFAULT_COMPONENT_MODE_OPTION,
    DEFAULT_SLIDER_BOUNDS,
    MAX_PIN_LABEL_CHARS,
    MAX_PINNED_RUNS,
    ORBIT_TYPE_PRESETS,
    StateKeys,
    detect_orbit_type,
)
from .mission import DASHBOARD_STATE, DashboardState

__all__ = [
    "ACTIVITY_STATE",
    "COMPONENT_STATE",
    "DASHBOARD_STATE",
    "DEFAULT_COMPONENT_MODE_OPTION",
    "DEFAULT_SLIDER_BOUNDS",
    "MAX_PIN_LABEL_CHARS",
    "MAX_PINNED_RUNS",
    "ORBIT_TYPE_PRESETS",
    "PRESET_ORDER",
    "ActivitySpecState",
    "BusSizingSettings",
    "ComponentSpecState",
    "DashboardState",
    "MissionConfig",
    "OrbitSettings",
    "OrbitSummaryInfo",
    "StateKeys",
    "assemble_active_configs",
    "cached_capacity_sweep_figure",
    "cached_comparison_figure",
    "cached_load_scenario",
    "cached_load_spacecraft",
    "cached_pass_capacity_sweep",
    "cached_realtime_viz_html",
    "cached_run_simulation",
    "cached_telemetry_figure",
    "cached_verify",
    "detect_orbit_type",
    "discover_presets",
    "init_session_state",
    "load_preset_into_state",
    "reset_components_to_yaml",
]


def load_preset_into_state(preset_key: str, path: Path, base_spacecraft: SpacecraftConfig) -> None:
    """Populate Streamlit session_state from a selected scenario YAML file."""
    DASHBOARD_STATE.load_preset(preset_key, path, base_spacecraft)


def init_session_state(base_spacecraft: SpacecraftConfig, presets: dict[str, Path]) -> None:
    """Initialize required Streamlit session_state entries on first render."""
    DASHBOARD_STATE.init_if_needed(base_spacecraft, presets)


def reset_components_to_yaml(base_spacecraft: SpacecraftConfig) -> None:
    """Reset Section 3 components to YAML defaults and reconcile active Section 4 activities."""
    COMPONENT_STATE.reset_core(base_spacecraft)
    if ACTIVITY_STATE.is_customized:
        reconciled, warnings = reconcile_activities_against_components(
            ACTIVITY_STATE.active_activities(base_spacecraft),
            base_spacecraft.components,
        )
        ACTIVITY_STATE.sync_after_component_edit(reconciled)
        if warnings:
            COMPONENT_STATE.set_warnings(warnings)
    else:
        ACTIVITY_STATE.sync_after_component_edit(base_spacecraft.activities)


def assemble_active_configs(
    base_spacecraft: SpacecraftConfig,
    cfg: MissionConfig,
) -> tuple[SpacecraftConfig, ScenarioConfig]:
    """Assemble validated active spacecraft and scenario configs from dashboard state."""
    base_scenario = DASHBOARD_STATE.base_scenario
    resolution = COMPONENT_STATE.resolution
    active_activities = ACTIVITY_STATE.active_activities(base_spacecraft)
    active_spacecraft = apply_bus_overrides(
        base_spacecraft,
        BusOverrides(
            max_solar_power_w=cfg.bus.max_solar_w,
            battery_capacity_wh=cfg.bus.battery_wh,
            min_soc_pct=cfg.bus.min_soc_limit,
            components_override=resolution.components if resolution is not None else None,
            activities_override=active_activities,
        ),
    )
    active_events = dataframe_to_events(
        DASHBOARD_STATE.events_df,
        base_events=base_scenario.events,
    )
    active_scenario = build_updated_scenario(
        base_scenario,
        ScenarioUpdate(
            orbit=cfg.orbit.to_orbit_spec(
                start_at=base_scenario.orbit.start_at,
                initial_true_anomaly_deg=base_scenario.orbit.initial_true_anomaly_deg,
                time_step_sec=base_scenario.orbit.time_step_sec,
            ),
            initial_soc_pct=cfg.bus.initial_soc,
            auto_eclipse_heaters=base_scenario.auto_eclipse_heaters,
            events=active_events,
        ),
    )
    active_default_activity = ACTIVITY_STATE.resolve_default_activity(base_scenario.default_activity)
    if active_default_activity != active_scenario.default_activity:
        active_scenario = dataclasses.replace(
            active_scenario,
            default_activity=active_default_activity,
        )
    if resolution is not None:
        active_scenario, _ = reconcile_scenario_component_refs(active_scenario, resolution)
    return active_spacecraft, active_scenario
