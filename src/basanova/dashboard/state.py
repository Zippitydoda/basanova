"""Shared Streamlit session state, widget keys, and configuration DTOs."""

from __future__ import annotations

from dataclasses import dataclass
import dataclasses
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from ..capacity import CapacitySweepResult
from ..dashboard_helpers import (
    BusOverrides,
    ComponentTableResolution,
    ScenarioUpdate,
    apply_bus_overrides,
    build_updated_scenario,
    components_to_dataframe,
    dataframe_to_events,
    events_to_dataframe,
    reconcile_activities_against_components,
    reconcile_scenario_component_refs,
    reconcile_schedule_df_for_activity_change,
)
from ..models import ActivityTemplate, ComponentSpec, OrbitSpec, ScenarioConfig, SpacecraftConfig
from ..results import SimulationResult
from .cache import (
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
    "OrbitSidebarSettings",
    "OrbitSummaryInfo",
    "SidebarConfig",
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
]

MAX_PINNED_RUNS = 12
MAX_PIN_LABEL_CHARS = 120
DEFAULT_COMPONENT_MODE_OPTION = ""

ORBIT_TYPE_PRESETS: dict[str, tuple[float, float]] = {
    "equatorial": (0.0, 0.0),
    "iss": (51.6, 0.0),
    "polar_noon": (90.0, 0.0),
    "sso_dawn_dusk": (97.4, 90.0),
}


@dataclass(frozen=True)
class OrbitSidebarSettings:
    """Orbit parameters selected in the dashboard."""

    altitude_km: float
    inclination_deg: float
    raan_deg: float
    num_orbits: float

    def to_orbit_spec(
        self,
        *,
        start_at: str = "dawn",
        initial_true_anomaly_deg: float = 0.0,
        time_step_sec: float = 5.0,
    ) -> OrbitSpec:
        """Convert dashboard orbit settings into an immutable OrbitSpec."""
        return OrbitSpec(
            altitude_km=self.altitude_km,
            inclination_deg=self.inclination_deg,
            raan_deg=self.raan_deg,
            num_orbits=self.num_orbits,
            start_at=start_at,
            initial_true_anomaly_deg=initial_true_anomaly_deg,
            time_step_sec=time_step_sec,
        )


@dataclass(frozen=True)
class BusSizingSettings:
    """Solar array and battery sizing parameters selected in the dashboard."""

    max_solar_w: float
    battery_wh: float
    initial_soc: float
    min_soc_limit: float


@dataclass(frozen=True)
class SidebarConfig:
    """Grouped dashboard selections for the active simulation."""

    selected_preset: str
    orbit: OrbitSidebarSettings
    bus: BusSizingSettings


@dataclass(frozen=True)
class OrbitSummaryInfo:
    """Derived orbital period and sunlight/eclipse durations in minutes."""

    period_min: float
    sun_min: float
    ecl_min: float


def detect_orbit_type(inclination_deg: float, raan_deg: float) -> str:
    """Return matching orbit plane preset key for ``(inclination_deg, raan_deg)`` or ``'custom'``."""
    for preset_key, (preset_inc, preset_raan) in ORBIT_TYPE_PRESETS.items():
        if abs(inclination_deg - preset_inc) < 1e-3 and abs(raan_deg - preset_raan) < 1e-3:
            return preset_key
    return "custom"


class StateKeys:  # pylint: disable=too-few-public-methods
    """Canonical Streamlit session-state and widget keys for the dashboard."""

    ACTIVE_PRESET = "active_preset"
    PRESET_SELECTOR = "preset_selector"
    BASE_SCENARIO = "base_scenario"
    ALTITUDE_KM = "altitude_km"
    INCLINATION_DEG = "inclination_deg"
    RAAN_DEG = "raan_deg"
    LAST_ORBIT_ANGLES = "last_orbit_angles"
    ORBIT_TYPE = "orbit_type"
    NUM_ORBITS = "num_orbits"
    INITIAL_SOC = "initial_soc"
    MAX_SOLAR_W = "max_solar_w"
    BATTERY_WH = "battery_wh"
    MIN_SOC_LIMIT = "min_soc_limit"
    PRESET_BOUNDS = "preset_bounds"
    EVENTS_DF = "events_df"
    SCHEDULE_ERROR = "schedule_error"
    CLEAR_SCHEDULE_EDITOR = "clear_schedule_editor"
    SCHEDULE_EDITOR_VERSION = "schedule_editor_version"
    COMP_DF = "comp_df"
    COMPONENT_RESOLUTION = "component_resolution"
    COMPONENT_ERROR = "component_error"
    COMPONENT_WARNINGS = "component_warnings"
    CLEAR_COMPONENT_EDITOR = "clear_component_editor"
    COMPONENT_EDITOR_VERSION = "component_editor_version"
    ACTIVE_ACTIVITIES = "active_activities"
    ACTIVITY_ERROR = "activity_error"
    ACTIVITY_WARNINGS = "activity_warnings"
    ACTIVITY_SELECTOR = "activity_selector"
    PENDING_ACTIVITY_SELECTOR = "pending_activity_selector"
    ACTIVITY_EDITOR_SYNC_KEY = "activity_editor_sync_key"
    ACTIVITY_VERSION = "activity_version"
    ACTIVITY_DEFAULT_RENAMES = "activity_default_renames"
    ACTIVITY_SUMMARY_DF = "activity_summary_df"
    ACTIVITY_FORM = "activity_definitions_form"
    ACTIVITY_NAME = "activity_name"
    ACTIVITY_POINTING = "activity_pointing"
    ACTIVITY_BORESIGHT = "activity_boresight"
    ACTIVITY_OFF_SUN_DEG = "activity_off_sun_deg"
    ACTIVITY_DESCRIPTION = "activity_description"
    ACTIVITY_COMP_MODE_PREFIX = "activity_comp_mode_"
    ADD_ACT_NAME = "add_act_name"
    ADD_ACT_DESCRIPTION = "add_act_description"
    ADD_ACT_POINTING = "add_act_pointing"
    ADD_ACT_BORESIGHT = "add_act_boresight"
    ADD_ACT_OFF_SUN_DEG = "add_act_off_sun_deg"
    ADD_ACT_COMP_MODE_PREFIX = "add_act_comp_mode_"
    ADD_ACT_SUBMIT_BTN = "add_act_submit_btn"
    DELETE_ACTIVITY_BTN = "delete_activity_btn"
    RESET_ACTIVITIES_BTN = "reset_activities_btn"
    PINNED_RUNS = "pinned_runs"
    COMPARE_DISPLAYED_RUNS = "compare_displayed_runs"
    PIN_LABEL_SOURCE = "pin_label_source"
    PIN_RUN_LABEL = "pin_run_label"
    CAPACITY_SWEEP_KEY = "capacity_sweep_key"
    CAPACITY_SWEEP_RESULT = "capacity_sweep_result"
    ACTIVE_VISUAL_VIEW = "active_visual_view"
    ANALYSIS_VERIFY_EXP = "analysis_verify_exp"
    ANALYSIS_VIEW = "analysis_view"
    SCHEDULE_EDITOR = "schedule_editor"
    ADD_EVENT_ORBIT = "add_event_orbit"
    ADD_EVENT_START_MIN = "add_event_start_min"
    ADD_EVENT_DURATION_MIN = "add_event_duration_min"
    ADD_EVENT_ACTIVITY = "add_event_activity"
    ADD_EVENT_COLOR = "add_event_color"
    ADD_EVENT_LABEL = "add_event_label"
    ADD_EVENT_SUBMIT_BTN = "add_event_submit_btn"
    DELETE_EVENT_BTN = "delete_event_btn"
    DEL_EVENT_INDICES = "del_event_indices"
    DEL_EVENT_SUBMIT_BTN = "del_event_submit_btn"
    COMPONENT_EDITOR = "component_editor"
    DELETE_COMPONENT_BTN = "delete_component_btn"
    DEL_COMP_ACTION = "del_comp_action"
    DEL_COMP_NAME = "del_comp_name"
    DEL_MODE_COMPONENT = "del_mode_component"
    DEL_MODE_NAME = "del_mode_name"
    DEL_COMP_SUBMIT_BTN = "del_comp_submit_btn"
    ADD_COMP_ACTION = "add_comp_action"
    ADD_COMP_NAME = "add_comp_name"
    ADD_COMP_NOTES = "add_comp_notes"
    ADD_COMP_MODES_EDITOR = "add_comp_modes_editor"
    ADD_MODE_COMPONENT = "add_mode_component"
    ADD_MODE_NAME = "add_mode_name"
    ADD_MODE_WATTS = "add_mode_watts"
    ADD_MODE_IS_DEFAULT = "add_mode_is_default"
    ADD_MODE_IS_ECLIPSE = "add_mode_is_eclipse"
    ADD_COMP_SUBMIT_BTN = "add_comp_submit_btn"
    RESET_PRESET_BTN = "reset_preset_btn"
    RESET_COMPONENTS_BTN = "reset_components_btn"
    DOWNLOAD_SPACECRAFT_YAML_BTN = "download_spacecraft_yaml_btn"
    ERROR_RESET_PRESET_BTN = "error_reset_preset_btn"
    PRESET_LOAD_ERROR = "preset_load_error"
    TOAST_NOTICES = "toast_notices"
    QUIET_ORBIT_BTN = "quiet_orbit_btn"
    SAVE_RUN_BTN = "save_run_btn"
    REVERT_SCHEDULE_BTN = "revert_schedule_btn"
    CLEAR_PINNED_RUNS_BTN = "clear_pinned_runs_btn"
    CAP_IMAGING_MIN = "cap_imaging_min"
    CAP_PROCESSING_MIN = "cap_processing_min"
    CAP_DOWNLINK_MIN = "cap_downlink_min"
    CAP_MAX_PASSES = "cap_max_passes"
    VERIFY_LOAD_W = "verify_load_w"
    VERIFY_INIT_SOC = "verify_init_soc"
    COMPONENT_FORM = "component_spec_form"
    SCHEDULE_FORM = "mission_schedule_form"
    CAPACITY_FORM = "capacity_sweep_form"
    TELEMETRY_CHART = "telemetry_chart"
    COMPARE_SUMMARY_DF = "compare_summary_df"
    COMPARE_CHART = "compare_chart"
    CAPACITY_SWEEP_DF = "capacity_sweep_df"
    CAPACITY_SWEEP_CHART = "capacity_sweep_chart"
    VERIFY_DF = "verify_df"
    VERIFY_CHART = "verify_chart"


DEFAULT_SLIDER_BOUNDS: dict[str, tuple[float, float]] = {
    StateKeys.MAX_SOLAR_W: (50.0, 600.0),
    StateKeys.BATTERY_WH: (100.0, 1500.0),
    StateKeys.INITIAL_SOC: (0.0, 100.0),
    StateKeys.MIN_SOC_LIMIT: (0.0, 95.0),
    StateKeys.ALTITUDE_KM: (200.0, 2000.0),
    StateKeys.NUM_ORBITS: (1.0, 12.0),
    StateKeys.INCLINATION_DEG: (0.0, 180.0),
    StateKeys.RAAN_DEG: (0.0, 360.0),
}


class DashboardState:  # pylint: disable=too-many-public-methods
    """Typed facade encapsulating all Streamlit session_state reads and mutations."""

    @property
    def active_preset(self) -> str:
        """Return currently loaded starter preset key."""
        return str(st.session_state[StateKeys.ACTIVE_PRESET])

    @property
    def base_scenario(self) -> ScenarioConfig:
        """Return the base ScenarioConfig backing editor overrides."""
        scenario: ScenarioConfig = st.session_state[StateKeys.BASE_SCENARIO]
        return scenario

    @property
    def events_df(self) -> pd.DataFrame:
        """Return editable scheduled-events DataFrame."""
        df: pd.DataFrame = st.session_state[StateKeys.EVENTS_DF]
        return df

    @property
    def comp_df(self) -> pd.DataFrame:
        """Return editable component-specification DataFrame."""
        df: pd.DataFrame = st.session_state[StateKeys.COMP_DF]
        return df

    @property
    def pinned_runs(self) -> list[tuple[str, SimulationResult]]:
        """Return list of saved ``(label, SimulationResult)`` comparison runs."""
        runs: list[tuple[str, SimulationResult]] = st.session_state[StateKeys.PINNED_RUNS]
        return runs

    def init_if_needed(self, base_spacecraft: SpacecraftConfig, presets: dict[str, Path]) -> None:
        """Initialize required session_state entries on first render."""
        st.session_state.setdefault(StateKeys.PINNED_RUNS, [])
        if StateKeys.ACTIVE_PRESET in st.session_state:
            return
        if not presets:
            raise OSError("No scenario YAML files found in configs/scenarios/.")

        first_error: tuple[str, Exception] | None = None
        for preset_key, preset_path in presets.items():
            try:
                self.load_preset(preset_key, preset_path, base_spacecraft)
                if first_error is not None:
                    st.session_state[StateKeys.PRESET_LOAD_ERROR] = first_error[0]
                return
            except (ValueError, OSError) as exc:
                if first_error is None:
                    first_error = (f"Could not load scenario '{preset_path.name}': {exc}", exc)
        assert first_error is not None
        raise first_error[1]

    def pop_preset_error(self) -> str | None:
        """Return and clear any pending preset-load error message."""
        err: str | None = st.session_state.pop(StateKeys.PRESET_LOAD_ERROR, None)
        return err

    def push_notice(self, message: str) -> None:
        """Queue a confirmation toast message that survives ``st.rerun()``."""
        notices: list[str] = list(st.session_state.get(StateKeys.TOAST_NOTICES, []))
        notices.append(message)
        st.session_state[StateKeys.TOAST_NOTICES] = notices

    def pop_notices(self) -> list[str]:
        """Return and clear any queued confirmation toast messages."""
        notices: list[str] = st.session_state.pop(StateKeys.TOAST_NOTICES, [])
        return notices

    def load_preset(self, preset_key: str, path: Path, base_spacecraft: SpacecraftConfig) -> None:
        """Populate session_state from a selected scenario YAML file."""
        scenario = cached_load_scenario(str(path))
        inc_deg = float(scenario.orbit.inclination_deg)
        raan_deg = float(scenario.orbit.raan_deg) % 360.0
        if abs(raan_deg - 360.0) < 1e-9:
            raan_deg = 0.0
        st.session_state[StateKeys.ACTIVE_PRESET] = preset_key
        st.session_state[StateKeys.PRESET_SELECTOR] = preset_key
        st.session_state[StateKeys.BASE_SCENARIO] = scenario
        st.session_state[StateKeys.ALTITUDE_KM] = float(scenario.orbit.altitude_km)
        st.session_state[StateKeys.INCLINATION_DEG] = inc_deg
        st.session_state[StateKeys.RAAN_DEG] = raan_deg
        st.session_state[StateKeys.LAST_ORBIT_ANGLES] = (inc_deg, raan_deg)
        st.session_state[StateKeys.ORBIT_TYPE] = detect_orbit_type(inc_deg, raan_deg)
        st.session_state[StateKeys.NUM_ORBITS] = float(scenario.orbit.num_orbits)
        st.session_state[StateKeys.INITIAL_SOC] = (
            float(scenario.initial_soc_pct)
            if scenario.initial_soc_pct is not None
            else float(base_spacecraft.battery.default_initial_soc_pct)
        )
        st.session_state[StateKeys.MAX_SOLAR_W] = float(base_spacecraft.solar_array.max_power_w)
        st.session_state[StateKeys.BATTERY_WH] = float(base_spacecraft.battery.capacity_wh)
        st.session_state[StateKeys.MIN_SOC_LIMIT] = float(base_spacecraft.battery.min_soc_pct)
        st.session_state[StateKeys.PRESET_BOUNDS] = {
            key: (min(d_lo, float(st.session_state[key])), max(d_hi, float(st.session_state[key])))
            for key, (d_lo, d_hi) in DEFAULT_SLIDER_BOUNDS.items()
        }
        st.session_state[StateKeys.EVENTS_DF] = events_to_dataframe(scenario.events)
        st.session_state.pop(StateKeys.SCHEDULE_ERROR, None)
        st.session_state[StateKeys.CLEAR_SCHEDULE_EDITOR] = True
        if StateKeys.COMP_DF not in st.session_state:
            st.session_state[StateKeys.COMP_DF] = components_to_dataframe(base_spacecraft)
        st.session_state.pop(StateKeys.PRESET_LOAD_ERROR, None)

    def slider_bounds(self, key: str) -> tuple[float, float]:
        """Return ``(min_value, max_value)`` expanded to fit both preset and current session value."""
        preset_bounds: dict[str, tuple[float, float]] = st.session_state.get(StateKeys.PRESET_BOUNDS, {})
        lo, hi = preset_bounds.get(key, DEFAULT_SLIDER_BOUNDS[key])
        if key in st.session_state:
            cur = float(st.session_state[key])
            lo = min(lo, cur)
            hi = max(hi, cur)
        return float(lo), float(hi)

    def select_preset(
        self,
        base_spacecraft: SpacecraftConfig,
        presets: dict[str, Path],
        *,
        use_selector: bool = False,
    ) -> None:
        """Reload either the dropdown-selected preset or the currently active preset."""
        target = str(
            st.session_state[StateKeys.PRESET_SELECTOR] if use_selector else self.active_preset
        )
        if target in presets:
            try:
                self.load_preset(target, presets[target], base_spacecraft)
            except (ValueError, OSError) as exc:
                st.session_state[StateKeys.PRESET_LOAD_ERROR] = (
                    f"Could not load scenario '{presets[target].name}': {exc}"
                )
                if StateKeys.ACTIVE_PRESET in st.session_state:
                    st.session_state[StateKeys.PRESET_SELECTOR] = self.active_preset

    @property
    def schedule_error(self) -> str | None:
        """Return the current inline validation error for Section 5, if any."""
        err: str | None = st.session_state.get(StateKeys.SCHEDULE_ERROR)
        return err

    def set_schedule_error(self, message: str | None) -> None:
        """Record or clear the inline validation error for Section 5."""
        if message is None:
            st.session_state.pop(StateKeys.SCHEDULE_ERROR, None)
        else:
            st.session_state[StateKeys.SCHEDULE_ERROR] = message

    @property
    def schedule_editor_key(self) -> str:
        """Return the versioned widget key for Section 5's schedule data_editor."""
        version = int(st.session_state.get(StateKeys.SCHEDULE_EDITOR_VERSION, 0))
        return StateKeys.SCHEDULE_EDITOR if version == 0 else f"{StateKeys.SCHEDULE_EDITOR}_{version}"

    def prepare_schedule_editor(self) -> None:
        """Force a clean schedule data-editor remount if a programmatic update/reset occurred."""
        if st.session_state.pop(StateKeys.CLEAR_SCHEDULE_EDITOR, False):
            st.session_state.pop(self.schedule_editor_key, None)
            version = int(st.session_state.get(StateKeys.SCHEDULE_EDITOR_VERSION, 0)) + 1
            st.session_state[StateKeys.SCHEDULE_EDITOR_VERSION] = version

    def update_schedule(
        self,
        events_df: Any,
        comp_df: Any | None = None,
        *,
        rerun: bool = False,
    ) -> None:
        """Replace schedule (and optionally component) tables in session_state."""
        st.session_state[StateKeys.EVENTS_DF] = events_df
        st.session_state.pop(StateKeys.SCHEDULE_ERROR, None)
        st.session_state[StateKeys.CLEAR_SCHEDULE_EDITOR] = True
        if comp_df is not None:
            st.session_state[StateKeys.COMP_DF] = comp_df
        if rerun:
            st.rerun()

    def apply_orbit_preset(self) -> None:
        """Apply inclination and RAAN from the selected orbit plane preset."""
        choice = st.session_state[StateKeys.ORBIT_TYPE]
        if choice in ORBIT_TYPE_PRESETS:
            inc_deg, raan_deg = ORBIT_TYPE_PRESETS[choice]
            st.session_state[StateKeys.INCLINATION_DEG] = inc_deg
            st.session_state[StateKeys.RAAN_DEG] = raan_deg
            st.session_state[StateKeys.LAST_ORBIT_ANGLES] = (float(inc_deg), float(raan_deg))

    def sync_orbit_type_from_angles(self) -> None:
        """Switch orbit plane preset to matching preset or 'custom' when sliders move."""
        current_angles = (
            float(st.session_state[StateKeys.INCLINATION_DEG]),
            float(st.session_state[StateKeys.RAAN_DEG]),
        )
        last_angles = st.session_state.get(StateKeys.LAST_ORBIT_ANGLES)
        if last_angles is None:
            st.session_state[StateKeys.LAST_ORBIT_ANGLES] = current_angles
        elif (
            abs(current_angles[0] - last_angles[0]) > 1e-6
            or abs(current_angles[1] - last_angles[1]) > 1e-6
        ):
            st.session_state[StateKeys.LAST_ORBIT_ANGLES] = current_angles
            st.session_state[StateKeys.ORBIT_TYPE] = detect_orbit_type(current_angles[0], current_angles[1])

    def sync_default_pin_label(self, default_label: str) -> None:
        """Update auto-populated pin run label whenever active simulation settings change."""
        if st.session_state.get(StateKeys.PIN_LABEL_SOURCE) != default_label:
            st.session_state[StateKeys.PIN_LABEL_SOURCE] = default_label
            st.session_state[StateKeys.PIN_RUN_LABEL] = default_label

    def pin_run(self, run_label: str, default_label: str, result: SimulationResult) -> str | None:
        """Append ``result`` under a unique label unless at MAX_PINNED_RUNS; return final label or None."""
        if len(self.pinned_runs) >= MAX_PINNED_RUNS:
            return None
        existing_names = {label for label, _ in self.pinned_runs}
        base_label = run_label.strip()[:MAX_PIN_LABEL_CHARS] or default_label[:MAX_PIN_LABEL_CHARS]
        final_label = base_label
        suffix = 2
        while final_label in existing_names:
            final_label = f"{base_label} ({suffix})"
            suffix += 1
        self.pinned_runs.append((final_label, result))
        st.session_state.pop(StateKeys.COMPARE_DISPLAYED_RUNS, None)
        return final_label

    def clear_pinned_runs(self) -> None:
        """Clear all pinned comparison runs and displayed filter state."""
        st.session_state[StateKeys.PINNED_RUNS] = []
        st.session_state.pop(StateKeys.COMPARE_DISPLAYED_RUNS, None)

    def capacity_sweep_state(
        self,
        cache_key: str,
        result: CapacitySweepResult | None = None,
    ) -> CapacitySweepResult | None:
        """Invalidate stale capacity sweeps on key change and optionally store a new result."""
        if st.session_state.get(StateKeys.CAPACITY_SWEEP_KEY) != cache_key:
            st.session_state.pop(StateKeys.CAPACITY_SWEEP_RESULT, None)
        if result is not None:
            st.session_state[StateKeys.CAPACITY_SWEEP_RESULT] = result
            st.session_state[StateKeys.CAPACITY_SWEEP_KEY] = cache_key
        stored: CapacitySweepResult | None = st.session_state.get(StateKeys.CAPACITY_SWEEP_RESULT)
        return stored


class ComponentSpecState:
    """Typed facade encapsulating Section 3 component-spec session_state mutations."""

    @property
    def resolution(self) -> ComponentTableResolution | None:
        """Return the last valid resolved component specification, or None if using YAML defaults."""
        res: ComponentTableResolution | None = st.session_state.get(StateKeys.COMPONENT_RESOLUTION)
        return res

    def active_components(self, base_spacecraft: SpacecraftConfig) -> dict[str, ComponentSpec]:
        """Return active component specs (custom edits if present, else YAML defaults)."""
        res = self.resolution
        if res is not None:
            return dict(res.components)
        return dict(base_spacecraft.components)

    @property
    def error(self) -> str | None:
        """Return the current inline validation error for Section 3, if any."""
        err: str | None = st.session_state.get(StateKeys.COMPONENT_ERROR)
        return err

    @property
    def editor_key(self) -> str:
        """Return the versioned widget key for Section 3's component data_editor."""
        version = int(st.session_state.get(StateKeys.COMPONENT_EDITOR_VERSION, 0))
        return StateKeys.COMPONENT_EDITOR if version == 0 else f"{StateKeys.COMPONENT_EDITOR}_{version}"

    def prepare_editor(self) -> list[str]:
        """Force a clean component data-editor remount if requested and return any queued warnings."""
        if st.session_state.pop(StateKeys.CLEAR_COMPONENT_EDITOR, False):
            st.session_state.pop(self.editor_key, None)
            version = int(st.session_state.get(StateKeys.COMPONENT_EDITOR_VERSION, 0)) + 1
            st.session_state[StateKeys.COMPONENT_EDITOR_VERSION] = version
        warnings: list[str] = st.session_state.pop(StateKeys.COMPONENT_WARNINGS, [])
        return warnings

    def record_update(
        self,
        *,
        resolution: ComponentTableResolution | None = None,
        error: str | None = None,
    ) -> None:
        """Commit a validated component resolution or record an inline validation error."""
        if error is not None:
            st.session_state[StateKeys.COMPONENT_ERROR] = error
            return
        if resolution is not None:
            st.session_state[StateKeys.COMPONENT_RESOLUTION] = resolution
            st.session_state[StateKeys.COMP_DF] = resolution.normalized_df
            st.session_state.pop(StateKeys.COMPONENT_ERROR, None)
            st.session_state[StateKeys.CLEAR_COMPONENT_EDITOR] = True
            if resolution.warnings:
                st.session_state[StateKeys.COMPONENT_WARNINGS] = list(resolution.warnings)
            else:
                st.session_state.pop(StateKeys.COMPONENT_WARNINGS, None)

    def reset_to_yaml(self, base_spacecraft: SpacecraftConfig) -> None:
        """Reset component table, active resolution, and reconcile active activities against YAML."""
        st.session_state[StateKeys.COMP_DF] = components_to_dataframe(base_spacecraft)
        st.session_state.pop(StateKeys.COMPONENT_RESOLUTION, None)
        st.session_state.pop(StateKeys.COMPONENT_ERROR, None)
        st.session_state.pop(StateKeys.COMPONENT_WARNINGS, None)
        st.session_state[StateKeys.CLEAR_COMPONENT_EDITOR] = True
        DASHBOARD_STATE.push_notice("Components reset to YAML defaults.")

        if ACTIVITY_STATE.is_customized:
            reconciled, warnings = reconcile_activities_against_components(
                ACTIVITY_STATE.active_activities(base_spacecraft),
                base_spacecraft.components,
            )
            ACTIVITY_STATE.sync_after_component_edit(reconciled)
            if warnings:
                st.session_state[StateKeys.COMPONENT_WARNINGS] = list(warnings)
        else:
            ACTIVITY_STATE.sync_after_component_edit(base_spacecraft.activities)


class ActivitySpecState:
    """Typed facade encapsulating Section 4 activity-definitions session_state mutations."""

    def active_activities(self, base_spacecraft: SpacecraftConfig) -> dict[str, ActivityTemplate]:
        """Return active activity templates (custom edits if present, else reconciled or YAML defaults)."""
        stored: dict[str, ActivityTemplate] | None = st.session_state.get(StateKeys.ACTIVE_ACTIVITIES)
        if stored is not None:
            return dict(stored)
        res = COMPONENT_STATE.resolution
        if res is not None:
            return dict(res.activities)
        return dict(base_spacecraft.activities)

    @property
    def is_customized(self) -> bool:
        """Return True when Section 4 has user-customized activities stored in session state."""
        return StateKeys.ACTIVE_ACTIVITIES in st.session_state

    @property
    def error(self) -> str | None:
        """Return the current inline validation error for Section 4, if any."""
        err: str | None = st.session_state.get(StateKeys.ACTIVITY_ERROR)
        return err

    def pop_warnings(self) -> list[str]:
        """Return and clear any queued warning toasts for Section 4."""
        warnings: list[str] = st.session_state.pop(StateKeys.ACTIVITY_WARNINGS, [])
        return warnings

    def add_warnings(self, warnings: list[str]) -> None:
        """Queue warning toast messages for Section 4."""
        if not warnings:
            return
        existing: list[str] = list(st.session_state.get(StateKeys.ACTIVITY_WARNINGS, []))
        existing.extend(warnings)
        st.session_state[StateKeys.ACTIVITY_WARNINGS] = existing

    def resolve_default_activity(self, baseline_default: str) -> str:
        """Return the active default_activity name, tracking renames of ``baseline_default``."""
        renames: dict[str, str] = st.session_state.get(StateKeys.ACTIVITY_DEFAULT_RENAMES, {})
        return renames.get(baseline_default, baseline_default)

    def _bump_version(self) -> int:
        version = int(st.session_state.get(StateKeys.ACTIVITY_VERSION, 0)) + 1
        st.session_state[StateKeys.ACTIVITY_VERSION] = version
        return version

    def sync_after_component_edit(self, reconciled_activities: dict[str, ActivityTemplate]) -> None:
        """Keep Section 4 editor synced after Section 3 component edits, updating custom activities if present."""
        if self.is_customized:
            st.session_state[StateKeys.ACTIVE_ACTIVITIES] = dict(reconciled_activities)
        self._bump_version()

    def record_error(self, message: str) -> None:
        """Record an inline validation error for Section 4 while keeping last valid state."""
        st.session_state[StateKeys.ACTIVITY_ERROR] = message

    def clear_error(self) -> None:
        """Clear any inline validation error for Section 4."""
        st.session_state.pop(StateKeys.ACTIVITY_ERROR, None)

    def sync_selector(self, active_activities: dict[str, ActivityTemplate]) -> str:
        """Ensure ACTIVITY_SELECTOR holds a valid existing activity key and return it."""
        options = list(active_activities.keys())
        pending = st.session_state.pop(StateKeys.PENDING_ACTIVITY_SELECTOR, None)
        if pending in options:
            st.session_state[StateKeys.ACTIVITY_SELECTOR] = pending
        current = st.session_state.get(StateKeys.ACTIVITY_SELECTOR)
        if current not in options:
            current = options[0] if options else ""
            st.session_state[StateKeys.ACTIVITY_SELECTOR] = current
        return str(current)

    def sync_editor_fields(
        self,
        selected: str,
        active_activities: dict[str, ActivityTemplate],
        active_components: dict[str, ComponentSpec],
    ) -> None:
        """Populate form widget keys whenever selection or activity/component version changes."""
        version = int(st.session_state.get(StateKeys.ACTIVITY_VERSION, 0))
        sync_token = (selected, version)
        template = active_activities.get(selected)

        if st.session_state.get(StateKeys.ACTIVITY_EDITOR_SYNC_KEY) != sync_token:
            st.session_state[StateKeys.ACTIVITY_EDITOR_SYNC_KEY] = sync_token
            self._populate_editor_fields(template, active_components)
            return

        for comp_name, comp in active_components.items():
            key = f"{StateKeys.ACTIVITY_COMP_MODE_PREFIX}{comp_name}"
            cur = st.session_state.get(key)
            if cur is None or (cur != DEFAULT_COMPONENT_MODE_OPTION and cur not in comp.modes):
                st.session_state[key] = self._valid_mode_option(template, comp_name, comp)

    @staticmethod
    def _valid_mode_option(
        template: ActivityTemplate | None,
        comp_name: str,
        comp: ComponentSpec,
    ) -> str:
        if template is None:
            return DEFAULT_COMPONENT_MODE_OPTION
        mode_val = template.component_modes.get(comp_name, DEFAULT_COMPONENT_MODE_OPTION)
        if mode_val != DEFAULT_COMPONENT_MODE_OPTION and mode_val not in comp.modes:
            return DEFAULT_COMPONENT_MODE_OPTION
        return mode_val

    def _populate_editor_fields(
        self,
        template: ActivityTemplate | None,
        active_components: dict[str, ComponentSpec],
    ) -> None:
        if template is not None:
            st.session_state[StateKeys.ACTIVITY_NAME] = template.name
            st.session_state[StateKeys.ACTIVITY_POINTING] = template.pointing
            st.session_state[StateKeys.ACTIVITY_BORESIGHT] = template.boresight
            st.session_state[StateKeys.ACTIVITY_OFF_SUN_DEG] = float(template.off_sun_deg)
            st.session_state[StateKeys.ACTIVITY_DESCRIPTION] = template.description
        else:
            st.session_state[StateKeys.ACTIVITY_NAME] = ""
            st.session_state[StateKeys.ACTIVITY_POINTING] = "sun"
            st.session_state[StateKeys.ACTIVITY_BORESIGHT] = "panel"
            st.session_state[StateKeys.ACTIVITY_OFF_SUN_DEG] = 0.0
            st.session_state[StateKeys.ACTIVITY_DESCRIPTION] = ""
        for comp_name, comp in active_components.items():
            st.session_state[f"{StateKeys.ACTIVITY_COMP_MODE_PREFIX}{comp_name}"] = (
                self._valid_mode_option(template, comp_name, comp)
            )

    def record_save(
        self,
        updated_activities: dict[str, ActivityTemplate],
        *,
        original_name: str | None,
        saved_name: str,
        baseline_default_activity: str,
    ) -> None:
        """Commit a validated activity save/rename and update schedule rows and default tracking."""
        st.session_state[StateKeys.ACTIVE_ACTIVITIES] = dict(updated_activities)
        st.session_state.pop(StateKeys.ACTIVITY_ERROR, None)
        st.session_state[StateKeys.PENDING_ACTIVITY_SELECTOR] = saved_name

        if original_name is not None and original_name != saved_name:
            updated_df, _ = reconcile_schedule_df_for_activity_change(
                DASHBOARD_STATE.events_df,
                old_name=original_name,
                new_name=saved_name,
            )
            st.session_state[StateKeys.EVENTS_DF] = updated_df
            renames: dict[str, str] = dict(st.session_state.get(StateKeys.ACTIVITY_DEFAULT_RENAMES, {}))
            current_default = renames.get(baseline_default_activity, baseline_default_activity)
            if original_name == current_default:
                renames[baseline_default_activity] = saved_name
            for base_key, mapped_val in list(renames.items()):
                if mapped_val == original_name:
                    renames[base_key] = saved_name
            if renames:
                st.session_state[StateKeys.ACTIVITY_DEFAULT_RENAMES] = renames

        self._bump_version()

    def record_delete(
        self,
        updated_activities: dict[str, ActivityTemplate],
        *,
        deleted_name: str,
    ) -> None:
        """Commit an activity deletion, strip referencing schedule rows, and queue any warning."""
        st.session_state[StateKeys.ACTIVE_ACTIVITIES] = dict(updated_activities)
        st.session_state.pop(StateKeys.ACTIVITY_ERROR, None)
        first_remaining = next(iter(updated_activities.keys()), None)
        if first_remaining is not None:
            st.session_state[StateKeys.PENDING_ACTIVITY_SELECTOR] = first_remaining

        updated_df, removed_count = reconcile_schedule_df_for_activity_change(
            DASHBOARD_STATE.events_df,
            old_name=deleted_name,
            new_name=None,
        )
        st.session_state[StateKeys.EVENTS_DF] = updated_df
        if removed_count > 0:
            noun = "row" if removed_count == 1 else "rows"
            self.add_warnings(
                [
                    f"Removed {removed_count} scheduled {noun} referencing deleted activity '{deleted_name}'."
                ]
            )
        self._bump_version()

    def reset_to_yaml(self, base_spacecraft: SpacecraftConfig) -> None:
        """Reset activities to YAML defaults reconciled against current active Section 3 components."""
        active_components = COMPONENT_STATE.active_components(base_spacecraft)
        reconciled, warnings = reconcile_activities_against_components(
            base_spacecraft.activities,
            active_components,
        )
        if COMPONENT_STATE.resolution is None:
            st.session_state.pop(StateKeys.ACTIVE_ACTIVITIES, None)
        else:
            st.session_state[StateKeys.ACTIVE_ACTIVITIES] = reconciled
        st.session_state.pop(StateKeys.ACTIVITY_ERROR, None)
        st.session_state.pop(StateKeys.ACTIVITY_DEFAULT_RENAMES, None)

        current_df = DASHBOARD_STATE.events_df
        if current_df is not None and not current_df.empty and "activity" in current_df.columns:
            valid_names = set(reconciled.keys())
            removed_total = 0
            for act_name in list(dict.fromkeys(current_df["activity"].dropna().astype(str))):
                if act_name not in valid_names:
                    current_df, count = reconcile_schedule_df_for_activity_change(
                        current_df,
                        old_name=act_name,
                        new_name=None,
                    )
                    removed_total += count
            if removed_total > 0:
                st.session_state[StateKeys.EVENTS_DF] = current_df
                noun = "row" if removed_total == 1 else "rows"
                warnings.append(
                    f"Removed {removed_total} scheduled {noun} referencing custom activities removed on reset."
                )

        if warnings:
            self.add_warnings(warnings)
        first_activity = next(iter(reconciled.keys()), None)
        if first_activity is not None:
            st.session_state[StateKeys.PENDING_ACTIVITY_SELECTOR] = first_activity
        self._bump_version()


DASHBOARD_STATE = DashboardState()
COMPONENT_STATE = ComponentSpecState()
ACTIVITY_STATE = ActivitySpecState()


def load_preset_into_state(preset_key: str, path: Path, base_spacecraft: SpacecraftConfig) -> None:
    """Populate Streamlit session_state from a selected scenario YAML file."""
    DASHBOARD_STATE.load_preset(preset_key, path, base_spacecraft)


def init_session_state(base_spacecraft: SpacecraftConfig, presets: dict[str, Path]) -> None:
    """Initialize required Streamlit session_state entries on first render."""
    DASHBOARD_STATE.init_if_needed(base_spacecraft, presets)


def assemble_active_configs(
    base_spacecraft: SpacecraftConfig,
    cfg: SidebarConfig,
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
