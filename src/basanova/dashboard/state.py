"""Shared Streamlit session state, widget keys, and configuration DTOs."""

from __future__ import annotations

from dataclasses import dataclass
import dataclasses
import json
from pathlib import Path
from typing import Any

import streamlit as st

from ..capacity import CapacitySweepResult
from ..dashboard_helpers import apply_bus_overrides
from ..models import OrbitSpec, ScenarioConfig, SpacecraftConfig
from ..results import SimulationResult
from ..studio_models import StudioWorkspace
from ..studio_seed import build_studio_workspace
from .cache import (
    PRESET_ORDER,
    cached_capacity_sweep_figure,
    cached_comparison_figure,
    cached_compile_studio_workspace,
    cached_load_scenario,
    cached_load_spacecraft,
    cached_orbit_lighting_bands,
    cached_pass_capacity_sweep,
    cached_realtime_viz_html,
    cached_run_simulation,
    cached_telemetry_figure,
    cached_verify,
    discover_presets,
)

__all__ = [
    "DASHBOARD_STATE",
    "DEFAULT_SLIDER_BOUNDS",
    "MAX_PIN_LABEL_CHARS",
    "MAX_PINNED_RUNS",
    "ORBIT_TYPE_PRESETS",
    "PRESET_ORDER",
    "BusSizingSettings",
    "DashboardState",
    "OrbitSidebarSettings",
    "OrbitSummaryInfo",
    "SidebarConfig",
    "StateKeys",
    "assemble_active_configs",
    "cached_capacity_sweep_figure",
    "cached_comparison_figure",
    "cached_compile_studio_workspace",
    "cached_load_scenario",
    "cached_load_spacecraft",
    "cached_orbit_lighting_bands",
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
    STUDIO_WORKSPACE = "studio_workspace"
    STUDIO_WORKSPACE_DICT_CACHE = "studio_workspace_dict_cache"
    STUDIO_REVISION = "studio_revision"
    STUDIO_COMPONENT = "studio_component"
    PINNED_RUNS = "pinned_runs"
    COMPARE_DISPLAYED_RUNS = "compare_displayed_runs"
    PIN_LABEL_SOURCE = "pin_label_source"
    PIN_RUN_LABEL = "pin_run_label"
    CAPACITY_SWEEP_KEY = "capacity_sweep_key"
    CAPACITY_SWEEP_RESULT = "capacity_sweep_result"
    ACTIVE_VISUAL_VIEW = "active_visual_view"
    ANALYSIS_VERIFY_EXP = "analysis_verify_exp"
    ANALYSIS_VIEW = "analysis_view"
    RESET_PRESET_BTN = "reset_preset_btn"
    ERROR_RESET_PRESET_BTN = "error_reset_preset_btn"
    PRESET_LOAD_ERROR = "preset_load_error"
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


class DashboardState:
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
    def studio_workspace(self) -> StudioWorkspace:
        """Return the active Three-Pane Studio workspace state."""
        ws: StudioWorkspace = st.session_state[StateKeys.STUDIO_WORKSPACE]
        return ws

    @property
    def studio_workspace_dict(self) -> dict[str, Any]:
        """Return the cached JSON-serializable dict representation of the active studio workspace."""
        ws = self.studio_workspace
        cached = st.session_state.get(StateKeys.STUDIO_WORKSPACE_DICT_CACHE)
        if cached is not None and cached[0] is ws:
            result: dict[str, Any] = cached[1]
            return result
        payload = ws.to_dict()
        st.session_state[StateKeys.STUDIO_WORKSPACE_DICT_CACHE] = (ws, payload)
        return payload

    @property
    def studio_revision(self) -> int:
        """Return monotonic revision counter signaling preset/reset hydration to the CCv2 UI."""
        return int(st.session_state.get(StateKeys.STUDIO_REVISION, 0))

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
        st.session_state[StateKeys.STUDIO_WORKSPACE] = build_studio_workspace(base_spacecraft, scenario)
        st.session_state[StateKeys.STUDIO_REVISION] = int(st.session_state.get(StateKeys.STUDIO_REVISION, 0)) + 1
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

    def handle_studio_component_apply(self) -> None:
        """CCv2 callback applying the serialized workspace JSON emitted on Apply & Simulate."""
        comp_val = st.session_state.get(StateKeys.STUDIO_COMPONENT)
        raw_json: str | None = None
        if isinstance(comp_val, dict):
            raw_val = comp_val.get("workspace_json")
            raw_json = str(raw_val) if raw_val is not None else None
        elif comp_val is not None:
            raw_val = getattr(comp_val, "workspace_json", None)
            raw_json = str(raw_val) if raw_val is not None else None
        if not raw_json:
            return
        try:
            parsed = json.loads(raw_json)
            workspace = StudioWorkspace.from_dict(parsed)
            st.session_state[StateKeys.STUDIO_WORKSPACE] = workspace
        except (ValueError, json.JSONDecodeError) as exc:
            st.session_state[StateKeys.PRESET_LOAD_ERROR] = f"Invalid studio workspace payload: {exc}"

    def clear_to_quiet_orbit(self) -> None:
        """Remove all scheduled macro placements for a pure sun-pointing recovery test."""
        current = self.studio_workspace
        st.session_state[StateKeys.STUDIO_WORKSPACE] = dataclasses.replace(current, placements=())
        st.session_state[StateKeys.STUDIO_REVISION] = self.studio_revision + 1

    def revert_studio_to_preset(self, base_spacecraft: SpacecraftConfig) -> None:
        """Rebuild the Studio workspace from the active base scenario preset."""
        base_scenario = self.base_scenario
        st.session_state[StateKeys.STUDIO_WORKSPACE] = build_studio_workspace(base_spacecraft, base_scenario)
        st.session_state[StateKeys.STUDIO_REVISION] = self.studio_revision + 1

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


DASHBOARD_STATE = DashboardState()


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
    """Assemble validated active spacecraft and scenario configs from studio state."""
    base_scenario = DASHBOARD_STATE.base_scenario
    active_orbit = cfg.orbit.to_orbit_spec(
        start_at=base_scenario.orbit.start_at,
        initial_true_anomaly_deg=base_scenario.orbit.initial_true_anomaly_deg,
        time_step_sec=base_scenario.orbit.time_step_sec,
    )
    compiled_spacecraft, compiled_scenario, _issues = cached_compile_studio_workspace(
        DASHBOARD_STATE.studio_workspace,
        base_spacecraft,
        base_scenario,
        active_orbit,
        cfg.bus.initial_soc,
    )
    active_spacecraft = apply_bus_overrides(
        compiled_spacecraft,
        max_solar_power_w=cfg.bus.max_solar_w,
        battery_capacity_wh=cfg.bus.battery_wh,
        min_soc_pct=cfg.bus.min_soc_limit,
    )
    return active_spacecraft, compiled_scenario
