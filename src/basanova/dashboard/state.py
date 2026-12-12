"""Shared Streamlit session state, cached loaders/runners, and sidebar configuration dataclasses."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
import streamlit as st

from ..capacity import CapacitySweepConfig, CapacitySweepResult, run_pass_capacity_sweep
from ..dashboard_helpers import (
    ScenarioUpdate,
    apply_bus_overrides,
    build_updated_scenario,
    components_to_dataframe,
    config_cache_key,
    dataframe_to_component_overrides,
    dataframe_to_events,
    events_to_dataframe,
)
from ..models import OrbitSpec, ScenarioConfig, SpacecraftConfig, load_scenario, load_spacecraft
from ..paths import scenarios_dir
from ..plotly_charts import (
    build_capacity_sweep_figure,
    build_comparison_figure,
    build_telemetry_figure,
)
from ..results import SimulationResult
from ..simulation import run_simulation
from ..verification import HandCalcBenchmark, verify_constant_load_single_orbit
from ..visualizer import build_realtime_visualizer_html

if TYPE_CHECKING:
    import plotly.graph_objects as go

PRESET_ORDER = ["easy", "on_the_edge", "too_much", "basic"]
MAX_PINNED_RUNS = 12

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


@st.cache_data(show_spinner=False, max_entries=16)
def cached_load_spacecraft(path_str: str) -> SpacecraftConfig:
    """Load and cache SpacecraftConfig by filesystem path."""
    return load_spacecraft(path_str)


@st.cache_data(show_spinner=False, max_entries=16)
def cached_load_scenario(path_str: str) -> ScenarioConfig:
    """Load and cache ScenarioConfig by filesystem path."""
    return load_scenario(path_str)


@st.cache_data(
    show_spinner="Running Basilisk power simulation...",
    max_entries=64,
    hash_funcs={SpacecraftConfig: config_cache_key, ScenarioConfig: config_cache_key},
)
def cached_run_simulation(
    spacecraft_cfg: SpacecraftConfig,
    scenario_cfg: ScenarioConfig,
) -> SimulationResult:
    """Run and cache a Basilisk simulation keyed by canonical spacecraft and scenario configs."""
    return run_simulation(spacecraft_cfg, scenario_cfg)


@st.cache_data(
    show_spinner="Running closed-form verification benchmark...",
    max_entries=16,
    hash_funcs={SpacecraftConfig: config_cache_key, ScenarioConfig: config_cache_key},
)
def cached_verify(
    spacecraft_cfg: SpacecraftConfig,
    scenario_cfg: ScenarioConfig,
) -> tuple[HandCalcBenchmark, SimulationResult]:
    """Run and cache the analytical hand-calculation benchmark."""
    return verify_constant_load_single_orbit(spacecraft_cfg, scenario_cfg)


@st.cache_data(
    show_spinner="Running pass capacity sweep...",
    max_entries=16,
    hash_funcs={SpacecraftConfig: config_cache_key, CapacitySweepConfig: config_cache_key},
)
def cached_pass_capacity_sweep(
    spacecraft_cfg: SpacecraftConfig,
    sweep_cfg: CapacitySweepConfig,
) -> CapacitySweepResult:
    """Run and cache a multi-pass per-orbit capacity sweep."""
    return run_pass_capacity_sweep(spacecraft_cfg, sweep_cfg)


@st.cache_data(show_spinner="Building 3D orbit visualizer...", max_entries=24)
def cached_realtime_viz_html(
    _result: SimulationResult,
    sim_key: str,  # pylint: disable=unused-argument
) -> str:
    """Build and cache real-time Canvas visualizer HTML keyed by serialized config ``sim_key``."""
    return build_realtime_visualizer_html(_result)


@st.cache_data(show_spinner=False, max_entries=32)
def cached_telemetry_figure(
    _result: SimulationResult,
    sim_key: str,  # pylint: disable=unused-argument
    x_mode: str,
) -> go.Figure:
    """Build and cache the 3-panel telemetry Plotly figure keyed by simulation config and X-axis mode."""
    return build_telemetry_figure(_result, x_mode=x_mode)


@st.cache_data(show_spinner=False, max_entries=16)
def cached_comparison_figure(
    _named_runs: list[tuple[str, SimulationResult]],
    compare_key: str,  # pylint: disable=unused-argument
    x_mode: str,
) -> go.Figure:
    """Build and cache the multi-run comparison figure keyed by selected runs and X-axis mode."""
    return build_comparison_figure(_named_runs, x_mode=x_mode)


@st.cache_data(show_spinner=False, max_entries=16)
def cached_capacity_sweep_figure(
    _sweep: CapacitySweepResult,
    sweep_key: str,  # pylint: disable=unused-argument
    min_soc_limit_pct: float,
) -> go.Figure:
    """Build and cache the pass-capacity sweep chart keyed by sweep parameters."""
    return build_capacity_sweep_figure(_sweep, min_soc_limit_pct=min_soc_limit_pct)


@st.cache_data(show_spinner=False, ttl="5m", max_entries=1)
def discover_presets() -> dict[str, Path]:
    """Return ordered starter scenario YAML paths from the resolved scenarios directory."""
    found = {p.stem: p for p in sorted(scenarios_dir().glob("*.yaml"))}
    ordered: dict[str, Path] = {}
    for key in PRESET_ORDER:
        if key in found:
            ordered[key] = found.pop(key)
    ordered.update(found)
    return ordered


def detect_orbit_type(inclination_deg: float, raan_deg: float) -> str:
    """Return matching orbit plane preset key for ``(inclination_deg, raan_deg)`` or ``'custom'``."""
    for preset_key, (preset_inc, preset_raan) in ORBIT_TYPE_PRESETS.items():
        if abs(inclination_deg - preset_inc) < 1e-3 and abs(raan_deg - preset_raan) < 1e-3:
            return preset_key
    return "custom"


_detect_orbit_type = detect_orbit_type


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
    EVENTS_DF = "events_df"
    COMP_DF = "comp_df"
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
    COMPONENT_EDITOR = "component_editor"
    RESET_PRESET_BTN = "reset_preset_btn"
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
    def events_df(self) -> pd.DataFrame:
        """Return editable scheduled-events DataFrame."""
        df: pd.DataFrame = st.session_state[StateKeys.EVENTS_DF]
        return df

    @property
    def comp_df(self) -> pd.DataFrame:
        """Return editable component-wattage DataFrame."""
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
        if StateKeys.ACTIVE_PRESET not in st.session_state:
            first_key = next(iter(presets.keys()))
            self.load_preset(first_key, presets[first_key], base_spacecraft)

    def load_preset(self, preset_key: str, path: Path, base_spacecraft: SpacecraftConfig) -> None:
        """Populate session_state from a selected scenario YAML file."""
        scenario = cached_load_scenario(str(path))
        inc_deg = float(scenario.orbit.inclination_deg)
        raan_deg = float(scenario.orbit.raan_deg)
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
        st.session_state[StateKeys.EVENTS_DF] = events_to_dataframe(scenario.events)
        st.session_state[StateKeys.COMP_DF] = components_to_dataframe(base_spacecraft)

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
            self.load_preset(target, presets[target], base_spacecraft)

    def update_schedule(
        self,
        events_df: Any,
        comp_df: Any | None = None,
        *,
        rerun: bool = False,
    ) -> None:
        """Replace schedule (and optionally component) tables in session_state."""
        st.session_state[StateKeys.EVENTS_DF] = events_df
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
        base_label = run_label.strip() or default_label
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


def build_active_simulation(
    base_spacecraft: SpacecraftConfig,
    cfg: SidebarConfig,
) -> tuple[SpacecraftConfig, ScenarioConfig, SimulationResult]:
    """Assemble active configs from dashboard/editor state and execute the cached simulation."""
    base_scenario = DASHBOARD_STATE.base_scenario
    try:
        active_spacecraft = apply_bus_overrides(
            base_spacecraft,
            max_solar_power_w=cfg.bus.max_solar_w,
            battery_capacity_wh=cfg.bus.battery_wh,
            min_soc_pct=cfg.bus.min_soc_limit,
            component_watt_overrides=dataframe_to_component_overrides(DASHBOARD_STATE.comp_df),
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
        result = cached_run_simulation(active_spacecraft, active_scenario)
    except ValueError as exc:
        st.error(str(exc), title="Configuration error", icon=":material/error:")
        st.button(
            "Revert schedule to preset",
            icon=":material/undo:",
            key=StateKeys.REVERT_SCHEDULE_BTN,
            on_click=DASHBOARD_STATE.update_schedule,
            args=(events_to_dataframe(base_scenario.events),),
        )
        st.stop()

    return active_spacecraft, active_scenario, result
