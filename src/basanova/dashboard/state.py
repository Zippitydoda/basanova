"""Shared Streamlit session state, cached loaders/runners, and sidebar configuration dataclasses."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.offline import get_plotlyjs

from ..capacity import CapacitySweepConfig, CapacitySweepResult, run_pass_capacity_sweep
from ..dashboard_helpers import (
    ScenarioUpdate,
    apply_bus_overrides,
    build_updated_scenario,
    component_energy_breakdown_df,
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
from ..simulation import SimulationResult, run_simulation
from ..verification import HandCalcBenchmark, verify_constant_load_single_orbit
from ..visualizer import build_realtime_visualizer_html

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
    """Orbit parameters selected in the dashboard sidebar."""

    altitude_km: float
    inclination_deg: float
    raan_deg: float
    num_orbits: float
    start_at: str
    time_step_sec: float

    def to_orbit_spec(
        self,
        *,
        start_at: str | None = None,
        initial_true_anomaly_deg: float = 0.0,
        time_step_sec: float | None = None,
    ) -> OrbitSpec:
        """Convert sidebar orbit settings into an immutable OrbitSpec."""
        return OrbitSpec(
            altitude_km=self.altitude_km,
            inclination_deg=self.inclination_deg,
            raan_deg=self.raan_deg,
            num_orbits=self.num_orbits,
            start_at=start_at if start_at is not None else self.start_at,
            initial_true_anomaly_deg=initial_true_anomaly_deg,
            time_step_sec=time_step_sec if time_step_sec is not None else self.time_step_sec,
        )


@dataclass(frozen=True)
class SimModeSettings:
    """Solar, thermal, slew, and fault-handling modes selected in the sidebar."""

    solar_mode: str
    auto_heaters: bool
    halt_on_breach: bool
    auto_slew: bool


@dataclass(frozen=True)
class BusSizingSettings:
    """Solar array and battery sizing parameters selected in the sidebar."""

    max_solar_w: float
    battery_wh: float
    initial_soc: float
    min_soc_limit: float


@dataclass(frozen=True)
class SidebarConfig:
    """Grouped sidebar selections for the active simulation."""

    selected_preset: str
    orbit: OrbitSidebarSettings
    modes: SimModeSettings
    bus: BusSizingSettings


@dataclass(frozen=True)
class OrbitSummaryInfo:
    """Derived orbital period and sunlight/eclipse durations in minutes."""

    period_min: float
    sun_min: float
    ecl_min: float


@st.cache_resource(show_spinner=False)
def ensure_static_plotlyjs() -> str | None:
    """Materialize plotly.min.js once under static/ so live iframes reuse a browser-cached bundle."""
    repo_root = Path(__file__).resolve().parents[3]
    base_dir = repo_root if (repo_root / "app.py").exists() else Path.cwd()
    target = base_dir / "static" / "plotly.min.js"
    try:
        if not target.exists() or target.stat().st_size == 0:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(get_plotlyjs(), encoding="utf-8")
    except OSError:
        return None
    return "/app/static/plotly.min.js"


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
    *,
    plotly_script_src: str | None = None,
) -> str:
    """Build and cache real-time visualizer HTML keyed by serialized config ``sim_key``."""
    return build_realtime_visualizer_html(
        _result,
        include_plotlyjs=plotly_script_src is None,
        plotly_script_src=plotly_script_src,
    )


def build_standalone_viz_html_bytes(result: SimulationResult) -> bytes:
    """Build a self-contained offline 3D visualizer HTML payload with embedded Plotly.js."""
    return build_realtime_visualizer_html(result, include_plotlyjs=True).encode("utf-8")


@st.cache_data(show_spinner=False, max_entries=32)
def cached_telemetry_figure(
    _result: SimulationResult,
    sim_key: str,  # pylint: disable=unused-argument
    x_mode: str,
) -> go.Figure:
    """Build and cache the 4-panel telemetry Plotly figure keyed by simulation config and X-axis mode."""
    return build_telemetry_figure(_result, x_mode=x_mode)


@st.cache_data(show_spinner=False, max_entries=32)
def cached_component_breakdown(
    _result: SimulationResult,
    sim_key: str,  # pylint: disable=unused-argument
) -> pd.DataFrame:
    """Compute and cache per-component energy breakdown keyed by simulation config."""
    return component_energy_breakdown_df(_result)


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


def generate_vizard_binary_bytes(
    spacecraft_cfg: SpacecraftConfig,
    scenario_cfg: ScenarioConfig,
    preset_name: str,
) -> bytes:
    """Run a simulation into a temporary Basilisk Vizard binary and return its bytes."""
    with tempfile.TemporaryDirectory() as tmpdir:
        bin_path = Path(tmpdir) / f"{preset_name}_vizard.bin"
        run_simulation(spacecraft_cfg, scenario_cfg, vizard_save_path=bin_path)
        return bin_path.read_bytes()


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


def load_preset_into_state(preset_key: str, path: Path, base_spacecraft: SpacecraftConfig) -> None:
    """Populate Streamlit session_state from a selected scenario YAML file."""
    scenario = cached_load_scenario(str(path))
    st.session_state.active_preset = preset_key
    st.session_state.preset_selector = preset_key
    st.session_state.base_scenario = scenario
    st.session_state.altitude_km = float(scenario.orbit.altitude_km)
    st.session_state.inclination_deg = float(scenario.orbit.inclination_deg)
    st.session_state.raan_deg = float(scenario.orbit.raan_deg)
    st.session_state["last_orbit_angles"] = (
        float(scenario.orbit.inclination_deg),
        float(scenario.orbit.raan_deg),
    )
    st.session_state.orbit_type = detect_orbit_type(
        float(scenario.orbit.inclination_deg),
        float(scenario.orbit.raan_deg),
    )
    st.session_state.num_orbits = float(scenario.orbit.num_orbits)
    st.session_state.start_at = (
        scenario.orbit.start_at if scenario.orbit.start_at in {"dawn", "noon"} else "dawn"
    )
    st.session_state.time_step_sec = float(scenario.orbit.time_step_sec)
    st.session_state.solar_mode = scenario.solar_mode
    st.session_state.auto_heaters = bool(scenario.auto_eclipse_heaters)
    st.session_state.halt_on_breach = bool(scenario.halt_on_breach)
    st.session_state.auto_slew = bool(scenario.auto_slew)
    st.session_state.initial_soc = (
        float(scenario.initial_soc_pct)
        if scenario.initial_soc_pct is not None
        else float(base_spacecraft.battery.default_initial_soc_pct)
    )
    st.session_state.max_solar_w = float(base_spacecraft.solar_array.max_power_w)
    st.session_state.battery_wh = float(base_spacecraft.battery.capacity_wh)
    st.session_state.min_soc_limit = float(base_spacecraft.battery.min_soc_pct)
    st.session_state.events_df = events_to_dataframe(scenario.events)
    st.session_state.comp_df = components_to_dataframe(base_spacecraft)


def init_session_state(base_spacecraft: SpacecraftConfig, presets: dict[str, Path]) -> None:
    """Initialize required Streamlit session_state entries on first render."""
    st.session_state.setdefault("pinned_runs", [])  # list[tuple[str, SimulationResult]]
    st.session_state.setdefault("auto_update_sim", True)
    if "active_preset" not in st.session_state:
        first_key = next(iter(presets.keys()))
        load_preset_into_state(first_key, presets[first_key], base_spacecraft)


def _revert_schedule_to_preset(base_scenario: ScenarioConfig) -> None:
    st.session_state.events_df = events_to_dataframe(base_scenario.events)


def build_active_simulation(
    base_spacecraft: SpacecraftConfig,
    cfg: SidebarConfig,
) -> tuple[SpacecraftConfig, ScenarioConfig, SimulationResult]:
    """Assemble active configs from sidebar/editor state and execute the cached simulation."""
    base_scenario = st.session_state.base_scenario
    try:
        active_spacecraft = apply_bus_overrides(
            base_spacecraft,
            max_solar_power_w=cfg.bus.max_solar_w,
            battery_capacity_wh=cfg.bus.battery_wh,
            min_soc_pct=cfg.bus.min_soc_limit,
            component_watt_overrides=dataframe_to_component_overrides(st.session_state.comp_df),
        )
        active_events = dataframe_to_events(
            st.session_state.events_df,
            base_events=base_scenario.events,
        )
        active_scenario = build_updated_scenario(
            base_scenario,
            ScenarioUpdate(
                orbit=cfg.orbit.to_orbit_spec(
                    initial_true_anomaly_deg=base_scenario.orbit.initial_true_anomaly_deg,
                ),
                initial_soc_pct=cfg.bus.initial_soc,
                solar_mode=cfg.modes.solar_mode,
                auto_eclipse_heaters=cfg.modes.auto_heaters,
                halt_on_breach=cfg.modes.halt_on_breach,
                auto_slew=cfg.modes.auto_slew,
                events=active_events,
            ),
        )
        result = cached_run_simulation(active_spacecraft, active_scenario)
    except ValueError as exc:
        st.error(str(exc), title="Configuration error", icon=":material/error:")
        st.button(
            "Revert schedule to preset",
            icon=":material/undo:",
            key="revert_schedule_btn",
            on_click=_revert_schedule_to_preset,
            args=(base_scenario,),
        )
        st.stop()

    return active_spacecraft, active_scenario, result
