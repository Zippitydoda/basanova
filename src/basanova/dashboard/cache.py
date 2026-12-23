"""Cached Streamlit data/resource wrappers for loaders, simulations, charts, and visualizer HTML."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import streamlit as st

from ..capacity import CapacitySweepConfig, CapacitySweepResult, run_pass_capacity_sweep
from ..dashboard_helpers import config_cache_key
from ..models import OrbitSpec, ScenarioConfig, SpacecraftConfig, load_scenario, load_spacecraft
from ..paths import scenarios_dir
from ..plotly_charts import (
    build_capacity_sweep_figure,
    build_comparison_figure,
    build_telemetry_figure,
)
from ..results import SimulationResult
from ..simulation import run_simulation
from ..studio_compiler import ValidationIssue, compile_studio_workspace, compute_orbit_lighting_bands
from ..studio_models import StudioWorkspace
from ..verification import HandCalcBenchmark, verify_constant_load_single_orbit
from ..visualizer import build_realtime_visualizer_html

if TYPE_CHECKING:
    import plotly.graph_objects as go

PRESET_ORDER = ["easy", "on_the_edge", "too_much", "basic"]


@st.cache_data(show_spinner=False, max_entries=16)
def cached_load_spacecraft(path_str: str) -> SpacecraftConfig:
    """Load and cache SpacecraftConfig by filesystem path."""
    return load_spacecraft(path_str)


@st.cache_data(show_spinner=False, max_entries=16)
def cached_load_scenario(path_str: str) -> ScenarioConfig:
    """Load and cache ScenarioConfig by filesystem path."""
    return load_scenario(path_str)


@st.cache_data(show_spinner=False, max_entries=64)
def cached_orbit_lighting_bands(orbit: OrbitSpec) -> dict[str, Any]:
    """Compute and cache analytical sunlit/eclipse intervals for the ATS timeline UI."""
    return compute_orbit_lighting_bands(orbit)


@st.cache_data(
    show_spinner=False,
    max_entries=32,
    hash_funcs={
        StudioWorkspace: config_cache_key,
        SpacecraftConfig: config_cache_key,
        ScenarioConfig: config_cache_key,
    },
)
def cached_compile_studio_workspace(
    workspace: StudioWorkspace,
    base_spacecraft: SpacecraftConfig,
    base_scenario: ScenarioConfig,
    orbit: OrbitSpec,
    initial_soc_pct: float | None,
) -> tuple[SpacecraftConfig, ScenarioConfig, list[ValidationIssue]]:
    """Compile and cache a StudioWorkspace into validated Basilisk configs."""
    return compile_studio_workspace(
        workspace,
        base_spacecraft,
        base_scenario,
        orbit=orbit,
        initial_soc_pct=initial_soc_pct,
    )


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


@st.cache_data(show_spinner=False, ttl="5m", max_entries=4)
def _discover_presets_in_dir(dir_str: str) -> dict[str, Path]:
    """Return ordered starter scenario YAML paths from ``dir_str``."""
    found = {p.stem: p for p in sorted(Path(dir_str).glob("*.yaml"))}
    ordered: dict[str, Path] = {}
    for key in PRESET_ORDER:
        if key in found:
            ordered[key] = found.pop(key)
    ordered.update(found)
    return ordered


def discover_presets() -> dict[str, Path]:
    """Return ordered starter scenario YAML paths from the resolved scenarios directory."""
    return _discover_presets_in_dir(str(scenarios_dir()))
