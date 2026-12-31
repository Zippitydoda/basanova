"""Dashboard views for the HTML5 Canvas 3D/2D orbit visualizer and 3-panel telemetry plots."""

from __future__ import annotations

import streamlit as st

from ..dashboard_helpers import config_cache_key
from ..models import ScenarioConfig, SpacecraftConfig
from ..results import SimulationResult
from .cache import active_theme_type, cached_realtime_viz_html, cached_telemetry_figure
from .state import SidebarConfig, StateKeys


def render_viz_tab(
    result: SimulationResult,
    active_spacecraft: SpacecraftConfig,
    active_scenario: ScenarioConfig,
    cfg: SidebarConfig,
) -> None:
    """Render the isolated HTML5 Canvas 3D/2D orbit and attitude visualizer."""
    sim_key = config_cache_key(active_spacecraft, active_scenario)

    with st.container(border=True):
        st.subheader("3D orbit visualizer", icon=":material/public:", anchor=False)
        st.caption(
            f"{active_scenario.name} · {cfg.orbit.altitude_km:.0f} km · i={cfg.orbit.inclination_deg:.1f}°"
        )
        with st.skeleton(height=940):
            viz_html = cached_realtime_viz_html(result, sim_key)
            st.iframe(
                viz_html,
                height=940,
                alt=(
                    f"Interactive 3D spacecraft orbit and attitude visualization for "
                    f"{active_scenario.name} at {cfg.orbit.altitude_km:.0f} km altitude"
                ),
            )


@st.fragment
def render_telemetry_tab(result: SimulationResult) -> None:
    """Render the interactive 3-panel telemetry figure (SoC, solar/load, attitude/activity)."""
    sim_key = config_cache_key(result.spacecraft, result.scenario)

    with st.container(border=True):
        st.subheader("Telemetry & power", icon=":material/show_chart:", anchor=False)
        st.caption("Battery SoC, solar generation, total bus load, and orbital eclipse intervals")
        summary = result.summary
        st.plotly_chart(
            cached_telemetry_figure(result, sim_key, "minutes", theme=active_theme_type()),
            key=StateKeys.TELEMETRY_CHART,
            alt=(
                f"Telemetry for {result.scenario.name}: lowest SoC {summary.min_soc_pct:.1f}%, "
                f"final SoC {summary.final_soc_pct:.1f}%, average solar {summary.avg_solar_power_w:.1f} W "
                f"versus {summary.avg_load_power_w:.1f} W bus load"
            ),
        )
