"""Dashboard tabs for the 3D orbit visualizer, standalone exports, and 2D telemetry plots."""

from __future__ import annotations

from typing import Any

import streamlit as st

from ..dashboard_helpers import config_cache_key
from ..models import ScenarioConfig, SpacecraftConfig
from ..simulation import SimulationResult
from ..telemetry_utils import result_to_csv_bytes
from .state import (
    SidebarConfig,
    build_standalone_viz_html_bytes,
    cached_component_breakdown,
    cached_realtime_viz_html,
    cached_telemetry_figure,
    ensure_static_plotlyjs,
    generate_vizard_binary_bytes,
)


def _card_header(title: str, caption: str | None = None) -> Any:
    with st.container(horizontal=True, vertical_alignment="center"):
        with st.container(gap=None):
            st.markdown(f"**{title}**")
            if caption:
                st.caption(caption)
        return st.container(horizontal=True, horizontal_alignment="right", width="content")


def render_viz_tab(
    result: SimulationResult,
    active_spacecraft: SpacecraftConfig,
    active_scenario: ScenarioConfig,
    cfg: SidebarConfig,
) -> None:
    """Render the isolated HTML 3D/2D visualizer and deferred standalone HTML/Vizard exports."""
    sim_key = config_cache_key(active_spacecraft, active_scenario)
    plotly_src = ensure_static_plotlyjs()

    with st.container(border=True):
        controls = _card_header(
            "3D orbit & attitude playback",
            (
                f"{active_scenario.name} · {cfg.orbit.altitude_km:.0f} km · "
                f"i={cfg.orbit.inclination_deg:.1f}° · dt={cfg.orbit.time_step_sec:g} s"
            ),
        )
        controls.download_button(
            "Standalone HTML",
            data=lambda: build_standalone_viz_html_bytes(result),
            file_name=f"{cfg.selected_preset}_{cfg.orbit.altitude_km:.0f}km_3d_orbit.html",
            mime="text/html",
            on_click="ignore",
            icon=":material/download:",
            help="Download a self-contained offline 3D visualizer (.html)",
            key="download_viz_html",
        )
        controls.download_button(
            "Vizard binary",
            data=lambda: generate_vizard_binary_bytes(active_spacecraft, active_scenario, cfg.selected_preset),
            file_name=f"{cfg.selected_preset}_{cfg.orbit.altitude_km:.0f}km_vizard.bin",
            mime="application/octet-stream",
            on_click="ignore",
            icon=":material/download:",
            help="Generate and download a Basilisk Vizard binary (.bin)",
            key="download_vizard_bin",
        )

        with st.skeleton(height=1260):
            viz_html = cached_realtime_viz_html(result, sim_key, plotly_script_src=plotly_src)
            st.iframe(
                viz_html,
                height=1260,
                alt=(
                    f"Interactive 3D spacecraft orbit and attitude visualization for "
                    f"{active_scenario.name} at {cfg.orbit.altitude_km:.0f} km altitude"
                ),
            )


@st.fragment
def render_telemetry_tab(result: SimulationResult, cfg: SidebarConfig) -> None:
    """Render the interactive 4-panel telemetry figure, CSV export, and component breakdown."""
    sim_key = config_cache_key(result.spacecraft, result.scenario)

    with st.container(border=True):
        controls = _card_header(
            "Telemetry & power time series",
            "Battery SoC, solar generation, bus loads, and orbital eclipse intervals",
        )
        x_mode = str(
            controls.segmented_control(
                "Horizontal axis",
                options=["minutes", "orbits"],
                default="minutes",
                required=True,
                format_func=lambda v: "Minutes" if v == "minutes" else "Orbit number",
                label_visibility="collapsed",
                key="telemetry_x_mode",
                persist_state="page",
            )
            or "minutes"
        )
        controls.download_button(
            "Export CSV",
            data=lambda: result_to_csv_bytes(result),
            file_name=f"{cfg.selected_preset}_{cfg.orbit.altitude_km:.0f}km_telemetry.csv",
            mime="text/csv",
            on_click="ignore",
            icon=":material/download:",
            key="download_telemetry_csv",
        )

        summary = result.summary
        st.plotly_chart(
            cached_telemetry_figure(result, sim_key, x_mode),
            key="telemetry_chart",
            alt=(
                f"Telemetry for {result.scenario.name}: lowest SoC {summary.min_soc_pct:.1f}%, "
                f"final SoC {summary.final_soc_pct:.1f}%, average solar {summary.avg_solar_power_w:.1f} W "
                f"versus {summary.avg_load_power_w:.1f} W bus load"
            ),
        )

    breakdown_exp = st.expander(
        "Component energy consumption breakdown",
        icon=":material/bolt:",
        on_change="rerun",
        key="telemetry_breakdown_exp",
    )
    if breakdown_exp.open:
        with breakdown_exp:
            st.dataframe(
                cached_component_breakdown(result, sim_key),
                hide_index=True,
                key="telemetry_breakdown_df",
                column_config={
                    "Component": st.column_config.TextColumn("Component"),
                    "Energy Used (Wh)": st.column_config.NumberColumn("Energy used (Wh)", format="%.2f"),
                    "Avg Power (W)": st.column_config.NumberColumn("Avg power (W)", format="%.2f"),
                    "Peak Power (W)": st.column_config.NumberColumn("Peak power (W)", format="%.1f"),
                    "Share of Total Load (%)": st.column_config.ProgressColumn(
                        "Load share",
                        min_value=0.0,
                        max_value=100.0,
                        format="%.1f%%",
                    ),
                },
                alt="Component energy used, average power, peak power, and share of total bus load",
            )
