"""Dashboard tabs for the 3D orbit visualizer, standalone exports, and 2D telemetry plots."""

from __future__ import annotations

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


def render_viz_tab(
    result: SimulationResult,
    active_sc: SpacecraftConfig,
    active_scen: ScenarioConfig,
    cfg: SidebarConfig,
) -> None:
    """Render the isolated HTML 3D/2D visualizer and deferred standalone HTML/Vizard exports."""
    sim_key = config_cache_key(active_sc, active_scen)
    plotly_src = ensure_static_plotlyjs()

    with st.skeleton(height=1260):
        viz_html = cached_realtime_viz_html(result, sim_key, plotly_script_src=plotly_src)
        st.iframe(
            viz_html,
            height=1260,
            alt=(
                f"Interactive 3D spacecraft orbit and attitude visualization for "
                f"{active_scen.name} at {cfg.orbit.altitude_km:.0f} km altitude"
            ),
        )

    with st.container(horizontal=True):
        st.download_button(
            "Download standalone 3D visualizer (.html)",
            data=lambda: build_standalone_viz_html_bytes(result),
            file_name=f"{cfg.selected_preset}_{cfg.orbit.altitude_km:.0f}km_3d_orbit.html",
            mime="text/html",
            on_click="ignore",
            icon=":material/download:",
            width="stretch",
            key="download_viz_html",
        )
        st.download_button(
            "Download Basilisk Vizard binary (.bin)",
            data=lambda: generate_vizard_binary_bytes(active_sc, active_scen, cfg.selected_preset),
            file_name=f"{cfg.selected_preset}_{cfg.orbit.altitude_km:.0f}km_vizard.bin",
            mime="application/octet-stream",
            on_click="ignore",
            icon=":material/download:",
            width="stretch",
            key="download_vizard_bin",
        )


@st.fragment
def render_telemetry_tab(result: SimulationResult, cfg: SidebarConfig) -> None:
    """Render the interactive 4-panel telemetry figure, CSV export, and component breakdown."""
    sim_key = config_cache_key(result.spacecraft, result.scenario)
    ctrl_cols = st.columns([3, 1], vertical_alignment="bottom")
    x_mode = str(
        ctrl_cols[0].segmented_control(
            "Horizontal axis",
            options=["minutes", "orbits"],
            default="minutes",
            required=True,
            format_func=lambda v: (
                "Mission elapsed time (minutes)" if v == "minutes" else "Orbit number"
            ),
            key="telemetry_x_mode",
            persist_state="page",
        )
        or "minutes"
    )
    ctrl_cols[1].download_button(
        "Download telemetry CSV",
        data=lambda: result_to_csv_bytes(result),
        file_name=f"{cfg.selected_preset}_{cfg.orbit.altitude_km:.0f}km_telemetry.csv",
        mime="text/csv",
        on_click="ignore",
        icon=":material/download:",
        width="stretch",
        key="download_telemetry_csv",
    )

    s = result.summary
    st.plotly_chart(
        cached_telemetry_figure(result, sim_key, x_mode),
        key="telemetry_chart",
        alt=(
            f"Telemetry for {result.scenario.name}: lowest SoC {s.min_soc_pct:.1f}%, "
            f"final SoC {s.final_soc_pct:.1f}%, average solar {s.avg_solar_power_w:.1f} W "
            f"versus {s.avg_load_power_w:.1f} W bus load"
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
                alt="Component energy used, average power, peak power, and share of total bus load",
            )
