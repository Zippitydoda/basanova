"""Dashboard tabs for the 3D orbit visualizer, standalone exports, and 2D telemetry plots."""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from ..dashboard_helpers import component_energy_breakdown_df, config_cache_key
from ..models import ScenarioConfig, SpacecraftConfig
from ..plotly_charts import build_telemetry_figure
from ..simulation import SimulationResult, run_simulation
from ..telemetry_utils import result_to_csv_bytes
from .state import SidebarConfig, cached_realtime_viz_html


def render_viz_tab(
    result: SimulationResult,
    active_sc: SpacecraftConfig,
    active_scen: ScenarioConfig,
    cfg: SidebarConfig,
) -> None:
    """Render the isolated HTML 3D/2D visualizer and standalone HTML/Vizard download controls."""
    sim_key = config_cache_key(active_sc, active_scen)
    # Invalidate stale export blobs whenever the simulation configuration changes
    if st.session_state.get("viz_html_key") != sim_key:
        st.session_state.pop("viz_html_bytes", None)
    if st.session_state.get("vizard_bin_key") != sim_key:
        st.session_state.pop("vizard_bin_bytes", None)

    viz_html = cached_realtime_viz_html(result, sim_key)
    st.iframe(viz_html, height=1260)

    exp_cols = st.columns(2)
    if exp_cols[0].button("Prepare Standalone 3D Visualizer (.html)", width="stretch"):
        st.session_state.viz_html_bytes = viz_html.encode("utf-8")
        st.session_state.viz_html_name = (
            f"{cfg.selected_preset}_{cfg.orbit.altitude_km:.0f}km_3d_orbit.html"
        )
        st.session_state.viz_html_key = sim_key
    if "viz_html_bytes" in st.session_state:
        exp_cols[0].download_button(
            f"Download {st.session_state.viz_html_name}",
            data=st.session_state.viz_html_bytes,
            file_name=st.session_state.viz_html_name,
            mime="text/html",
            width="stretch",
        )

    if exp_cols[1].button("Generate Basilisk Vizard Binary (.bin)", width="stretch"):
        with tempfile.TemporaryDirectory() as tmpdir:
            bin_path = Path(tmpdir) / f"{cfg.selected_preset}_vizard.bin"
            run_simulation(active_sc, active_scen, vizard_save_path=bin_path)
            st.session_state.vizard_bin_bytes = bin_path.read_bytes()
            st.session_state.vizard_bin_name = (
                f"{cfg.selected_preset}_{cfg.orbit.altitude_km:.0f}km_vizard.bin"
            )
            st.session_state.vizard_bin_key = sim_key
    if "vizard_bin_bytes" in st.session_state:
        exp_cols[1].download_button(
            f"Download {st.session_state.vizard_bin_name}",
            data=st.session_state.vizard_bin_bytes,
            file_name=st.session_state.vizard_bin_name,
            mime="application/octet-stream",
            width="stretch",
        )


def render_telemetry_tab(result: SimulationResult, cfg: SidebarConfig) -> None:
    """Render the interactive 4-panel telemetry figure, CSV export, and component breakdown."""
    ctrl_cols = st.columns([3, 1])
    x_mode = str(
        ctrl_cols[0].radio(
            "Horizontal Axis",
            options=["minutes", "orbits"],
            format_func=lambda v: (
                "Mission Elapsed Time (minutes)" if v == "minutes" else "Orbit Number"
            ),
            horizontal=True,
        )
        or "minutes"
    )
    ctrl_cols[1].download_button(
        "Download Telemetry CSV",
        data=result_to_csv_bytes(result),
        file_name=f"{cfg.selected_preset}_{cfg.orbit.altitude_km:.0f}km_telemetry.csv",
        mime="text/csv",
        width="stretch",
    )

    st.plotly_chart(build_telemetry_figure(result, x_mode=x_mode), width="stretch")

    with st.expander("Component Energy Consumption Breakdown", expanded=False):
        st.dataframe(component_energy_breakdown_df(result), width="stretch", hide_index=True)
