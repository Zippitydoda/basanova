"""Dashboard tabs for live schedule/component editing and multi-run comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from ..dashboard_helpers import comparison_summary_df, config_cache_key, scenario_to_yaml_string
from ..models import ScenarioConfig, SpacecraftConfig
from ..simulation import find_missing_slew_warnings
from .state import (
    MAX_PINNED_RUNS,
    OrbitSummaryInfo,
    SidebarConfig,
    cached_comparison_figure,
    cached_load_scenario,
    cached_run_simulation,
)


def _schedule_column_config(active_sc: SpacecraftConfig) -> dict[str, Any]:
    return {
        "orbit": st.column_config.TextColumn(
            "Orbit ('all', '1', '1,2', 'absolute')",
            default="all",
            required=True,
        ),
        "start_min": st.column_config.NumberColumn(
            "Start (min)",
            min_value=0.0,
            max_value=5000.0,
            step=0.5,
            default=10.0,
            required=True,
        ),
        "duration_min": st.column_config.NumberColumn(
            "Duration (min)",
            min_value=0.1,
            max_value=500.0,
            step=0.5,
            default=5.0,
            required=True,
        ),
        "activity": st.column_config.SelectboxColumn(
            "Activity",
            options=list(active_sc.activities.keys()),
            default="imaging",
            required=True,
        ),
        "label": st.column_config.TextColumn("Label", default="Custom pass"),
    }


def _component_column_config() -> dict[str, Any]:
    return {
        "component": st.column_config.TextColumn("Component"),
        "mode": st.column_config.TextColumn("Mode"),
        "watts": st.column_config.NumberColumn("Power draw (W)", min_value=0.0, max_value=500.0, step=1.0),
        "is_default": st.column_config.CheckboxColumn("Default mode"),
        "notes": st.column_config.TextColumn("Notes"),
    }


def render_editor_tab(
    active_sc: SpacecraftConfig,
    active_scen: ScenarioConfig,
    cfg: SidebarConfig,
    orbit_info: OrbitSummaryInfo,
) -> None:
    """Render live mission schedule/component editors, slew diagnostics, and YAML export."""
    with st.grid(3, min_column_width=190):
        st.metric(
            f"Orbital period ({cfg.orbit.altitude_km:.0f} km)",
            f"{orbit_info.period_min:.2f} min",
            icon=":material/schedule:",
            border=True,
            height="stretch",
        )
        st.metric(
            "Sunlit window",
            f"{orbit_info.sun_min:.1f} min/orb",
            icon=":material/wb_sunny:",
            border=True,
            height="stretch",
        )
        st.metric(
            "Eclipse window",
            f"{orbit_info.ecl_min:.1f} min/orb",
            icon=":material/dark_mode:",
            border=True,
            height="stretch",
        )

    slew_warnings = find_missing_slew_warnings(active_sc, active_scen)
    if slew_warnings:
        warn_lines = "\n".join(f"- {w}" for w in slew_warnings)
        st.warning(
            "Enable *Auto-insert transition slews* in the sidebar or add explicit slews:\n" + warn_lines,
            title="Missing transition slews detected",
            icon=":material/warning:",
        )

    with st.form("schedule_and_components_form"):
        st.subheader("1. Mission activity schedule", icon=":material/calendar_month:")
        st.caption(
            "Add, edit, or delete scheduled activities, then apply changes below to re-simulate."
        )
        edited_events_df = st.data_editor(
            st.session_state.events_df,
            num_rows="dynamic",
            hide_index=True,
            key="schedule_editor",
            column_order=("orbit", "start_min", "duration_min", "activity", "label"),
            column_config=_schedule_column_config(active_sc),
            alt="Editable mission activity schedule by orbit, start time, duration, and activity",
        )
        st.subheader("2. Component power draw table (watts)", icon=":material/electrical_services:")
        edited_comp_df = st.data_editor(
            st.session_state.comp_df,
            num_rows="fixed",
            hide_index=True,
            key="component_editor",
            disabled=["component", "mode", "is_default", "notes"],
            column_config=_component_column_config(),
            alt="Editable spacecraft component power draw in watts by operating mode",
        )
        if st.form_submit_button(
            "Apply schedule and component edits",
            type="primary",
            icon=":material/check:",
        ):
            st.session_state.events_df = edited_events_df
            st.session_state.comp_df = edited_comp_df
            st.rerun()

    with st.container(horizontal=True, horizontal_alignment="right"):
        st.download_button(
            "Export modified scenario as YAML",
            data=lambda: scenario_to_yaml_string(active_scen).encode("utf-8"),
            file_name=f"{cfg.selected_preset}_custom.yaml",
            mime="text/yaml",
            on_click="ignore",
            icon=":material/download:",
            key="download_scenario_yaml",
        )


def _load_all_starter_scenarios(base_sc: SpacecraftConfig, presets: dict[str, Path]) -> None:
    st.session_state.pinned_runs = []
    for p_path in presets.values():
        p_scen = cached_load_scenario(str(p_path))
        p_res = cached_run_simulation(base_sc, p_scen)
        st.session_state.pinned_runs.append((p_scen.name, p_res))
    st.session_state.pop("compare_displayed_runs", None)


def _compare_all_solar_models(active_sc: SpacecraftConfig, active_scen: ScenarioConfig) -> None:
    for m_key, m_title in [
        ("cosine_3d", "3D Cosine Loss"),
        ("fixed_fraction", "Fixed Fraction"),
        ("zero_off_sun", "Zero Off-Sun"),
    ]:
        if len(st.session_state.pinned_runs) >= MAX_PINNED_RUNS:
            st.session_state.compare_limit_warn = True
            break
        m_scen = ScenarioConfig(
            name=active_scen.name,
            description=active_scen.description,
            orbit=active_scen.orbit,
            default_activity=active_scen.default_activity,
            default_component_modes=active_scen.default_component_modes,
            initial_soc_pct=active_scen.initial_soc_pct,
            solar_mode=m_key,
            normalize_solar_distance=active_scen.normalize_solar_distance,
            auto_eclipse_heaters=active_scen.auto_eclipse_heaters,
            halt_on_breach=active_scen.halt_on_breach,
            auto_slew=active_scen.auto_slew,
            auto_slew_duration_sec=active_scen.auto_slew_duration_sec,
            activities=active_scen.activities,
            events=active_scen.events,
        )
        m_res = cached_run_simulation(active_sc, m_scen)
        st.session_state.pinned_runs.append((f"{active_scen.name} [{m_title}]", m_res))
    st.session_state.pop("compare_displayed_runs", None)


def _clear_pinned_runs() -> None:
    st.session_state.pinned_runs = []
    st.session_state.pop("compare_displayed_runs", None)


def _render_compare_action_buttons(
    base_sc: SpacecraftConfig,
    active_sc: SpacecraftConfig,
    active_scen: ScenarioConfig,
    presets: dict[str, Path],
) -> None:
    with st.container(border=True):
        st.markdown("**Quick comparison presets**")
        st.caption("Populate comparison runs across starter missions or off-sun solar models.")
        with st.container(horizontal=True):
            st.button(
                "Load all 4 starter scenarios",
                icon=":material/playlist_add:",
                width="stretch",
                key="load_starter_scenarios_btn",
                on_click=_load_all_starter_scenarios,
                args=(base_sc, presets),
            )
            st.button(
                "Compare all 3 solar models (current setup)",
                icon=":material/solar_power:",
                width="stretch",
                key="compare_solar_models_btn",
                on_click=_compare_all_solar_models,
                args=(active_sc, active_scen),
            )
            st.button(
                "Clear all pinned runs",
                icon=":material/delete_sweep:",
                width="stretch",
                key="clear_pinned_runs_btn",
                on_click=_clear_pinned_runs,
            )

    if st.session_state.pop("compare_limit_warn", False):
        st.warning(
            f"Reached the {MAX_PINNED_RUNS}-run comparison limit. Clear or remove runs to add more.",
            title="Comparison limit reached",
            icon=":material/warning:",
        )


@st.fragment
def _render_compare_results() -> None:
    all_labels = [lbl for lbl, _ in st.session_state.pinned_runs]
    sel_cols = st.columns([3, 1], vertical_alignment="bottom")
    chosen_labels = sel_cols[0].multiselect(
        "Displayed runs",
        options=all_labels,
        default=all_labels,
        key="compare_displayed_runs",
    )
    comp_x_mode = str(
        sel_cols[1].segmented_control(
            "Compare X-axis",
            options=["orbits", "minutes"],
            default="orbits",
            required=True,
            format_func=lambda v: "Orbit number" if v == "orbits" else "Minutes",
            key="compare_x_mode",
            persist_state="page",
        )
        or "orbits"
    )

    filtered_runs = [(lbl, r) for lbl, r in st.session_state.pinned_runs if lbl in chosen_labels]
    if filtered_runs:
        comp_key = "|".join(
            f"{lbl}:{config_cache_key(r.spacecraft, r.scenario)}" for lbl, r in filtered_runs
        )
        with st.container(border=True):
            st.markdown("**Run summary table**")
            st.dataframe(
                comparison_summary_df(filtered_runs),
                hide_index=True,
                key="compare_summary_df",
                column_config={
                    "Min SoC (%)": st.column_config.ProgressColumn(
                        "Min SoC", min_value=0.0, max_value=100.0, format="%.1f%%"
                    ),
                    "Final SoC (%)": st.column_config.ProgressColumn(
                        "Final SoC", min_value=0.0, max_value=100.0, format="%.1f%%"
                    ),
                },
                alt=f"Side-by-side power and SoC summary across {len(filtered_runs)} pinned runs",
            )
        with st.container(border=True):
            st.markdown("**Overlaid battery & solar comparison**")
            st.plotly_chart(
                cached_comparison_figure(filtered_runs, comp_key, comp_x_mode),
                key="compare_chart",
                alt=f"Overlaid battery SoC and solar generation comparison across {len(filtered_runs)} pinned runs",
            )


def render_compare_tab(
    base_sc: SpacecraftConfig,
    active_sc: SpacecraftConfig,
    active_scen: ScenarioConfig,
    presets: dict[str, Path],
) -> None:
    """Render pinned-runs summary table and overlaid multi-run comparison plots."""
    _render_compare_action_buttons(base_sc, active_sc, active_scen, presets)

    if not st.session_state.pinned_runs:
        st.info(
            "Click **Save run to comparison** above, or use one of the quick-compare buttons "
            "(**Load all 4 starter scenarios** or **Compare all 3 solar models**).",
            title="No runs pinned yet",
            icon=":material/bookmarks:",
        )
        return

    _render_compare_results()
