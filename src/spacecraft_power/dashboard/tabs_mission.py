"""Dashboard tabs for live schedule/component editing and multi-run comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from ..dashboard_helpers import comparison_summary_df, scenario_to_yaml_string
from ..models import ScenarioConfig, SpacecraftConfig
from ..plotly_charts import build_comparison_figure
from ..simulation import find_missing_slew_warnings
from .state import (
    MAX_PINNED_RUNS,
    OrbitSummaryInfo,
    SidebarConfig,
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
        "watts": st.column_config.NumberColumn("Power Draw (W)", min_value=0.0, max_value=500.0, step=1.0),
        "is_default": st.column_config.CheckboxColumn("Default Mode"),
        "notes": st.column_config.TextColumn("Notes"),
    }


def render_editor_tab(
    active_sc: SpacecraftConfig,
    active_scen: ScenarioConfig,
    cfg: SidebarConfig,
    orbit_info: OrbitSummaryInfo,
) -> None:
    """Render live mission schedule/component editors, slew diagnostics, and YAML export."""
    st.markdown(
        f"**Orbit Reference at {cfg.orbit.altitude_km:.0f} km**: Period = **`{orbit_info.period_min:.2f} min`** "
        f"| Sunlit Window = **`{orbit_info.sun_min:.1f} min/orb`** "
        f"| Eclipse Window = **`{orbit_info.ecl_min:.1f} min/orb`**"
    )
    st.caption(
        "Add, edit, or delete scheduled activities below, then click **Apply Schedule & Component Edits** "
        "to immediately re-simulate."
    )

    slew_warnings = find_missing_slew_warnings(active_sc, active_scen)
    if slew_warnings:
        warn_lines = "\n".join(f"- {w}" for w in slew_warnings)
        st.warning(
            "**Missing Transition Slews Detected** "
            "(or enable *Auto-Insert Transition Slews* in the sidebar):\n" + warn_lines
        )

    with st.form("schedule_and_components_form"):
        st.subheader("1. Mission Activity Schedule")
        edited_events_df = st.data_editor(
            st.session_state.events_df,
            num_rows="dynamic",
            width="stretch",
            hide_index=True,
            column_order=("orbit", "start_min", "duration_min", "activity", "label"),
            column_config=_schedule_column_config(active_sc),
        )
        st.subheader("2. Component Power Draw Table (Watts)")
        edited_comp_df = st.data_editor(
            st.session_state.comp_df,
            num_rows="fixed",
            width="stretch",
            hide_index=True,
            disabled=["component", "mode", "is_default", "notes"],
            column_config=_component_column_config(),
        )
        if st.form_submit_button("Apply Schedule & Component Edits", type="primary"):
            st.session_state.events_df = edited_events_df
            st.session_state.comp_df = edited_comp_df
            st.rerun()

    st.download_button(
        "Export Modified Scenario as YAML",
        data=scenario_to_yaml_string(active_scen).encode("utf-8"),
        file_name=f"{cfg.selected_preset}_custom.yaml",
        mime="text/yaml",
    )


def _render_compare_action_buttons(
    base_sc: SpacecraftConfig,
    active_sc: SpacecraftConfig,
    active_scen: ScenarioConfig,
    presets: dict[str, Path],
) -> None:
    btn_cols = st.columns(3)
    if btn_cols[0].button("Load All 4 Starter Scenarios", width="stretch"):
        st.session_state.pinned_runs = []
        for p_path in presets.values():
            p_scen = cached_load_scenario(str(p_path))
            p_res = cached_run_simulation(base_sc, p_scen)
            st.session_state.pinned_runs.append((p_scen.name, p_res))
        st.rerun()

    if btn_cols[1].button("Compare All 3 Solar Models (Current Setup)", width="stretch"):
        for m_key, m_title in [
            ("cosine_3d", "3D Cosine Loss"),
            ("fixed_fraction", "Fixed Fraction"),
            ("zero_off_sun", "Zero Off-Sun"),
        ]:
            if len(st.session_state.pinned_runs) >= MAX_PINNED_RUNS:
                st.warning(f"Comparison limit of {MAX_PINNED_RUNS} runs reached.")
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
        st.rerun()

    if btn_cols[2].button("Clear All Pinned Runs", width="stretch"):
        st.session_state.pinned_runs = []
        st.rerun()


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
            "No runs pinned yet. Click **Save Run to Comparison** above, or use one of the "
            "one-click comparison buttons (**Load All 4 Starter Scenarios** / **Compare All 3 Solar Models**)."
        )
        return

    all_labels = [lbl for lbl, _ in st.session_state.pinned_runs]
    sel_cols = st.columns([3, 1])
    chosen_labels = sel_cols[0].multiselect("Displayed Runs", options=all_labels, default=all_labels)
    comp_x_mode = str(
        sel_cols[1].radio(
            "Compare X-Axis",
            options=["orbits", "minutes"],
            format_func=lambda v: "Orbit Number" if v == "orbits" else "Minutes",
            horizontal=True,
        )
        or "orbits"
    )

    filtered_runs = [(lbl, r) for lbl, r in st.session_state.pinned_runs if lbl in chosen_labels]
    if filtered_runs:
        st.dataframe(comparison_summary_df(filtered_runs), width="stretch", hide_index=True)
        st.plotly_chart(build_comparison_figure(filtered_runs, x_mode=comp_x_mode), width="stretch")
