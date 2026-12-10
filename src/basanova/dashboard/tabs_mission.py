"""Dashboard sections for live schedule/component editing and multi-run comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from ..dashboard_helpers import comparison_summary_df, config_cache_key, scenario_to_yaml_string
from ..models import ScenarioConfig, SpacecraftConfig
from ..simulation import find_missing_slew_warnings
from .sidebar import OnChangeMode
from .state import (
    MAX_PINNED_RUNS,
    SidebarConfig,
    cached_comparison_figure,
    cached_load_scenario,
    cached_run_simulation,
)


def _schedule_column_config(base_spacecraft: SpacecraftConfig) -> dict[str, Any]:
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
            options=list(base_spacecraft.activities.keys()),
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


def render_schedule_section(
    base_spacecraft: SpacecraftConfig,
    slider_mode: OnChangeMode,
) -> tuple[bool, bool, Any, Any]:
    """Render Section 3 (Schedule & components) and return heater/slew toggles plus post-sim slots."""
    with st.container(border=True):
        st.subheader("3. Schedule & components", icon=":material/edit_calendar:", anchor=False)
        st.caption(
            "Configure thermal/slew automation, edit scheduled mission activities, and adjust "
            "component power draw."
        )

        toggle_cols = st.columns(2)
        auto_heaters = toggle_cols[0].toggle(
            "Auto-enable heaters in eclipse (10 W)",
            key="auto_heaters",
            on_change=slider_mode,
        )
        auto_slew = toggle_cols[1].toggle(
            "Auto-insert transition slews (1 min)",
            key="auto_slew",
            help="Automatically insert 1-minute slews in free schedule gaps whenever pointing changes",
            on_change=slider_mode,
        )

        slew_warning_slot = st.empty()

        with st.form("schedule_and_components_form", border=False):
            st.markdown("**Mission activity schedule**")
            st.caption(
                "Add, edit, or delete scheduled activities, then apply changes below to re-simulate."
            )
            edited_events_df = st.data_editor(
                st.session_state.events_df,
                num_rows="dynamic",
                hide_index=True,
                key="schedule_editor",
                column_order=("orbit", "start_min", "duration_min", "activity", "label"),
                column_config=_schedule_column_config(base_spacecraft),
                alt="Editable mission activity schedule by orbit, start time, duration, and activity",
            )
            st.markdown("**Component power draw table (watts)**")
            edited_components_df = st.data_editor(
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
                st.session_state.comp_df = edited_components_df
                st.rerun()

        yaml_export_slot = st.empty()

    return bool(auto_heaters), bool(auto_slew), slew_warning_slot, yaml_export_slot


def populate_schedule_post_sim(
    slew_warning_slot: Any,
    yaml_export_slot: Any,
    active_spacecraft: SpacecraftConfig,
    active_scenario: ScenarioConfig,
    cfg: SidebarConfig,
) -> None:
    """Fill post-simulation slew diagnostics and YAML export button inside Section 3."""
    slew_warnings = find_missing_slew_warnings(active_spacecraft, active_scenario)
    if slew_warnings:
        warn_lines = "\n".join(f"- {warning}" for warning in slew_warnings)
        slew_warning_slot.warning(
            "Enable *Auto-insert transition slews* above or add explicit slews:\n" + warn_lines,
            title="Missing transition slews detected",
            icon=":material/warning:",
        )

    with yaml_export_slot.container():
        with st.container(horizontal=True, horizontal_alignment="right"):
            st.download_button(
                "Export modified scenario as YAML",
                data=lambda: scenario_to_yaml_string(active_scenario).encode("utf-8"),
                file_name=f"{cfg.selected_preset}_custom.yaml",
                mime="text/yaml",
                on_click="ignore",
                icon=":material/download:",
                key="download_scenario_yaml",
            )


def _load_all_starter_scenarios(base_spacecraft: SpacecraftConfig, presets: dict[str, Path]) -> None:
    st.session_state.pinned_runs = []
    for preset_path in presets.values():
        preset_scenario = cached_load_scenario(str(preset_path))
        preset_result = cached_run_simulation(base_spacecraft, preset_scenario)
        st.session_state.pinned_runs.append((preset_scenario.name, preset_result))
    st.session_state.pop("compare_displayed_runs", None)


def _compare_all_solar_models(
    active_spacecraft: SpacecraftConfig,
    active_scenario: ScenarioConfig,
) -> None:
    for model_key, model_label in [
        ("cosine_3d", "3D Cosine Loss"),
        ("fixed_fraction", "Fixed Fraction"),
        ("zero_off_sun", "Zero Off-Sun"),
    ]:
        if len(st.session_state.pinned_runs) >= MAX_PINNED_RUNS:
            st.session_state.compare_limit_warn = True
            break
        model_scenario = ScenarioConfig(
            name=active_scenario.name,
            description=active_scenario.description,
            orbit=active_scenario.orbit,
            default_activity=active_scenario.default_activity,
            default_component_modes=active_scenario.default_component_modes,
            initial_soc_pct=active_scenario.initial_soc_pct,
            solar_mode=model_key,
            normalize_solar_distance=active_scenario.normalize_solar_distance,
            auto_eclipse_heaters=active_scenario.auto_eclipse_heaters,
            halt_on_breach=active_scenario.halt_on_breach,
            auto_slew=active_scenario.auto_slew,
            auto_slew_duration_sec=active_scenario.auto_slew_duration_sec,
            activities=active_scenario.activities,
            events=active_scenario.events,
        )
        model_result = cached_run_simulation(active_spacecraft, model_scenario)
        st.session_state.pinned_runs.append((f"{active_scenario.name} [{model_label}]", model_result))
    st.session_state.pop("compare_displayed_runs", None)


def _clear_pinned_runs() -> None:
    st.session_state.pinned_runs = []
    st.session_state.pop("compare_displayed_runs", None)


def _render_compare_action_buttons(
    base_spacecraft: SpacecraftConfig,
    active_spacecraft: SpacecraftConfig,
    active_scenario: ScenarioConfig,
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
                args=(base_spacecraft, presets),
            )
            st.button(
                "Compare all 3 solar models (current setup)",
                icon=":material/solar_power:",
                width="stretch",
                key="compare_solar_models_btn",
                on_click=_compare_all_solar_models,
                args=(active_spacecraft, active_scenario),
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
    all_labels = [label for label, _ in st.session_state.pinned_runs]
    filter_cols = st.columns([3, 1], vertical_alignment="bottom")
    chosen_labels = filter_cols[0].multiselect(
        "Displayed runs",
        options=all_labels,
        default=all_labels,
        filter_mode=None,
        key="compare_displayed_runs",
    )
    compare_x_mode = str(
        filter_cols[1].segmented_control(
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

    filtered_runs = [(label, result) for label, result in st.session_state.pinned_runs if label in chosen_labels]
    if filtered_runs:
        compare_key = "|".join(
            f"{label}:{config_cache_key(result.spacecraft, result.scenario)}" for label, result in filtered_runs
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
                cached_comparison_figure(filtered_runs, compare_key, compare_x_mode),
                key="compare_chart",
                alt=f"Overlaid battery SoC and solar generation comparison across {len(filtered_runs)} pinned runs",
            )


def render_compare_tab(
    base_spacecraft: SpacecraftConfig,
    active_spacecraft: SpacecraftConfig,
    active_scenario: ScenarioConfig,
    presets: dict[str, Path],
) -> None:
    """Render pinned-runs summary table and overlaid multi-run comparison plots."""
    _render_compare_action_buttons(base_spacecraft, active_spacecraft, active_scenario, presets)

    if not st.session_state.pinned_runs:
        st.info(
            "Click **Save run to comparison** in the sidebar, or use one of the quick-compare buttons "
            "(**Load all 4 starter scenarios** or **Compare all 3 solar models**).",
            title="No runs pinned yet",
            icon=":material/bookmarks:",
        )
        return

    _render_compare_results()
