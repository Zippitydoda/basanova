"""Dashboard sections for live schedule/component editing and multi-run comparison."""

from __future__ import annotations

from typing import Any

import streamlit as st

from ..dashboard_helpers import comparison_summary_df, config_cache_key
from ..models import SpacecraftConfig
from .state import (
    cached_comparison_figure,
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


def render_schedule_section(base_spacecraft: SpacecraftConfig) -> None:
    """Render Section 3 (Schedule & components) with live mission and component power editors."""
    with st.container(border=True):
        st.subheader("3. Schedule & components", icon=":material/edit_calendar:", anchor=False)
        st.caption(
            "Edit scheduled mission activities and component power draws, then apply changes to re-simulate."
        )

        with st.form("schedule_and_components_form", border=False):
            st.markdown("**Mission activity schedule**")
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


def _clear_pinned_runs() -> None:
    st.session_state.pinned_runs = []
    st.session_state.pop("compare_displayed_runs", None)


def _render_compare_results() -> None:
    all_labels = [label for label, _ in st.session_state.pinned_runs]
    filter_cols = st.columns([4, 1], vertical_alignment="bottom")
    chosen_labels = filter_cols[0].multiselect(
        "Displayed runs",
        options=all_labels,
        default=all_labels,
        filter_mode=None,
        key="compare_displayed_runs",
    )
    filter_cols[1].button(
        "Clear all pinned runs",
        icon=":material/delete_sweep:",
        width="stretch",
        key="clear_pinned_runs_btn",
        on_click=_clear_pinned_runs,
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
                cached_comparison_figure(filtered_runs, compare_key, "orbits"),
                key="compare_chart",
                alt=f"Overlaid battery SoC and solar generation comparison across {len(filtered_runs)} pinned runs",
            )


@st.fragment
def render_compare_tab() -> None:
    """Render pinned-runs summary table and overlaid multi-run comparison plots."""
    if not st.session_state.pinned_runs:
        st.info(
            "Adjust parameters and click **Save run to comparison** in the sidebar to compare "
            "multiple runs side by side.",
            title="No runs pinned yet",
            icon=":material/bookmarks:",
        )
        return

    _render_compare_results()
