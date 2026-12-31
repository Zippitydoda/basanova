"""Dashboard sections for live mission schedule editing and multi-run comparison."""

from __future__ import annotations

from typing import Any

import streamlit as st

from ..dashboard_helpers import (
    append_event_to_dataframe,
    comparison_summary_df,
    config_cache_key,
    dataframe_to_events,
)
from ..models import ActivityTemplate
from ..telemetry_utils import AUTO_COLOR_LABEL, EVENT_COLOR_PALETTE
from .cache import cached_comparison_figure
from .state import DASHBOARD_STATE, StateKeys


def _schedule_column_config(active_activities: dict[str, ActivityTemplate]) -> dict[str, Any]:
    activity_options = list(active_activities.keys())
    default_activity = (
        "imaging"
        if "imaging" in activity_options
        else (activity_options[0] if activity_options else None)
    )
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
            options=activity_options,
            default=default_activity,
            required=True,
        ),
        "color": st.column_config.SelectboxColumn(
            "Color",
            options=[AUTO_COLOR_LABEL, *EVENT_COLOR_PALETTE.keys()],
            default=AUTO_COLOR_LABEL,
            required=True,
        ),
        "label": st.column_config.TextColumn("Label", default="Custom pass"),
    }


@st.dialog("Add mission event")
def _open_add_event_dialog(active_activities: dict[str, ActivityTemplate]) -> None:
    activity_options = list(active_activities.keys())
    color_options = [AUTO_COLOR_LABEL, *EVENT_COLOR_PALETTE.keys()]

    row1 = st.columns(3)
    orbit_val = row1[0].text_input(
        "Orbit ('all', '1', '1,2', 'absolute')",
        value="all",
        key=StateKeys.ADD_EVENT_ORBIT,
    )
    start_min = row1[1].number_input(
        "Start (min)",
        min_value=0.0,
        max_value=5000.0,
        value=10.0,
        step=0.5,
        key=StateKeys.ADD_EVENT_START_MIN,
    )
    duration_min = row1[2].number_input(
        "Duration (min)",
        min_value=0.1,
        max_value=500.0,
        value=5.0,
        step=0.5,
        key=StateKeys.ADD_EVENT_DURATION_MIN,
    )

    row2 = st.columns(2)
    activity_val = row2[0].selectbox(
        "Activity",
        options=activity_options,
        filter_mode=None,
        key=StateKeys.ADD_EVENT_ACTIVITY,
    )
    color_val = row2[1].selectbox(
        "Color",
        options=color_options,
        filter_mode=None,
        key=StateKeys.ADD_EVENT_COLOR,
    )
    label_val = st.text_input(
        "Label (optional)",
        placeholder="Defaults to activity name",
        key=StateKeys.ADD_EVENT_LABEL,
    )

    if st.button(
        "Add to schedule",
        type="primary",
        icon=":material/add:",
        key=StateKeys.ADD_EVENT_SUBMIT_BTN,
    ):
        try:
            updated_df = append_event_to_dataframe(
                DASHBOARD_STATE.events_df,
                orbit=orbit_val,
                start_min=float(start_min),
                duration_min=float(duration_min),
                activity=str(activity_val or ""),
                color=str(color_val or AUTO_COLOR_LABEL),
                label=label_val,
            )
        except ValueError as exc:
            st.error(
                str(exc),
                title="Cannot add event",
                icon=":material/error:",
            )
        else:
            DASHBOARD_STATE.update_schedule(updated_df, rerun=True)


def render_schedule_section(active_activities: dict[str, ActivityTemplate]) -> None:
    """Render Section 5 (Mission schedule) with the live mission activity schedule editor."""
    DASHBOARD_STATE.prepare_schedule_editor()

    with st.container(border=True):
        st.subheader("5. Mission schedule", icon=":material/edit_calendar:", anchor=False)
        st.caption("Edit scheduled mission activities, then apply changes to re-simulate.")

        with st.form(StateKeys.SCHEDULE_FORM, border=False):
            edited_events_df = st.data_editor(
                DASHBOARD_STATE.events_df,
                num_rows="dynamic",
                hide_index=True,
                key=StateKeys.SCHEDULE_EDITOR,
                column_order=("orbit", "start_min", "duration_min", "activity", "color", "label"),
                column_config=_schedule_column_config(active_activities),
                alt="Editable mission activity schedule by orbit, start time, duration, activity, and color",
            )
            with st.container(horizontal=True, vertical_alignment="center"):
                apply_clicked = st.form_submit_button(
                    "Apply schedule edits",
                    type="primary",
                    icon=":material/check:",
                )
                add_clicked = st.form_submit_button(
                    "Add event",
                    icon=":material/add:",
                )

        if apply_clicked:
            DASHBOARD_STATE.set_schedule_error(None)
            DASHBOARD_STATE.update_schedule(
                edited_events_df,
                rerun=True,
            )
        elif add_clicked:
            try:
                dataframe_to_events(
                    edited_events_df,
                    base_events=DASHBOARD_STATE.base_scenario.events,
                )
            except ValueError as exc:
                DASHBOARD_STATE.set_schedule_error(str(exc))
            else:
                DASHBOARD_STATE.update_schedule(edited_events_df)
                _open_add_event_dialog(active_activities)

        sched_error = DASHBOARD_STATE.schedule_error
        if sched_error:
            st.error(
                sched_error,
                title="Schedule error",
                icon=":material/error:",
            )


def _render_compare_results() -> None:
    pinned_runs = DASHBOARD_STATE.pinned_runs
    all_labels = [label for label, _ in pinned_runs]
    filter_cols = st.columns([4, 1], vertical_alignment="bottom")
    chosen_labels = filter_cols[0].multiselect(
        "Displayed runs",
        options=all_labels,
        default=all_labels,
        filter_mode=None,
        key=StateKeys.COMPARE_DISPLAYED_RUNS,
    )
    filter_cols[1].button(
        "Clear all pinned runs",
        icon=":material/delete_sweep:",
        width="stretch",
        key=StateKeys.CLEAR_PINNED_RUNS_BTN,
        on_click=DASHBOARD_STATE.clear_pinned_runs,
    )

    filtered_runs = [(label, result) for label, result in pinned_runs if label in chosen_labels]
    if filtered_runs:
        compare_key = "|".join(
            f"{label}:{config_cache_key(result.spacecraft, result.scenario)}" for label, result in filtered_runs
        )
        with st.container(border=True):
            st.markdown("**Run summary table**")
            st.dataframe(
                comparison_summary_df(filtered_runs),
                hide_index=True,
                key=StateKeys.COMPARE_SUMMARY_DF,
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
                key=StateKeys.COMPARE_CHART,
                alt=f"Overlaid battery SoC and solar generation comparison across {len(filtered_runs)} pinned runs",
            )


@st.fragment
def render_compare_tab() -> None:
    """Render pinned-runs summary table and overlaid multi-run comparison plots."""
    if not DASHBOARD_STATE.pinned_runs:
        st.info(
            "Adjust parameters and click **Save run to comparison** in the sidebar to compare "
            "multiple runs side by side.",
            title="No runs pinned yet",
            icon=":material/bookmarks:",
        )
        return

    _render_compare_results()
