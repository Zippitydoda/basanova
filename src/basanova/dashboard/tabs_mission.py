"""Dashboard sections for live mission schedule editing and multi-run comparison."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

from ..dashboard_helpers import (
    append_event_to_dataframe,
    comparison_summary_df,
    config_cache_key,
    dataframe_to_events,
    delete_events_from_dataframe,
)
from ..models import ActivityTemplate
from ..telemetry_utils import (
    AUTO_COLOR_LABEL,
    EVENT_COLOR_PALETTE,
    default_activity_color,
    normalize_color_value,
)
from .cache import active_theme_type, cached_comparison_figure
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
            display_label = label_val.strip() or str(activity_val or "").strip()
            DASHBOARD_STATE.push_notice(f"Added '{display_label}' to mission schedule.")
            DASHBOARD_STATE.update_schedule(updated_df, rerun=True)


def _format_event_option(idx: int, *, events_df: pd.DataFrame) -> str:
    row = events_df.iloc[idx]
    act = str(row.get("activity", "")).strip()
    orb = str(row.get("orbit", "all")).strip()
    start = float(row.get("start_min", 0.0))
    dur = float(row.get("duration_min", 0.0))
    label = str(row.get("label", "")).strip()
    suffix = f" · {label}" if label and label != act else ""
    return f"#{idx + 1} · {act} · orbit {orb} · {start:g}–{start + dur:g} min{suffix}"


@st.dialog("Delete mission events")
def _open_delete_event_dialog() -> None:
    events_df = DASHBOARD_STATE.events_df
    selected_indices = st.multiselect(
        "Events to delete",
        options=list(range(len(events_df))),
        format_func=lambda idx: _format_event_option(idx, events_df=events_df),
        filter_mode=None,
        key=StateKeys.DEL_EVENT_INDICES,
    )

    if st.button(
        "Delete selected",
        type="primary",
        icon=":material/delete:",
        key=StateKeys.DEL_EVENT_SUBMIT_BTN,
    ):
        try:
            updated_df = delete_events_from_dataframe(events_df, selected_indices)
        except ValueError as exc:
            st.error(
                str(exc),
                title="Cannot delete event",
                icon=":material/error:",
            )
        else:
            count = len(selected_indices)
            noun = "event" if count == 1 else "events"
            DASHBOARD_STATE.push_notice(f"Deleted {count} {noun} from mission schedule.")
            DASHBOARD_STATE.update_schedule(updated_df, rerun=True)


def _schedule_color_overrides(events_df: pd.DataFrame) -> dict[str, str]:
    """Return the first explicit (non-Auto) hex color chosen per activity in the schedule table."""
    overrides: dict[str, str] = {}
    if events_df is None or events_df.empty:
        return overrides
    if "activity" not in events_df.columns or "color" not in events_df.columns:
        return overrides
    for _, row in events_df.iterrows():
        raw_act = row.get("activity")
        if raw_act is None or pd.isna(raw_act):
            continue
        act_name = str(raw_act).strip()
        if not act_name or act_name in overrides:
            continue
        raw_color = row.get("color")
        if raw_color is None or pd.isna(raw_color):
            continue
        try:
            hex_color = normalize_color_value(str(raw_color))
        except ValueError:
            continue
        if hex_color is not None:
            overrides[act_name] = hex_color
    return overrides


def _render_activity_color_swatches(
    active_activities: dict[str, ActivityTemplate],
    events_df: pd.DataFrame,
) -> None:
    if not active_activities:
        return
    schedule_overrides = _schedule_color_overrides(events_df)
    chips: list[str] = []
    for name, template in active_activities.items():
        color_hex = (
            schedule_overrides.get(name)
            or normalize_color_value(template.color)
            or default_activity_color(name)
        )
        safe_color = html.escape(color_hex, quote=True)
        safe_name = html.escape(name)
        chips.append(
            '<span style="display:inline-flex;align-items:center;gap:6px;'
            "padding:2px 8px;border-radius:999px;font-size:0.8rem;line-height:1.4;"
            'border:1px solid rgba(128,128,128,0.28);">'
            f'<span style="width:10px;height:10px;border-radius:50%;'
            f'background:{safe_color};display:inline-block;flex-shrink:0;"></span>'
            f"<span>{safe_name}</span></span>"
        )
    st.html(
        '<div style="display:flex;flex-wrap:wrap;gap:6px;margin:2px 0 6px 0;" '
        'aria-label="Activity colors">'
        + "".join(chips)
        + "</div>"
    )


def _render_color_palette_popover() -> None:
    with st.popover("Color palette", icon=":material/palette:"):
        st.caption("Preview of available colors for the schedule Color column.")
        chips = [
            (
                '<span style="display:inline-flex;align-items:center;gap:6px;'
                "padding:2px 8px;border-radius:999px;font-size:0.8rem;line-height:1.4;"
                'border:1px solid rgba(128,128,128,0.28);">'
                f'<span style="width:10px;height:10px;border-radius:50%;'
                f'background:{html.escape(hex_val, quote=True)};'
                f'display:inline-block;flex-shrink:0;"></span>'
                f"<span>{html.escape(name)}</span></span>"
            )
            for name, hex_val in EVENT_COLOR_PALETTE.items()
        ]
        st.html(
            '<div style="display:flex;flex-wrap:wrap;gap:6px;" '
            'aria-label="Schedule event color palette">'
            + "".join(chips)
            + "</div>"
        )


def render_schedule_section(active_activities: dict[str, ActivityTemplate]) -> None:
    """Render Section 5 (Mission schedule) with the live mission activity schedule editor."""
    DASHBOARD_STATE.prepare_schedule_editor()
    for notice_msg in DASHBOARD_STATE.pop_notices():
        st.toast(notice_msg, icon=":material/check_circle:")

    with st.container(border=True):
        st.subheader("5. Mission schedule", icon=":material/edit_calendar:", anchor=False)
        st.caption("Edit scheduled mission activities, then apply changes to re-simulate.")
        _render_activity_color_swatches(active_activities, DASHBOARD_STATE.events_df)

        if DASHBOARD_STATE.events_df.empty:
            st.info(
                "No scheduled events — spacecraft stays in sun-pointing charging mode. "
                "Click **Add event** to schedule a pass.",
                icon=":material/wb_sunny:",
            )

        with st.form(StateKeys.SCHEDULE_FORM, border=False):
            edited_events_df = st.data_editor(
                DASHBOARD_STATE.events_df,
                num_rows="fixed",
                hide_index=True,
                key=DASHBOARD_STATE.schedule_editor_key,
                column_order=("activity", "orbit", "start_min", "duration_min", "color", "label"),
                column_config=_schedule_column_config(active_activities),
                alt="Editable mission activity schedule by activity, orbit, start time, duration, color, and label",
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
            DASHBOARD_STATE.push_notice("Mission schedule applied.")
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

        delete_disabled = DASHBOARD_STATE.events_df.empty
        with st.container(horizontal=True, vertical_alignment="center"):
            if st.button(
                "Delete event",
                icon=":material/delete:",
                disabled=delete_disabled,
                help=(
                    "No scheduled events to delete."
                    if delete_disabled
                    else "Delete one or more scheduled mission events."
                ),
                key=StateKeys.DELETE_EVENT_BTN,
            ):
                _open_delete_event_dialog()
            _render_color_palette_popover()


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
                cached_comparison_figure(
                    filtered_runs,
                    compare_key,
                    "orbits",
                    theme=active_theme_type(),
                ),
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
