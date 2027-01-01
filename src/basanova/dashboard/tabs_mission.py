"""Dashboard sections for live mission schedule editing and multi-run comparison."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from ..dashboard_helpers import (
    NewEventInput,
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
    color_hex_to_label,
    default_activity_color,
    normalize_color_value,
)
from .cache import active_theme_type, cached_comparison_figure
from .state import DASHBOARD_STATE, StateKeys


_COLOR_OPTION_BADGES: dict[str, str] = {
    "Cyan": "🔵",
    "Sky": "🔵",
    "Blue": "🔵",
    "Indigo": "🔵",
    "Teal": "🟢",
    "Emerald": "🟢",
    "Green": "🟢",
    "Lime": "🟢",
    "Mint": "🟢",
    "Amber": "🟡",
    "Orange": "🟠",
    "Peach": "🟠",
    "Coral": "🔴",
    "Rose": "🔴",
    "Red": "🔴",
    "Magenta": "🟣",
    "Fuchsia": "🟣",
    "Purple": "🟣",
    "Violet": "🟣",
}


def _format_color_option(color_opt: Any) -> str:
    label = str(color_opt)
    badge = _COLOR_OPTION_BADGES.get(label, "⚪")
    return f"{badge} {label}"


def _activity_default_color_label(
    act_name: str,
    active_activities: dict[str, ActivityTemplate],
) -> str:
    template = active_activities.get(act_name)
    template_hex = normalize_color_value(template.color) if template is not None else None
    resolved_hex = template_hex or default_activity_color(act_name)
    label = color_hex_to_label(resolved_hex)
    return label if label in EVENT_COLOR_PALETTE else "Blue"


def _resolve_display_color_label(
    row: pd.Series,
    active_activities: dict[str, ActivityTemplate],
) -> str:
    raw_color = row.get("color")
    if raw_color is not None and not pd.isna(raw_color):
        try:
            explicit_hex = normalize_color_value(str(raw_color))
        except ValueError:
            explicit_hex = None
        if explicit_hex is not None:
            label = color_hex_to_label(explicit_hex)
            if label in EVENT_COLOR_PALETTE:
                return label
    raw_act = row.get("activity")
    act_name = str(raw_act).strip() if raw_act is not None and not pd.isna(raw_act) else ""
    return _activity_default_color_label(act_name, active_activities)


def _prepare_schedule_display_df(
    events_df: pd.DataFrame,
    active_activities: dict[str, ActivityTemplate],
) -> pd.DataFrame:
    display_df = events_df.copy()
    if display_df.empty:
        return display_df
    display_df["color"] = [
        _resolve_display_color_label(row, active_activities)
        for _, row in display_df.iterrows()
    ]
    return display_df


def _reconcile_schedule_colors(
    edited_df: pd.DataFrame,
    original_df: pd.DataFrame,
    active_activities: dict[str, ActivityTemplate],
) -> pd.DataFrame:
    """Preserve smart-follow defaults when a row's activity changes without an explicit color override."""
    reconciled = edited_df.copy()
    if reconciled.empty:
        return reconciled
    resolved_colors: list[str] = []
    for idx in range(len(reconciled)):
        new_act = str(reconciled.iloc[idx].get("activity", "")).strip()
        chosen_color = str(reconciled.iloc[idx].get("color", "")).strip()
        new_default = _activity_default_color_label(new_act, active_activities)

        if idx < len(original_df):
            orig_act = str(original_df.iloc[idx].get("activity", "")).strip()
            orig_color = str(original_df.iloc[idx].get("color", AUTO_COLOR_LABEL)).strip()
            orig_default = _activity_default_color_label(orig_act, active_activities)
            if new_act != orig_act and chosen_color == orig_default:
                resolved_colors.append(AUTO_COLOR_LABEL)
                continue
            if orig_color == AUTO_COLOR_LABEL and chosen_color == new_default:
                resolved_colors.append(AUTO_COLOR_LABEL)
                continue

        resolved_colors.append(chosen_color or AUTO_COLOR_LABEL)
    reconciled["color"] = resolved_colors
    return reconciled


def _schedule_column_config(active_activities: dict[str, ActivityTemplate]) -> dict[str, Any]:
    activity_options = list(active_activities.keys())
    default_activity = (
        "imaging"
        if "imaging" in activity_options
        else (activity_options[0] if activity_options else None)
    )
    default_color = (
        _activity_default_color_label(default_activity, active_activities)
        if default_activity is not None
        else "Blue"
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
            options=list(EVENT_COLOR_PALETTE.keys()),
            default=default_color,
            format_func=_format_color_option,
            required=True,
        ),
        "label": st.column_config.TextColumn("Label", default="Custom pass"),
    }


@st.dialog("Add mission event")
def _open_add_event_dialog(active_activities: dict[str, ActivityTemplate]) -> None:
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
    activity_val = str(
        row2[0].selectbox(
            "Activity",
            options=list(active_activities.keys()),
            filter_mode=None,
            key=StateKeys.ADD_EVENT_ACTIVITY,
        )
        or ""
    )
    act_default_color = _activity_default_color_label(activity_val, active_activities)
    palette_names = list(EVENT_COLOR_PALETTE.keys())
    color_val = str(
        row2[1].selectbox(
            "Color",
            options=palette_names,
            index=palette_names.index(act_default_color) if act_default_color in palette_names else 0,
            format_func=_format_color_option,
            filter_mode=None,
            key=StateKeys.ADD_EVENT_COLOR,
        )
        or act_default_color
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
                NewEventInput(
                    orbit=orbit_val,
                    start_min=float(start_min),
                    duration_min=float(duration_min),
                    activity=activity_val,
                    color=AUTO_COLOR_LABEL if color_val == act_default_color else color_val,
                    label=label_val,
                ),
            )
        except ValueError as exc:
            st.error(
                str(exc),
                title="Cannot add event",
                icon=":material/error:",
            )
        else:
            DASHBOARD_STATE.push_notice(
                f"Added '{label_val.strip() or activity_val.strip()}' to mission schedule."
            )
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


def render_schedule_section(active_activities: dict[str, ActivityTemplate]) -> None:
    """Render Section 5 (Mission schedule) with the live mission activity schedule editor."""
    DASHBOARD_STATE.prepare_schedule_editor()
    for notice_msg in DASHBOARD_STATE.pop_notices():
        st.toast(notice_msg, icon=":material/check_circle:")

    with st.container(border=True):
        st.subheader("5. Mission schedule", icon=":material/edit_calendar:", anchor=False)
        st.caption("Edit scheduled mission activities, then apply changes to re-simulate.")

        if DASHBOARD_STATE.events_df.empty:
            st.info(
                "No scheduled events — spacecraft stays in sun-pointing charging mode. "
                "Click **Add event** to schedule a pass.",
                icon=":material/wb_sunny:",
            )

        with st.form(StateKeys.SCHEDULE_FORM, border=False):
            edited_events_df = st.data_editor(
                _prepare_schedule_display_df(DASHBOARD_STATE.events_df, active_activities),
                num_rows="fixed",
                hide_index=True,
                key=DASHBOARD_STATE.schedule_editor_key,
                column_order=(
                    "activity",
                    "orbit",
                    "start_min",
                    "duration_min",
                    "color",
                    "label",
                ),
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

        cleaned_events_df = _reconcile_schedule_colors(
            edited_events_df,
            DASHBOARD_STATE.events_df,
            active_activities,
        )
        if apply_clicked:
            DASHBOARD_STATE.set_schedule_error(None)
            DASHBOARD_STATE.push_notice("Mission schedule applied.")
            DASHBOARD_STATE.update_schedule(
                cleaned_events_df,
                rerun=True,
            )
        elif add_clicked:
            try:
                dataframe_to_events(
                    cleaned_events_df,
                    base_events=DASHBOARD_STATE.base_scenario.events,
                )
            except ValueError as exc:
                DASHBOARD_STATE.set_schedule_error(str(exc))
            else:
                DASHBOARD_STATE.update_schedule(cleaned_events_df)
                _open_add_event_dialog(active_activities)

        sched_error = DASHBOARD_STATE.schedule_error
        if sched_error:
            st.error(
                sched_error,
                title="Schedule error",
                icon=":material/error:",
            )

        delete_disabled = DASHBOARD_STATE.events_df.empty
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
