"""Main-page Section 4 for viewing, creating, editing, deleting, and resetting activity definitions."""

from __future__ import annotations

from functools import partial

import streamlit as st

from ..dashboard_helpers import (
    activities_to_summary_dataframe,
    delete_activity_template,
    upsert_activity_template,
)
from ..models import ActivityTemplate, ComponentSpec, SpacecraftConfig
from .state import (
    ACTIVITY_STATE,
    COMPONENT_STATE,
    DASHBOARD_STATE,
    DEFAULT_COMPONENT_MODE_OPTION,
    StateKeys,
)

POINTING_OPTIONS = ("sun", "nadir", "ground_target", "off_sun", "slew")
BORESIGHT_OPTIONS = ("panel", "camera", "antenna")


def _format_component_mode_option(mode_opt: str, *, spec: ComponentSpec) -> str:
    if mode_opt == DEFAULT_COMPONENT_MODE_OPTION:
        return f"(default: {spec.default_mode} · {spec.power_for_mode(spec.default_mode):g} W)"
    return f"{mode_opt} ({spec.power_for_mode(mode_opt):g} W)"


def _render_component_mode_overrides(
    active_components: dict[str, ComponentSpec],
    *,
    key_prefix: str = StateKeys.ACTIVITY_COMP_MODE_PREFIX,
) -> dict[str, str]:
    st.markdown("**Component mode overrides**")
    st.caption("Leave on default to use each component's baseline mode from Section 3.")

    selected_modes: dict[str, str] = {}
    with st.grid(3, min_column_width=220):
        for comp_name, comp in active_components.items():
            chosen = st.selectbox(
                comp_name,
                options=[DEFAULT_COMPONENT_MODE_OPTION, *comp.modes.keys()],
                format_func=partial(_format_component_mode_option, spec=comp),
                filter_mode=None,
                key=f"{key_prefix}{comp_name}",
            )
            if chosen and chosen != DEFAULT_COMPONENT_MODE_OPTION:
                selected_modes[comp_name] = str(chosen)
    return selected_modes


@st.dialog("Add activity")
def _open_add_activity_dialog(
    active_activities: dict[str, ActivityTemplate],
    active_components: dict[str, ComponentSpec],
) -> None:
    row1 = st.columns(2)
    name_val = row1[0].text_input(
        "Activity name",
        key=StateKeys.ADD_ACT_NAME,
        placeholder="e.g. science_burst",
    )
    desc_val = row1[1].text_input(
        "Description",
        key=StateKeys.ADD_ACT_DESCRIPTION,
        placeholder="Brief description of attitude and payload profile",
    )

    row2 = st.columns(3)
    pointing_val = row2[0].selectbox(
        "Pointing",
        options=list(POINTING_OPTIONS),
        filter_mode=None,
        key=StateKeys.ADD_ACT_POINTING,
    )
    boresight_val = row2[1].selectbox(
        "Boresight",
        options=list(BORESIGHT_OPTIONS),
        filter_mode=None,
        key=StateKeys.ADD_ACT_BORESIGHT,
    )
    off_sun_val = row2[2].number_input(
        "Off-sun angle (°)",
        min_value=0.0,
        max_value=180.0,
        value=0.0,
        step=1.0,
        help="Used when pointing is 'off_sun'",
        key=StateKeys.ADD_ACT_OFF_SUN_DEG,
    )

    selected_modes = _render_component_mode_overrides(
        active_components,
        key_prefix=StateKeys.ADD_ACT_COMP_MODE_PREFIX,
    )

    if st.button(
        "Create activity",
        type="primary",
        icon=":material/add:",
        key=StateKeys.ADD_ACT_SUBMIT_BTN,
    ):
        template = ActivityTemplate(
            name=name_val.strip(),
            pointing=str(pointing_val),
            boresight=str(boresight_val),
            component_modes=selected_modes,
            off_sun_deg=float(off_sun_val),
            description=desc_val.strip(),
            color=None,
        )
        try:
            updated_activities = upsert_activity_template(
                active_activities,
                active_components,
                original_name=None,
                template=template,
            )
        except ValueError as exc:
            st.error(
                str(exc),
                title="Cannot add activity",
                icon=":material/error:",
            )
        else:
            ACTIVITY_STATE.record_save(
                updated_activities,
                original_name=None,
                saved_name=template.name,
                baseline_default_activity=DASHBOARD_STATE.base_scenario.default_activity,
            )
            DASHBOARD_STATE.push_notice(f"Created activity '{template.name}'.")
            st.rerun()


def _commit_activity_save(
    selected: str,
    active_activities: dict[str, ActivityTemplate],
    active_components: dict[str, ComponentSpec],
    template: ActivityTemplate,
) -> None:
    try:
        updated_activities = upsert_activity_template(
            active_activities,
            active_components,
            original_name=selected,
            template=template,
        )
    except ValueError as exc:
        ACTIVITY_STATE.record_error(str(exc))
    else:
        ACTIVITY_STATE.record_save(
            updated_activities,
            original_name=selected,
            saved_name=template.name,
            baseline_default_activity=DASHBOARD_STATE.base_scenario.default_activity,
        )
        DASHBOARD_STATE.push_notice(f"Saved activity '{template.name}'.")
        st.rerun()


def _render_activity_form(
    selected: str,
    active_activities: dict[str, ActivityTemplate],
    active_components: dict[str, ComponentSpec],
) -> None:
    with st.form(StateKeys.ACTIVITY_FORM, border=False):
        row1 = st.columns(2)
        name_val = row1[0].text_input(
            "Activity name",
            key=StateKeys.ACTIVITY_NAME,
            placeholder="e.g. science_burst",
        )
        desc_val = row1[1].text_input(
            "Description",
            key=StateKeys.ACTIVITY_DESCRIPTION,
            placeholder="Brief description of attitude and payload profile",
        )

        row2 = st.columns(3)
        pointing_val = row2[0].selectbox(
            "Pointing",
            options=list(POINTING_OPTIONS),
            filter_mode=None,
            key=StateKeys.ACTIVITY_POINTING,
        )
        boresight_val = row2[1].selectbox(
            "Boresight",
            options=list(BORESIGHT_OPTIONS),
            filter_mode=None,
            key=StateKeys.ACTIVITY_BORESIGHT,
        )
        off_sun_val = row2[2].number_input(
            "Off-sun angle (°)",
            min_value=0.0,
            max_value=180.0,
            step=1.0,
            help="Used when pointing is 'off_sun'",
            key=StateKeys.ACTIVITY_OFF_SUN_DEG,
        )

        selected_modes = _render_component_mode_overrides(active_components)

        with st.container(horizontal=True, vertical_alignment="center"):
            save_clicked = st.form_submit_button(
                "Save activity",
                type="primary",
                icon=":material/check:",
            )
            add_clicked = st.form_submit_button(
                "Add activity",
                icon=":material/add:",
            )

    if save_clicked:
        existing_color = active_activities[selected].color if selected in active_activities else None
        template = ActivityTemplate(
            name=name_val.strip(),
            pointing=str(pointing_val),
            boresight=str(boresight_val),
            component_modes=selected_modes,
            off_sun_deg=float(off_sun_val),
            description=desc_val.strip(),
            color=existing_color,
        )
        _commit_activity_save(selected, active_activities, active_components, template)
    elif add_clicked:
        ACTIVITY_STATE.clear_error()
        _open_add_activity_dialog(active_activities, active_components)


def _render_activity_actions(
    selected: str,
    active_activities: dict[str, ActivityTemplate],
    base_spacecraft: SpacecraftConfig,
) -> None:
    protected_default = ACTIVITY_STATE.resolve_default_activity(
        DASHBOARD_STATE.base_scenario.default_activity
    )
    is_protected = selected == protected_default
    delete_disabled = is_protected or not selected
    if is_protected:
        delete_help = (
            f"'{protected_default}' is the scenario's baseline default activity and cannot be deleted."
        )
    else:
        delete_help = f"Delete activity '{selected}'."

    with st.container(horizontal=True, vertical_alignment="center"):
        if st.button(
            "Delete activity",
            icon=":material/delete:",
            disabled=delete_disabled,
            help=delete_help,
            key=StateKeys.DELETE_ACTIVITY_BTN,
        ):
            try:
                updated_activities = delete_activity_template(
                    active_activities,
                    selected,
                    protected_names={protected_default},
                )
            except ValueError as exc:
                ACTIVITY_STATE.record_error(str(exc))
            else:
                ACTIVITY_STATE.record_delete(
                    updated_activities,
                    deleted_name=selected,
                )
                DASHBOARD_STATE.push_notice(f"Deleted activity '{selected}'.")
                st.rerun()

        st.button(
            "Reset activities to YAML defaults",
            icon=":material/restart_alt:",
            key=StateKeys.RESET_ACTIVITIES_BTN,
            on_click=ACTIVITY_STATE.reset_to_yaml,
            args=(base_spacecraft,),
        )


def render_activity_definitions_section(base_spacecraft: SpacecraftConfig) -> None:
    """Render Section 4 (Activity definitions) with summary table, editor form, and reset controls."""
    for warning_msg in ACTIVITY_STATE.pop_warnings():
        st.toast(warning_msg, icon=":material/warning:")
    for notice_msg in DASHBOARD_STATE.pop_notices():
        st.toast(notice_msg, icon=":material/check_circle:")

    active_activities = ACTIVITY_STATE.active_activities(base_spacecraft)
    active_components = COMPONENT_STATE.active_components(base_spacecraft)

    with st.container(border=True):
        st.subheader(
            "4. Activity definitions",
            icon=":material/playlist_add_check:",
            anchor=False,
        )
        st.caption(
            "Define reusable spacecraft attitude profiles and subsystem mode overrides. "
            "Edits persist across scenario preset switches until reset."
        )

        st.dataframe(
            activities_to_summary_dataframe(active_activities, active_components),
            hide_index=True,
            key=StateKeys.ACTIVITY_SUMMARY_DF,
            alt=(
                "Summary of spacecraft activity definitions listing pointing mode, boresight, "
                "off-sun angle, component mode overrides, sunlit and eclipse loads in watts, and description"
            ),
        )

        ACTIVITY_STATE.sync_selector(active_activities)
        selector_options = list(active_activities.keys())
        selected = str(
            st.selectbox(
                "Activity to edit",
                options=selector_options,
                filter_mode=None,
                key=StateKeys.ACTIVITY_SELECTOR,
                on_change=ACTIVITY_STATE.clear_error,
            )
            or selector_options[0]
        )
        ACTIVITY_STATE.sync_editor_fields(selected, active_activities, active_components)

        _render_activity_form(selected, active_activities, active_components)

        act_error = ACTIVITY_STATE.error
        if act_error:
            st.error(
                act_error,
                title="Activity definition error",
                icon=":material/error:",
            )

        _render_activity_actions(selected, active_activities, base_spacecraft)
