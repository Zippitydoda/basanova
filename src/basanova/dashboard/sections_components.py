"""Main-page Section 3 for editing, resetting, and exporting the spacecraft component spec."""

from __future__ import annotations

from typing import Any

import streamlit as st

from ..dashboard_helpers import (
    NewModeInput,
    append_mode_to_component_dataframe,
    append_new_component_to_dataframe,
    default_new_component_modes_df,
    delete_component_from_dataframe,
    delete_mode_from_dataframe,
    resolve_component_table_edits,
    spacecraft_to_yaml,
)
from ..models import SpacecraftConfig
from .state import (
    ACTIVITY_STATE,
    COMPONENT_STATE,
    DASHBOARD_STATE,
    StateKeys,
    reset_components_to_yaml,
)

ADD_ACTION_NEW = "New component"
ADD_ACTION_MODE = "Add mode to existing"
DEL_ACTION_COMP = "Delete component"
DEL_ACTION_MODE = "Delete mode"


def _component_column_config() -> dict[str, Any]:
    return {
        "component": st.column_config.TextColumn("Component", required=True),
        "mode": st.column_config.TextColumn("Mode", required=True),
        "watts": st.column_config.NumberColumn(
            "Power draw (W)",
            min_value=0.0,
            step=1.0,
            format="%.1f",
            required=True,
        ),
        "is_default": st.column_config.CheckboxColumn("Default mode", default=False),
        "is_eclipse": st.column_config.CheckboxColumn("Eclipse mode", default=False),
        "notes": st.column_config.TextColumn("Notes", default=""),
    }


def _new_component_modes_column_config() -> dict[str, Any]:
    return {
        "mode": st.column_config.TextColumn("Mode", required=True),
        "watts": st.column_config.NumberColumn(
            "Power draw (W)",
            min_value=0.0,
            step=1.0,
            format="%.1f",
            required=True,
        ),
        "is_default": st.column_config.CheckboxColumn("Default mode", default=False),
        "is_eclipse": st.column_config.CheckboxColumn("Eclipse mode", default=False),
    }


def _render_new_component_dialog_fields() -> tuple[str, str, Any]:
    component_name = st.text_input(
        "Component name",
        placeholder="e.g. star_tracker_2",
        key=StateKeys.ADD_COMP_NAME,
    )
    notes = st.text_input(
        "Notes (optional)",
        placeholder="What this subsystem does",
        key=StateKeys.ADD_COMP_NOTES,
    )
    modes_df = st.data_editor(
        default_new_component_modes_df(),
        num_rows="dynamic",
        hide_index=True,
        key=StateKeys.ADD_COMP_MODES_EDITOR,
        column_order=("mode", "watts", "is_default", "is_eclipse"),
        column_config=_new_component_modes_column_config(),
        alt="Starter operating modes and power draw in watts for the new spacecraft component",
    )
    return component_name, notes, modes_df


def _render_add_mode_dialog_fields(
    existing_components: list[str],
) -> tuple[str, str, float, bool, bool]:
    target_component = st.selectbox(
        "Component",
        options=existing_components,
        filter_mode=None,
        key=StateKeys.ADD_MODE_COMPONENT,
    )
    mode_name = st.text_input(
        "Mode name",
        placeholder="e.g. boost",
        key=StateKeys.ADD_MODE_NAME,
    )
    watts = st.number_input(
        "Power draw (W)",
        min_value=0.0,
        max_value=500.0,
        value=10.0,
        step=1.0,
        key=StateKeys.ADD_MODE_WATTS,
    )
    with st.container(horizontal=True):
        is_default = st.checkbox("Set as default mode", key=StateKeys.ADD_MODE_IS_DEFAULT)
        is_eclipse = st.checkbox("Set as eclipse mode", key=StateKeys.ADD_MODE_IS_ECLIPSE)
    return str(target_component), mode_name, float(watts), is_default, is_eclipse


def _build_added_component_df(
    new_fields: tuple[str, str, Any] | None,
    mode_fields: tuple[str, str, float, bool, bool] | None,
) -> Any:
    if new_fields is not None:
        comp_name, notes, modes_df = new_fields
        return append_new_component_to_dataframe(
            DASHBOARD_STATE.comp_df,
            component_name=comp_name,
            notes=notes,
            modes_df=modes_df,
        )
    assert mode_fields is not None
    target_comp, mode_name, watts, is_default, is_eclipse = mode_fields
    return append_mode_to_component_dataframe(
        DASHBOARD_STATE.comp_df,
        NewModeInput(
            component_name=target_comp,
            mode_name=mode_name,
            watts=watts,
            is_default=is_default,
            is_eclipse=is_eclipse,
        ),
    )


@st.dialog("Add spacecraft component")
def _open_add_component_dialog(base_spacecraft: SpacecraftConfig) -> None:
    action = st.segmented_control(
        "What would you like to add?",
        options=[ADD_ACTION_NEW, ADD_ACTION_MODE],
        default=ADD_ACTION_NEW,
        required=True,
        key=StateKeys.ADD_COMP_ACTION,
    )

    if action == ADD_ACTION_NEW:
        new_fields = _render_new_component_dialog_fields()
        mode_fields = None
    else:
        existing_components = list(COMPONENT_STATE.active_components(base_spacecraft).keys())
        new_fields = None
        mode_fields = _render_add_mode_dialog_fields(existing_components)

    if st.button(
        "Add to spacecraft",
        type="primary",
        icon=":material/add:",
        key=StateKeys.ADD_COMP_SUBMIT_BTN,
    ):
        try:
            updated_df = _build_added_component_df(new_fields, mode_fields)
            resolution = resolve_component_table_edits(
                updated_df,
                base_spacecraft,
                active_activities=ACTIVITY_STATE.active_activities(base_spacecraft),
            )
        except ValueError as exc:
            st.error(
                str(exc),
                title="Cannot add component",
                icon=":material/error:",
            )
        else:
            COMPONENT_STATE.record_update(resolution=resolution)
            ACTIVITY_STATE.sync_after_component_edit(resolution.activities)
            if new_fields is not None:
                DASHBOARD_STATE.push_notice(f"Added component '{new_fields[0].strip()}'.")
            else:
                assert mode_fields is not None
                DASHBOARD_STATE.push_notice(
                    f"Added mode '{mode_fields[1].strip()}' to '{mode_fields[0].strip()}'."
                )
            st.rerun()


@st.dialog("Delete spacecraft component")
def _open_delete_component_dialog(base_spacecraft: SpacecraftConfig) -> None:
    active_components = COMPONENT_STATE.active_components(base_spacecraft)
    component_names = list(active_components.keys())
    action = st.segmented_control(
        "What would you like to delete?",
        options=[DEL_ACTION_COMP, DEL_ACTION_MODE],
        default=DEL_ACTION_COMP,
        required=True,
        key=StateKeys.DEL_COMP_ACTION,
    )

    if action == DEL_ACTION_COMP:
        target_comp = str(
            st.selectbox(
                "Component to delete",
                options=component_names,
                filter_mode=None,
                key=StateKeys.DEL_COMP_NAME,
            )
            or ""
        )
        target_mode = ""
    else:
        target_comp = str(
            st.selectbox(
                "Component",
                options=component_names,
                filter_mode=None,
                key=StateKeys.DEL_MODE_COMPONENT,
            )
            or ""
        )
        mode_options = list(active_components[target_comp].modes.keys()) if target_comp in active_components else []
        target_mode = str(
            st.selectbox(
                "Mode to delete",
                options=mode_options,
                filter_mode=None,
                key=StateKeys.DEL_MODE_NAME,
            )
            or ""
        )

    if st.button(
        "Delete from spacecraft",
        type="primary",
        icon=":material/delete:",
        key=StateKeys.DEL_COMP_SUBMIT_BTN,
    ):
        try:
            updated_df = (
                delete_component_from_dataframe(DASHBOARD_STATE.comp_df, component_name=target_comp)
                if action == DEL_ACTION_COMP
                else delete_mode_from_dataframe(
                    DASHBOARD_STATE.comp_df,
                    component_name=target_comp,
                    mode_name=target_mode,
                )
            )
            resolution = resolve_component_table_edits(
                updated_df,
                base_spacecraft,
                active_activities=ACTIVITY_STATE.active_activities(base_spacecraft),
            )
        except ValueError as exc:
            st.error(
                str(exc),
                title="Cannot delete component",
                icon=":material/error:",
            )
        else:
            COMPONENT_STATE.record_update(resolution=resolution)
            ACTIVITY_STATE.sync_after_component_edit(resolution.activities)
            notice = (
                f"Deleted component '{target_comp}'."
                if action == DEL_ACTION_COMP
                else f"Deleted mode '{target_mode}' from '{target_comp}'."
            )
            DASHBOARD_STATE.push_notice(notice)
            st.rerun()


def render_component_spec_section(base_spacecraft: SpacecraftConfig) -> Any:
    """Render Section 3 (Spacecraft component spec) and return a slot for the YAML download button."""
    for warning_msg in COMPONENT_STATE.prepare_editor():
        st.toast(warning_msg, icon=":material/warning:")
    for notice_msg in DASHBOARD_STATE.pop_notices():
        st.toast(notice_msg, icon=":material/check_circle:")

    with st.container(border=True):
        st.subheader(
            "3. Spacecraft component spec",
            icon=":material/memory:",
            anchor=False,
        )
        st.caption(
            "Add, rename, edit, or delete spacecraft components and operating modes. "
            "Edits persist across scenario preset switches until reset."
        )

        with st.form(StateKeys.COMPONENT_FORM, border=False):
            edited_components_df = st.data_editor(
                DASHBOARD_STATE.comp_df,
                num_rows="fixed",
                hide_index=True,
                key=COMPONENT_STATE.editor_key,
                column_order=("component", "mode", "watts", "is_default", "is_eclipse", "notes"),
                column_config=_component_column_config(),
                alt=(
                    "Editable spacecraft component power specification listing subsystem, "
                    "operating mode, power draw in watts, default mode, eclipse mode, and notes"
                ),
            )
            with st.container(horizontal=True, vertical_alignment="center"):
                apply_clicked = st.form_submit_button(
                    "Apply component edits",
                    type="primary",
                    icon=":material/check:",
                )
                add_clicked = st.form_submit_button(
                    "Add component",
                    icon=":material/add:",
                )

        if apply_clicked or add_clicked:
            try:
                resolution = resolve_component_table_edits(
                    edited_components_df,
                    base_spacecraft,
                    active_activities=ACTIVITY_STATE.active_activities(base_spacecraft),
                )
            except ValueError as exc:
                COMPONENT_STATE.record_update(error=str(exc))
            else:
                COMPONENT_STATE.record_update(resolution=resolution)
                ACTIVITY_STATE.sync_after_component_edit(resolution.activities)
                if apply_clicked:
                    DASHBOARD_STATE.push_notice("Component specification applied.")
                    st.rerun()
                else:
                    _open_add_component_dialog(base_spacecraft)

        comp_error = COMPONENT_STATE.error
        if comp_error:
            st.error(
                comp_error,
                title="Component specification error",
                icon=":material/error:",
            )

        delete_disabled = len(DASHBOARD_STATE.comp_df) <= 1
        with st.container(horizontal=True, vertical_alignment="center"):
            if st.button(
                "Delete component",
                icon=":material/delete:",
                disabled=delete_disabled,
                help=(
                    "At least one spacecraft component mode is required."
                    if delete_disabled
                    else "Delete a spacecraft component or operating mode."
                ),
                key=StateKeys.DELETE_COMPONENT_BTN,
            ):
                _open_delete_component_dialog(base_spacecraft)
            st.button(
                "Reset to YAML defaults",
                icon=":material/restart_alt:",
                key=StateKeys.RESET_COMPONENTS_BTN,
                on_click=reset_components_to_yaml,
                args=(base_spacecraft,),
            )
            download_slot = st.empty()

    return download_slot


def render_spacecraft_download_into(slot: Any, active_spacecraft: SpacecraftConfig) -> None:
    """Populate Section 3's download button with the current active spacecraft.yaml export."""
    slot.download_button(
        "Download spacecraft.yaml",
        data=spacecraft_to_yaml(active_spacecraft),
        file_name="spacecraft.yaml",
        mime="application/x-yaml",
        icon=":material/download:",
        key=StateKeys.DOWNLOAD_SPACECRAFT_YAML_BTN,
    )
