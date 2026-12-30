"""Main-page Section 3 for editing, resetting, and exporting the spacecraft component spec."""

from __future__ import annotations

from typing import Any

import streamlit as st

from ..dashboard_helpers import resolve_component_table_edits, spacecraft_to_yaml
from ..models import SpacecraftConfig
from .state import COMPONENT_STATE, DASHBOARD_STATE, StateKeys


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


def render_component_spec_section(base_spacecraft: SpacecraftConfig) -> Any:
    """Render Section 3 (Spacecraft component spec) and return a slot for the YAML download button."""
    for warning_msg in COMPONENT_STATE.prepare_editor():
        st.toast(warning_msg, icon=":material/warning:")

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
                num_rows="dynamic",
                hide_index=True,
                key=StateKeys.COMPONENT_EDITOR,
                column_order=("component", "mode", "watts", "is_default", "is_eclipse", "notes"),
                column_config=_component_column_config(),
                alt=(
                    "Editable spacecraft component power specification listing subsystem, "
                    "operating mode, power draw in watts, default mode, eclipse mode, and notes"
                ),
            )
            if st.form_submit_button(
                "Apply component edits",
                type="primary",
                icon=":material/check:",
            ):
                try:
                    resolution = resolve_component_table_edits(edited_components_df, base_spacecraft)
                except ValueError as exc:
                    COMPONENT_STATE.record_update(error=str(exc))
                else:
                    COMPONENT_STATE.record_update(resolution=resolution)
                    st.rerun()

        comp_error = COMPONENT_STATE.error
        if comp_error:
            st.error(
                comp_error,
                title="Component specification error",
                icon=":material/error:",
            )

        with st.container(horizontal=True, vertical_alignment="center"):
            st.button(
                "Reset to YAML defaults",
                icon=":material/restart_alt:",
                key=StateKeys.RESET_COMPONENTS_BTN,
                on_click=COMPONENT_STATE.reset_to_yaml,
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
