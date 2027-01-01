"""Section 3 component-spec Streamlit session-state facade."""

from __future__ import annotations

import streamlit as st

from ...dashboard_helpers import ComponentTableResolution, components_to_dataframe
from ...models import ComponentSpec, SpacecraftConfig
from .keys import StateKeys
from .mission import DASHBOARD_STATE


class ComponentSpecState:
    """Typed facade encapsulating Section 3 component-spec session_state mutations."""

    @property
    def resolution(self) -> ComponentTableResolution | None:
        """Return the last valid resolved component specification, or None if using YAML defaults."""
        res: ComponentTableResolution | None = st.session_state.get(StateKeys.COMPONENT_RESOLUTION)
        return res

    def active_components(self, base_spacecraft: SpacecraftConfig) -> dict[str, ComponentSpec]:
        """Return active component specs (custom edits if present, else YAML defaults)."""
        res = self.resolution
        if res is not None:
            return dict(res.components)
        return dict(base_spacecraft.components)

    @property
    def error(self) -> str | None:
        """Return the current inline validation error for Section 3, if any."""
        err: str | None = st.session_state.get(StateKeys.COMPONENT_ERROR)
        return err

    @property
    def editor_key(self) -> str:
        """Return the versioned widget key for Section 3's component data_editor."""
        version = int(st.session_state.get(StateKeys.COMPONENT_EDITOR_VERSION, 0))
        return StateKeys.COMPONENT_EDITOR if version == 0 else f"{StateKeys.COMPONENT_EDITOR}_{version}"

    def prepare_editor(self) -> list[str]:
        """Force a clean component data-editor remount if requested and return any queued warnings."""
        if st.session_state.pop(StateKeys.CLEAR_COMPONENT_EDITOR, False):
            st.session_state.pop(self.editor_key, None)
            version = int(st.session_state.get(StateKeys.COMPONENT_EDITOR_VERSION, 0)) + 1
            st.session_state[StateKeys.COMPONENT_EDITOR_VERSION] = version
        warnings: list[str] = st.session_state.pop(StateKeys.COMPONENT_WARNINGS, [])
        return warnings

    def set_warnings(self, warnings: list[str]) -> None:
        """Queue warning toast messages for Section 3."""
        if warnings:
            st.session_state[StateKeys.COMPONENT_WARNINGS] = list(warnings)
        else:
            st.session_state.pop(StateKeys.COMPONENT_WARNINGS, None)

    def record_update(
        self,
        *,
        resolution: ComponentTableResolution | None = None,
        error: str | None = None,
    ) -> None:
        """Commit a validated component resolution or record an inline validation error."""
        if error is not None:
            st.session_state[StateKeys.COMPONENT_ERROR] = error
            return
        if resolution is not None:
            st.session_state[StateKeys.COMPONENT_RESOLUTION] = resolution
            st.session_state[StateKeys.COMP_DF] = resolution.normalized_df
            st.session_state.pop(StateKeys.COMPONENT_ERROR, None)
            st.session_state[StateKeys.CLEAR_COMPONENT_EDITOR] = True
            self.set_warnings(resolution.warnings)

    def reset_core(self, base_spacecraft: SpacecraftConfig) -> None:
        """Reset component table, active resolution, and editor flags back to YAML defaults."""
        st.session_state[StateKeys.COMP_DF] = components_to_dataframe(base_spacecraft)
        st.session_state.pop(StateKeys.COMPONENT_RESOLUTION, None)
        st.session_state.pop(StateKeys.COMPONENT_ERROR, None)
        st.session_state.pop(StateKeys.COMPONENT_WARNINGS, None)
        st.session_state[StateKeys.CLEAR_COMPONENT_EDITOR] = True
        DASHBOARD_STATE.push_notice("Components reset to YAML defaults.")


COMPONENT_STATE = ComponentSpecState()
