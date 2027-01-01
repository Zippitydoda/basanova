"""Section 4 activity-definitions Streamlit session-state facade."""

from __future__ import annotations

import streamlit as st

from ...dashboard_helpers import (
    reconcile_activities_against_components,
    reconcile_schedule_df_for_activity_change,
)
from ...models import ActivityTemplate, ComponentSpec, SpacecraftConfig
from .components import COMPONENT_STATE
from .keys import DEFAULT_COMPONENT_MODE_OPTION, StateKeys
from .mission import DASHBOARD_STATE


class ActivitySpecState:
    """Typed facade encapsulating Section 4 activity-definitions session_state mutations."""

    def active_activities(self, base_spacecraft: SpacecraftConfig) -> dict[str, ActivityTemplate]:
        """Return active activity templates (custom edits if present, else reconciled or YAML defaults)."""
        stored: dict[str, ActivityTemplate] | None = st.session_state.get(StateKeys.ACTIVE_ACTIVITIES)
        if stored is not None:
            return dict(stored)
        res = COMPONENT_STATE.resolution
        if res is not None:
            return dict(res.activities)
        return dict(base_spacecraft.activities)

    @property
    def is_customized(self) -> bool:
        """Return True when Section 4 has user-customized activities stored in session state."""
        return StateKeys.ACTIVE_ACTIVITIES in st.session_state

    @property
    def error(self) -> str | None:
        """Return the current inline validation error for Section 4, if any."""
        err: str | None = st.session_state.get(StateKeys.ACTIVITY_ERROR)
        return err

    def pop_warnings(self) -> list[str]:
        """Return and clear any queued warning toasts for Section 4."""
        warnings: list[str] = st.session_state.pop(StateKeys.ACTIVITY_WARNINGS, [])
        return warnings

    def add_warnings(self, warnings: list[str]) -> None:
        """Queue warning toast messages for Section 4."""
        if not warnings:
            return
        existing: list[str] = list(st.session_state.get(StateKeys.ACTIVITY_WARNINGS, []))
        existing.extend(warnings)
        st.session_state[StateKeys.ACTIVITY_WARNINGS] = existing

    def resolve_default_activity(self, baseline_default: str) -> str:
        """Return the active default_activity name, tracking renames of ``baseline_default``."""
        renames: dict[str, str] = st.session_state.get(StateKeys.ACTIVITY_DEFAULT_RENAMES, {})
        return renames.get(baseline_default, baseline_default)

    def _bump_version(self) -> int:
        version = int(st.session_state.get(StateKeys.ACTIVITY_VERSION, 0)) + 1
        st.session_state[StateKeys.ACTIVITY_VERSION] = version
        return version

    def sync_after_component_edit(self, reconciled_activities: dict[str, ActivityTemplate]) -> None:
        """Keep Section 4 editor synced after Section 3 component edits, updating custom activities if present."""
        if self.is_customized:
            st.session_state[StateKeys.ACTIVE_ACTIVITIES] = dict(reconciled_activities)
        self._bump_version()

    def record_error(self, message: str) -> None:
        """Record an inline validation error for Section 4 while keeping last valid state."""
        st.session_state[StateKeys.ACTIVITY_ERROR] = message

    def clear_error(self) -> None:
        """Clear any inline validation error for Section 4."""
        st.session_state.pop(StateKeys.ACTIVITY_ERROR, None)

    def sync_selector(self, active_activities: dict[str, ActivityTemplate]) -> str:
        """Ensure ACTIVITY_SELECTOR holds a valid existing activity key and return it."""
        options = list(active_activities.keys())
        pending = st.session_state.pop(StateKeys.PENDING_ACTIVITY_SELECTOR, None)
        if pending in options:
            st.session_state[StateKeys.ACTIVITY_SELECTOR] = pending
        current = st.session_state.get(StateKeys.ACTIVITY_SELECTOR)
        if current not in options:
            current = options[0] if options else ""
            st.session_state[StateKeys.ACTIVITY_SELECTOR] = current
        return str(current)

    def sync_editor_fields(
        self,
        selected: str,
        active_activities: dict[str, ActivityTemplate],
        active_components: dict[str, ComponentSpec],
    ) -> None:
        """Populate form widget keys whenever selection or activity/component version changes."""
        version = int(st.session_state.get(StateKeys.ACTIVITY_VERSION, 0))
        sync_token = (selected, version)
        template = active_activities.get(selected)

        if st.session_state.get(StateKeys.ACTIVITY_EDITOR_SYNC_KEY) != sync_token:
            st.session_state[StateKeys.ACTIVITY_EDITOR_SYNC_KEY] = sync_token
            self._populate_editor_fields(template, active_components)
            return

        for comp_name, comp in active_components.items():
            key = f"{StateKeys.ACTIVITY_COMP_MODE_PREFIX}{comp_name}"
            cur = st.session_state.get(key)
            if cur is None or (cur != DEFAULT_COMPONENT_MODE_OPTION and cur not in comp.modes):
                st.session_state[key] = self._valid_mode_option(template, comp_name, comp)

    @staticmethod
    def _valid_mode_option(
        template: ActivityTemplate | None,
        comp_name: str,
        comp: ComponentSpec,
    ) -> str:
        if template is None:
            return DEFAULT_COMPONENT_MODE_OPTION
        mode_val = template.component_modes.get(comp_name, DEFAULT_COMPONENT_MODE_OPTION)
        if mode_val != DEFAULT_COMPONENT_MODE_OPTION and mode_val not in comp.modes:
            return DEFAULT_COMPONENT_MODE_OPTION
        return mode_val

    def _populate_editor_fields(
        self,
        template: ActivityTemplate | None,
        active_components: dict[str, ComponentSpec],
    ) -> None:
        if template is not None:
            st.session_state[StateKeys.ACTIVITY_NAME] = template.name
            st.session_state[StateKeys.ACTIVITY_POINTING] = template.pointing
            st.session_state[StateKeys.ACTIVITY_BORESIGHT] = template.boresight
            st.session_state[StateKeys.ACTIVITY_OFF_SUN_DEG] = float(template.off_sun_deg)
            st.session_state[StateKeys.ACTIVITY_DESCRIPTION] = template.description
        else:
            st.session_state[StateKeys.ACTIVITY_NAME] = ""
            st.session_state[StateKeys.ACTIVITY_POINTING] = "sun"
            st.session_state[StateKeys.ACTIVITY_BORESIGHT] = "panel"
            st.session_state[StateKeys.ACTIVITY_OFF_SUN_DEG] = 0.0
            st.session_state[StateKeys.ACTIVITY_DESCRIPTION] = ""
        for comp_name, comp in active_components.items():
            st.session_state[f"{StateKeys.ACTIVITY_COMP_MODE_PREFIX}{comp_name}"] = (
                self._valid_mode_option(template, comp_name, comp)
            )

    def record_save(
        self,
        updated_activities: dict[str, ActivityTemplate],
        *,
        original_name: str | None,
        saved_name: str,
        baseline_default_activity: str,
    ) -> None:
        """Commit a validated activity save/rename and update schedule rows and default tracking."""
        st.session_state[StateKeys.ACTIVE_ACTIVITIES] = dict(updated_activities)
        st.session_state.pop(StateKeys.ACTIVITY_ERROR, None)
        st.session_state[StateKeys.PENDING_ACTIVITY_SELECTOR] = saved_name

        if original_name is not None and original_name != saved_name:
            updated_df, _ = reconcile_schedule_df_for_activity_change(
                DASHBOARD_STATE.events_df,
                old_name=original_name,
                new_name=saved_name,
            )
            st.session_state[StateKeys.EVENTS_DF] = updated_df
            renames: dict[str, str] = dict(st.session_state.get(StateKeys.ACTIVITY_DEFAULT_RENAMES, {}))
            current_default = renames.get(baseline_default_activity, baseline_default_activity)
            if original_name == current_default:
                renames[baseline_default_activity] = saved_name
            for base_key, mapped_val in list(renames.items()):
                if mapped_val == original_name:
                    renames[base_key] = saved_name
            if renames:
                st.session_state[StateKeys.ACTIVITY_DEFAULT_RENAMES] = renames

        self._bump_version()

    def record_delete(
        self,
        updated_activities: dict[str, ActivityTemplate],
        *,
        deleted_name: str,
    ) -> None:
        """Commit an activity deletion, strip referencing schedule rows, and queue any warning."""
        st.session_state[StateKeys.ACTIVE_ACTIVITIES] = dict(updated_activities)
        st.session_state.pop(StateKeys.ACTIVITY_ERROR, None)
        first_remaining = next(iter(updated_activities.keys()), None)
        if first_remaining is not None:
            st.session_state[StateKeys.PENDING_ACTIVITY_SELECTOR] = first_remaining

        updated_df, removed_count = reconcile_schedule_df_for_activity_change(
            DASHBOARD_STATE.events_df,
            old_name=deleted_name,
            new_name=None,
        )
        st.session_state[StateKeys.EVENTS_DF] = updated_df
        if removed_count > 0:
            noun = "row" if removed_count == 1 else "rows"
            self.add_warnings(
                [
                    f"Removed {removed_count} scheduled {noun} referencing deleted activity '{deleted_name}'."
                ]
            )
        self._bump_version()

    def reset_to_yaml(self, base_spacecraft: SpacecraftConfig) -> None:
        """Reset activities to YAML defaults reconciled against current active Section 3 components."""
        active_components = COMPONENT_STATE.active_components(base_spacecraft)
        reconciled, warnings = reconcile_activities_against_components(
            base_spacecraft.activities,
            active_components,
        )
        if COMPONENT_STATE.resolution is None:
            st.session_state.pop(StateKeys.ACTIVE_ACTIVITIES, None)
        else:
            st.session_state[StateKeys.ACTIVE_ACTIVITIES] = reconciled
        st.session_state.pop(StateKeys.ACTIVITY_ERROR, None)
        st.session_state.pop(StateKeys.ACTIVITY_DEFAULT_RENAMES, None)

        current_df = DASHBOARD_STATE.events_df
        if current_df is not None and not current_df.empty and "activity" in current_df.columns:
            valid_names = set(reconciled.keys())
            removed_total = 0
            for act_name in list(dict.fromkeys(current_df["activity"].dropna().astype(str))):
                if act_name not in valid_names:
                    current_df, count = reconcile_schedule_df_for_activity_change(
                        current_df,
                        old_name=act_name,
                        new_name=None,
                    )
                    removed_total += count
            if removed_total > 0:
                st.session_state[StateKeys.EVENTS_DF] = current_df
                noun = "row" if removed_total == 1 else "rows"
                warnings.append(
                    f"Removed {removed_total} scheduled {noun} referencing custom activities removed on reset."
                )

        if warnings:
            self.add_warnings(warnings)
        first_activity = next(iter(reconciled.keys()), None)
        if first_activity is not None:
            st.session_state[StateKeys.PENDING_ACTIVITY_SELECTOR] = first_activity
        self._bump_version()


ACTIVITY_STATE = ActivitySpecState()
