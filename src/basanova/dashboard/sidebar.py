"""Sidebar controls for mission presets, run comparison pinning, and orbit summary."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from ..dashboard_helpers import events_to_dataframe
from ..models import SpacecraftConfig
from ..results import SimulationResult
from .state import (
    DASHBOARD_STATE,
    MAX_PIN_LABEL_CHARS,
    MAX_PINNED_RUNS,
    OrbitSummaryInfo,
    SidebarConfig,
    StateKeys,
)


def _on_preset_change(base_spacecraft: SpacecraftConfig, presets: dict[str, Path]) -> None:
    DASHBOARD_STATE.select_preset(base_spacecraft, presets, use_selector=True)


def _on_reset_preset(base_spacecraft: SpacecraftConfig, presets: dict[str, Path]) -> None:
    DASHBOARD_STATE.select_preset(base_spacecraft, presets, use_selector=False)


def _on_quiet_orbit() -> None:
    DASHBOARD_STATE.update_schedule(events_to_dataframe([]))


def render_sidebar(base_spacecraft: SpacecraftConfig, presets: dict[str, Path]) -> str:
    """Render the slim mission-control sidebar and return the active scenario preset key."""
    preset_labels = {k: k.replace("_", " ").title() for k in presets}
    with st.sidebar:
        st.header("Mission controls", icon=":material/tune:", anchor=False)
        st.caption("Spacecraft electrical power simulator")
        selected_preset = str(
            st.selectbox(
                "Scenario preset",
                options=list(presets.keys()),
                format_func=lambda k: preset_labels[k],
                filter_mode=None,
                key=StateKeys.PRESET_SELECTOR,
                on_change=_on_preset_change,
                args=(base_spacecraft, presets),
            )
            or DASHBOARD_STATE.active_preset
        )
        with st.container(horizontal=True):
            st.button(
                "Reset preset",
                icon=":material/restart_alt:",
                width="stretch",
                key=StateKeys.RESET_PRESET_BTN,
                on_click=_on_reset_preset,
                args=(base_spacecraft, presets),
            )
            st.button(
                "Quiet orbit",
                icon=":material/wb_sunny:",
                width="stretch",
                key=StateKeys.QUIET_ORBIT_BTN,
                help="Clear all activities to test pure sun-pointing recovery",
                on_click=_on_quiet_orbit,
            )

    return selected_preset


def render_sidebar_footer(
    result: SimulationResult,
    cfg: SidebarConfig,
    orbit_info: OrbitSummaryInfo,
) -> None:
    """Render run comparison pinning and live orbital summary at the bottom of the sidebar."""
    default_pin_label = (
        f"{cfg.selected_preset.replace('_', ' ').title()} | "
        f"{cfg.orbit.altitude_km:.0f}km i={cfg.orbit.inclination_deg:.0f}° | "
        f"{cfg.bus.max_solar_w:.0f}W/{cfg.bus.battery_wh:.0f}Wh"
    )[:MAX_PIN_LABEL_CHARS]
    DASHBOARD_STATE.sync_default_pin_label(default_pin_label)

    with st.sidebar:
        with st.container(border=True):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown("**Compare runs**")
                pinned_badge = st.empty()
            run_label = st.text_input(
                "Run label for comparison",
                key=StateKeys.PIN_RUN_LABEL,
                max_chars=MAX_PIN_LABEL_CHARS,
                label_visibility="collapsed",
                placeholder="Name this run to compare...",
            )
            save_clicked = st.button(
                "Save run to comparison",
                icon=":material/bookmark_add:",
                type="primary",
                width="stretch",
                key=StateKeys.SAVE_RUN_BTN,
            )

        if save_clicked:
            final_label = DASHBOARD_STATE.pin_run(run_label, default_pin_label, result)
            if final_label is None:
                st.warning(
                    f"Comparison list reached the {MAX_PINNED_RUNS}-run limit. "
                    "Clear or remove runs before saving more.",
                    title="Comparison limit reached",
                    icon=":material/warning:",
                )
            else:
                st.toast(
                    f"Saved '{final_label}' to Analysis & verification.",
                    icon=":material/bookmark_added:",
                )

        pinned_badge.badge(
            f"Pinned: {len(DASHBOARD_STATE.pinned_runs)}/{MAX_PINNED_RUNS}",
            icon=":material/bookmarks:",
            color="gray",
        )

        with st.container(border=True):
            st.caption(
                f":material/wb_sunny: Sunlight **{orbit_info.sun_min:.1f} min/orb** "
                f"({result.summary.sunlight_fraction * 100:.1f}%)  \n"
                f":material/dark_mode: Eclipse **{orbit_info.ecl_min:.1f} min/orb** · "
                f"Period **{orbit_info.period_min:.1f} min**"
            )
