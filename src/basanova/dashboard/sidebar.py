"""Sidebar controls for mission presets, batch/auto rerun mode, run pinning, and orbit summary."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import streamlit as st

from ..dashboard_helpers import events_to_dataframe
from ..models import SpacecraftConfig
from ..simulation import SimulationResult
from .state import (
    MAX_PINNED_RUNS,
    OrbitSummaryInfo,
    SidebarConfig,
    load_preset_into_state,
)

OnChangeMode = Literal["rerun", "ignore"]


def _on_preset_change(base_spacecraft: SpacecraftConfig, presets: dict[str, Path]) -> None:
    chosen = str(st.session_state.preset_selector)
    if chosen in presets:
        load_preset_into_state(chosen, presets[chosen], base_spacecraft)


def _on_reset_preset(base_spacecraft: SpacecraftConfig, presets: dict[str, Path]) -> None:
    current = str(st.session_state.active_preset)
    if current in presets:
        load_preset_into_state(current, presets[current], base_spacecraft)


def _on_quiet_orbit() -> None:
    st.session_state.events_df = events_to_dataframe([])


def _render_preset_controls(base_spacecraft: SpacecraftConfig, presets: dict[str, Path]) -> str:
    preset_labels = {k: k.replace("_", " ").title() for k in presets}
    selected_preset = str(
        st.selectbox(
            "Scenario preset",
            options=list(presets.keys()),
            format_func=lambda k: preset_labels[k],
            filter_mode=None,
            key="preset_selector",
            on_change=_on_preset_change,
            args=(base_spacecraft, presets),
        )
        or st.session_state.active_preset
    )
    with st.container(horizontal=True):
        st.button(
            "Reset preset",
            icon=":material/restart_alt:",
            width="stretch",
            key="reset_preset_btn",
            on_click=_on_reset_preset,
            args=(base_spacecraft, presets),
        )
        st.button(
            "Quiet orbit",
            icon=":material/wb_sunny:",
            width="stretch",
            key="quiet_orbit_btn",
            help="Clear all activities to test pure sun-pointing recovery",
            on_click=_on_quiet_orbit,
        )
    return selected_preset


def render_sidebar(base_spacecraft: SpacecraftConfig, presets: dict[str, Path]) -> tuple[str, OnChangeMode]:
    """Render the slim mission-control sidebar and return the active preset and slider rerun mode."""
    with st.sidebar:
        st.header("Mission controls", icon=":material/tune:", anchor=False)
        st.caption("Basilisk astrodynamics power simulator")
        auto_update = st.toggle(
            "Auto-update on slider change",
            key="auto_update_sim",
            help="Turn off to adjust multiple sliders without rerunning, then click Apply changes and simulate.",
        )
        if not auto_update:
            st.button(
                "Apply changes and simulate",
                type="primary",
                icon=":material/play_arrow:",
                width="stretch",
                key="apply_sidebar_btn",
            )
        slider_mode: OnChangeMode = "rerun" if auto_update else "ignore"
        selected_preset = _render_preset_controls(base_spacecraft, presets)

    return selected_preset, slider_mode


def render_sidebar_footer(
    result: SimulationResult,
    cfg: SidebarConfig,
    orbit_info: OrbitSummaryInfo,
) -> None:
    """Render run comparison pinning and live orbital summary at the bottom of the sidebar."""
    default_pin_label = (
        f"{cfg.selected_preset.replace('_', ' ').title()} | "
        f"{cfg.orbit.altitude_km:.0f}km i={cfg.orbit.inclination_deg:.0f}° | "
        f"{cfg.bus.max_solar_w:.0f}W/{cfg.bus.battery_wh:.0f}Wh | {cfg.modes.solar_mode}"
    )
    if st.session_state.get("pin_label_source") != default_pin_label:
        st.session_state.pin_label_source = default_pin_label
        st.session_state.pin_run_label = default_pin_label

    with st.sidebar:
        with st.container(border=True):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown("**Compare runs**")
                pinned_badge = st.empty()
            run_label = st.text_input(
                "Run label for comparison",
                key="pin_run_label",
                label_visibility="collapsed",
                placeholder="Name this run to compare...",
            )
            save_clicked = st.button(
                "Save run to comparison",
                icon=":material/bookmark_add:",
                type="primary",
                width="stretch",
                key="save_run_btn",
            )

        if save_clicked:
            if len(st.session_state.pinned_runs) >= MAX_PINNED_RUNS:
                st.warning(
                    f"Comparison list reached the {MAX_PINNED_RUNS}-run limit. "
                    "Clear or remove runs before saving more.",
                    title="Comparison limit reached",
                    icon=":material/warning:",
                )
            else:
                existing_names = {label for label, _ in st.session_state.pinned_runs}
                final_label = run_label.strip() or default_pin_label
                suffix = 2
                while final_label in existing_names:
                    final_label = f"{run_label.strip() or default_pin_label} ({suffix})"
                    suffix += 1
                st.session_state.pinned_runs.append((final_label, result))
                st.session_state.pop("compare_displayed_runs", None)
                st.toast(
                    f"Saved '{final_label}' to Analysis & verification.",
                    icon=":material/bookmark_added:",
                )

        pinned_badge.badge(
            f"Pinned: {len(st.session_state.pinned_runs)}/{MAX_PINNED_RUNS}",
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
