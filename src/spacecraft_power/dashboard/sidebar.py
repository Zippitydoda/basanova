"""Sidebar controls for preset selection, orbit geometry, solar modes, and bus sizing."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import streamlit as st

from ..dashboard_helpers import events_to_dataframe
from ..models import SpacecraftConfig
from .state import (
    ORBIT_TYPE_PRESETS,
    BusSizingSettings,
    OrbitSidebarSettings,
    SidebarConfig,
    SimModeSettings,
    load_preset_into_state,
)

OnChangeMode = Literal["rerun", "ignore"]


def _on_orbit_type_change() -> None:
    choice = st.session_state.orbit_type
    if choice in ORBIT_TYPE_PRESETS:
        inclination_deg, raan_deg = ORBIT_TYPE_PRESETS[choice]
        st.session_state.inclination_deg = inclination_deg
        st.session_state.raan_deg = raan_deg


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


def _render_orbit_controls(slider_mode: OnChangeMode) -> OrbitSidebarSettings:
    st.subheader("Orbit and geometry", icon=":material/public:")
    altitude_km = st.slider(
        "Orbit altitude (km)",
        200.0,
        2000.0,
        step=25.0,
        key="altitude_km",
        on_change=slider_mode,
    )
    st.selectbox(
        "Orbit plane preset",
        options=["equatorial", "iss", "polar_noon", "sso_dawn_dusk", "custom"],
        format_func=lambda k: {
            "equatorial": "Equatorial (i=0°)",
            "iss": "Mid-inclination ISS (i=51.6°)",
            "polar_noon": "Polar noon-midnight (i=90°, Ω=0°)",
            "sso_dawn_dusk": "Sun-sync dawn-dusk (i=97.4°, Ω=90°)",
            "custom": "Custom inclination / RAAN",
        }[k],
        key="orbit_type",
        on_change=_on_orbit_type_change,
    )
    inc_cols = st.columns(2)
    inclination_deg = inc_cols[0].slider(
        "Inclination i (°)",
        0.0,
        110.0,
        step=0.5,
        key="inclination_deg",
        on_change=slider_mode,
    )
    raan_deg = inc_cols[1].slider(
        "RAAN Ω (°)",
        0.0,
        180.0,
        step=5.0,
        key="raan_deg",
        on_change=slider_mode,
    )
    num_orbits = st.slider(
        "Number of orbits",
        1.0,
        12.0,
        step=1.0,
        key="num_orbits",
        on_change=slider_mode,
    )
    start_at = str(
        st.segmented_control(
            "Orbit start",
            options=["dawn", "noon"],
            format_func=lambda s: "Dawn (sunrise)" if s == "dawn" else "Subsolar noon",
            key="start_at",
            required=True,
            on_change=slider_mode,
        )
        or "dawn"
    )
    time_step_sec = float(
        st.segmented_control(
            "Step size (s)",
            options=[2.0, 5.0, 10.0, 15.0],
            format_func=lambda s: f"{s:g} s",
            key="time_step_sec",
            required=True,
            on_change=slider_mode,
        )
        or 5.0
    )
    return OrbitSidebarSettings(
        altitude_km=float(altitude_km),
        inclination_deg=float(inclination_deg),
        raan_deg=float(raan_deg),
        num_orbits=float(num_orbits),
        start_at=start_at,
        time_step_sec=time_step_sec,
    )


def _render_mode_controls(slider_mode: OnChangeMode) -> SimModeSettings:
    solar_mode = st.selectbox(
        "Off-sun solar array model",
        options=["cosine_3d", "fixed_fraction", "zero_off_sun"],
        format_func=lambda m: {
            "cosine_3d": "3D cosine loss (Basilisk attitude)",
            "fixed_fraction": "Fixed fraction per activity",
            "zero_off_sun": "Zero power when off-sun (worst case)",
        }[m],
        key="solar_mode",
        on_change=slider_mode,
    )
    auto_heaters = st.toggle(
        "Auto-enable heaters in eclipse (10 W)",
        key="auto_heaters",
        on_change=slider_mode,
    )
    halt_on_breach = st.toggle(
        "Shut down bus below safe limit",
        key="halt_on_breach",
        help="Disconnect solar array and zero all loads once SoC crosses below minimum limit",
        on_change=slider_mode,
    )
    auto_slew = st.toggle(
        "Auto-insert transition slews (1 min)",
        key="auto_slew",
        help="Automatically insert 1-minute slews in free schedule gaps whenever pointing changes",
        on_change=slider_mode,
    )
    return SimModeSettings(
        solar_mode=str(solar_mode),
        auto_heaters=bool(auto_heaters),
        halt_on_breach=bool(halt_on_breach),
        auto_slew=bool(auto_slew),
    )


def _render_bus_controls(slider_mode: OnChangeMode) -> BusSizingSettings:
    st.subheader("Solar array and battery sizing", icon=":material/battery_charging_full:")
    max_solar_w = st.slider(
        "Solar array max power (W)",
        50.0,
        600.0,
        step=10.0,
        key="max_solar_w",
        on_change=slider_mode,
    )
    battery_wh = st.slider(
        "Battery capacity (Wh)",
        100.0,
        1500.0,
        step=25.0,
        key="battery_wh",
        on_change=slider_mode,
    )
    initial_soc = st.slider(
        "Initial battery SoC (%)",
        5.0,
        100.0,
        step=0.5,
        key="initial_soc",
        on_change=slider_mode,
    )
    min_soc_limit = st.slider(
        "Min safe SoC limit (%)",
        5.0,
        60.0,
        step=5.0,
        key="min_soc_limit",
        on_change=slider_mode,
    )
    return BusSizingSettings(
        max_solar_w=float(max_solar_w),
        battery_wh=float(battery_wh),
        initial_soc=float(initial_soc),
        min_soc_limit=float(min_soc_limit),
    )


def render_sidebar(base_spacecraft: SpacecraftConfig, presets: dict[str, Path]) -> SidebarConfig:
    """Render the complete dashboard control sidebar and return grouped settings."""
    with st.sidebar:
        st.header("EPS controls", icon=":material/tune:", anchor=False)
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
        orbit_cfg = _render_orbit_controls(slider_mode)
        mode_cfg = _render_mode_controls(slider_mode)
        bus_cfg = _render_bus_controls(slider_mode)

    return SidebarConfig(
        selected_preset=selected_preset,
        orbit=orbit_cfg,
        modes=mode_cfg,
        bus=bus_cfg,
    )
