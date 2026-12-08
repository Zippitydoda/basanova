"""Sidebar controls for preset selection, orbit geometry, solar modes, and bus sizing."""

from __future__ import annotations

from pathlib import Path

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


def _on_orbit_type_change() -> None:
    choice = st.session_state.orbit_type
    if choice in ORBIT_TYPE_PRESETS:
        inc, raan = ORBIT_TYPE_PRESETS[choice]
        st.session_state.inclination_deg = inc
        st.session_state.raan_deg = raan


def _render_preset_controls(base_sc: SpacecraftConfig, presets: dict[str, Path]) -> str:
    preset_labels = {k: k.replace("_", " ").title() for k in presets}
    selected_preset = str(
        st.selectbox(
            "Scenario Preset",
            options=list(presets.keys()),
            index=list(presets.keys()).index(st.session_state.active_preset),
            format_func=lambda k: preset_labels[k],
        )
        or st.session_state.active_preset
    )
    col_reset1, col_reset2 = st.columns(2)
    if selected_preset != st.session_state.active_preset:
        load_preset_into_state(selected_preset, presets[selected_preset], base_sc)
        st.rerun()

    if col_reset1.button("Reset Preset", width="stretch"):
        load_preset_into_state(selected_preset, presets[selected_preset], base_sc)
        st.rerun()

    if col_reset2.button(
        "Quiet Orbit",
        width="stretch",
        help="Clear all activities to test pure sun-pointing recovery",
    ):
        st.session_state.events_df = events_to_dataframe([])
        st.rerun()
    return selected_preset


def _render_orbit_controls() -> OrbitSidebarSettings:
    st.subheader("Orbit & Geometry")
    altitude_km = st.slider("Orbit Altitude (km)", 200.0, 2000.0, step=25.0, key="altitude_km")
    st.selectbox(
        "Orbit Plane Preset",
        options=["equatorial", "iss", "polar_noon", "sso_dawn_dusk", "custom"],
        format_func=lambda k: {
            "equatorial": "Equatorial (i=0°)",
            "iss": "Mid-Inclination ISS (i=51.6°)",
            "polar_noon": "Polar Noon-Midnight (i=90°, Ω=0°)",
            "sso_dawn_dusk": "Sun-Sync Dawn-Dusk (i=97.4°, Ω=90°)",
            "custom": "Custom Inclination / RAAN",
        }[k],
        key="orbit_type",
        on_change=_on_orbit_type_change,
    )
    inc_cols = st.columns(2)
    inclination_deg = inc_cols[0].slider("Inclination i (°)", 0.0, 110.0, step=0.5, key="inclination_deg")
    raan_deg = inc_cols[1].slider("RAAN Ω (°)", 0.0, 180.0, step=5.0, key="raan_deg")
    num_orbits = st.slider("Number of Orbits", 1.0, 12.0, step=1.0, key="num_orbits")
    time_cols = st.columns(2)
    start_at = time_cols[0].selectbox(
        "Orbit Start",
        options=["dawn", "noon"],
        format_func=lambda s: "Dawn (Sunrise)" if s == "dawn" else "Subsolar Noon",
        key="start_at",
    )
    time_step_sec = float(
        time_cols[1].selectbox("Step Size (s)", options=[2.0, 5.0, 10.0, 15.0], key="time_step_sec")
        or 5.0
    )
    return OrbitSidebarSettings(
        altitude_km=float(altitude_km),
        inclination_deg=float(inclination_deg),
        raan_deg=float(raan_deg),
        num_orbits=float(num_orbits),
        start_at=str(start_at),
        time_step_sec=float(time_step_sec),
    )


def _render_mode_controls() -> SimModeSettings:
    solar_mode = st.selectbox(
        "Off-Sun Solar Array Model",
        options=["cosine_3d", "fixed_fraction", "zero_off_sun"],
        format_func=lambda m: {
            "cosine_3d": "3D Cosine Loss (Basilisk Attitude)",
            "fixed_fraction": "Fixed Fraction per Activity",
            "zero_off_sun": "Zero Power When Off-Sun (Worst Case)",
        }[m],
        key="solar_mode",
    )
    auto_heaters = st.checkbox("Auto-enable Heaters in Eclipse (10 W)", key="auto_heaters")
    halt_on_breach = st.checkbox(
        "Shut Down Bus Below Safe Limit (Dead Mode)",
        key="halt_on_breach",
        help="Disconnect solar array and zero all loads once SoC crosses below minimum limit",
    )
    auto_slew = st.checkbox(
        "Auto-Insert Transition Slews (1 min)",
        key="auto_slew",
        help="Automatically insert 1-minute slews in free schedule gaps whenever pointing changes",
    )
    return SimModeSettings(
        solar_mode=str(solar_mode),
        auto_heaters=bool(auto_heaters),
        halt_on_breach=bool(halt_on_breach),
        auto_slew=bool(auto_slew),
    )


def _render_bus_controls() -> BusSizingSettings:
    st.subheader("Solar Array & Battery Sizing")
    max_solar_w = st.slider("Solar Array Max Power (W)", 50.0, 600.0, step=10.0, key="max_solar_w")
    battery_wh = st.slider("Battery Capacity (Wh)", 100.0, 1500.0, step=25.0, key="battery_wh")
    initial_soc = st.slider("Initial Battery SoC (%)", 5.0, 100.0, step=0.5, key="initial_soc")
    min_soc_limit = st.slider("Min Safe SoC Limit (%)", 5.0, 60.0, step=5.0, key="min_soc_limit")
    return BusSizingSettings(
        max_solar_w=float(max_solar_w),
        battery_wh=float(battery_wh),
        initial_soc=float(initial_soc),
        min_soc_limit=float(min_soc_limit),
    )


def render_sidebar(base_sc: SpacecraftConfig, presets: dict[str, Path]) -> SidebarConfig:
    """Render the complete dashboard control sidebar and return grouped settings."""
    with st.sidebar:
        st.title("EPS Controls")
        st.caption("Basilisk Astrodynamics Power Simulator")
        selected_preset = _render_preset_controls(base_sc, presets)
        st.divider()
        orbit_cfg = _render_orbit_controls()
        mode_cfg = _render_mode_controls()
        st.divider()
        bus_cfg = _render_bus_controls()

    return SidebarConfig(
        selected_preset=selected_preset,
        orbit=orbit_cfg,
        modes=mode_cfg,
        bus=bus_cfg,
    )
