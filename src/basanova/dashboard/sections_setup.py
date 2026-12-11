"""Main-page input sections for solar array/battery sizing and orbit/geometry configuration."""

from __future__ import annotations

from typing import Any

import streamlit as st

from .state import (
    ORBIT_TYPE_PRESETS,
    BusSizingSettings,
    OrbitSidebarSettings,
    OrbitSummaryInfo,
    detect_orbit_type,
)


def _on_orbit_type_change() -> None:
    choice = st.session_state.orbit_type
    if choice in ORBIT_TYPE_PRESETS:
        inclination_deg, raan_deg = ORBIT_TYPE_PRESETS[choice]
        st.session_state.inclination_deg = inclination_deg
        st.session_state.raan_deg = raan_deg
        st.session_state["last_orbit_angles"] = (float(inclination_deg), float(raan_deg))


def _sync_orbit_type_from_angles() -> None:
    current_angles = (
        float(st.session_state.inclination_deg),
        float(st.session_state.raan_deg),
    )
    last_angles = st.session_state.get("last_orbit_angles")
    if last_angles is None:
        st.session_state["last_orbit_angles"] = current_angles
    elif (
        abs(current_angles[0] - last_angles[0]) > 1e-6
        or abs(current_angles[1] - last_angles[1]) > 1e-6
    ):
        st.session_state["last_orbit_angles"] = current_angles
        st.session_state.orbit_type = detect_orbit_type(current_angles[0], current_angles[1])


def render_solar_battery_section() -> BusSizingSettings:
    """Render Section 1 (Solar array & battery sizing) and return bus sizing settings."""
    with st.container(border=True):
        st.subheader(
            "1. Solar array & battery sizing",
            icon=":material/battery_charging_full:",
            anchor=False,
        )
        st.caption("Configure solar array peak power, battery storage capacity, and safe SoC limit.")

        row1 = st.columns(2)
        max_solar_w = row1[0].slider(
            "Solar array max power (W)",
            50.0,
            600.0,
            step=10.0,
            key="max_solar_w",
        )
        battery_wh = row1[1].slider(
            "Battery capacity (Wh)",
            100.0,
            1500.0,
            step=25.0,
            key="battery_wh",
        )

        row2 = st.columns(2)
        initial_soc = row2[0].slider(
            "Initial battery SoC (%)",
            5.0,
            100.0,
            step=0.5,
            key="initial_soc",
        )
        min_soc_limit = row2[1].slider(
            "Min safe SoC limit (%)",
            5.0,
            60.0,
            step=5.0,
            key="min_soc_limit",
        )

    return BusSizingSettings(
        max_solar_w=float(max_solar_w),
        battery_wh=float(battery_wh),
        initial_soc=float(initial_soc),
        min_soc_limit=float(min_soc_limit),
    )


def render_orbit_geometry_section() -> tuple[OrbitSidebarSettings, Any]:
    """Render Section 2 (Orbit & geometry) and return orbit settings plus a slot for derived metrics."""
    _sync_orbit_type_from_angles()
    with st.container(border=True):
        st.subheader("2. Orbit & geometry", icon=":material/public:", anchor=False)
        st.caption("Set orbital altitude, plane inclination/RAAN, and number of simulated orbits.")

        row1 = st.columns(3, vertical_alignment="bottom")
        altitude_km = row1[0].slider(
            "Orbit altitude (km)",
            200.0,
            2000.0,
            step=25.0,
            key="altitude_km",
        )
        row1[1].selectbox(
            "Orbit plane preset",
            options=["equatorial", "iss", "polar_noon", "sso_dawn_dusk", "custom"],
            format_func=lambda k: {
                "equatorial": "Equatorial (i=0°)",
                "iss": "Mid-inclination ISS (i=51.6°)",
                "polar_noon": "Polar noon-midnight (i=90°, Ω=0°)",
                "sso_dawn_dusk": "Sun-sync dawn-dusk (i=97.4°, Ω=90°)",
                "custom": "Custom inclination / RAAN",
            }[k],
            filter_mode=None,
            key="orbit_type",
            on_change=_on_orbit_type_change,
        )
        num_orbits = row1[2].slider(
            "Number of orbits",
            1.0,
            12.0,
            step=1.0,
            key="num_orbits",
        )

        row2 = st.columns(2)
        inclination_deg = row2[0].slider(
            "Inclination i (°)",
            0.0,
            110.0,
            step=0.5,
            key="inclination_deg",
        )
        raan_deg = row2[1].slider(
            "RAAN Ω (°)",
            0.0,
            180.0,
            step=5.0,
            key="raan_deg",
        )

        orbit_metrics_slot = st.empty()

    orbit_cfg = OrbitSidebarSettings(
        altitude_km=float(altitude_km),
        inclination_deg=float(inclination_deg),
        raan_deg=float(raan_deg),
        num_orbits=float(num_orbits),
    )
    return orbit_cfg, orbit_metrics_slot


def render_orbit_metrics_into(slot: Any, altitude_km: float, orbit_info: OrbitSummaryInfo) -> None:
    """Populate the derived orbital period, sunlit window, and eclipse window cards."""
    with slot.container():
        with st.grid(3, min_column_width=190):
            st.metric(
                f"Orbital period ({altitude_km:.0f} km)",
                f"{orbit_info.period_min:.2f} min",
                icon=":material/schedule:",
                border=True,
                height="stretch",
            )
            st.metric(
                "Sunlit window",
                f"{orbit_info.sun_min:.1f} min/orb",
                icon=":material/wb_sunny:",
                border=True,
                height="stretch",
            )
            st.metric(
                "Eclipse window",
                f"{orbit_info.ecl_min:.1f} min/orb",
                icon=":material/dark_mode:",
                border=True,
                height="stretch",
            )
