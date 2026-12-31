"""Main-page input sections for solar array/battery sizing and orbit/geometry configuration."""

from __future__ import annotations

from typing import Any

import streamlit as st

from .state import (
    DASHBOARD_STATE,
    BusSizingSettings,
    OrbitSidebarSettings,
    OrbitSummaryInfo,
    StateKeys,
)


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
            *DASHBOARD_STATE.slider_bounds(StateKeys.MAX_SOLAR_W),
            step=10.0,
            key=StateKeys.MAX_SOLAR_W,
        )
        battery_wh = row1[1].slider(
            "Battery capacity (Wh)",
            *DASHBOARD_STATE.slider_bounds(StateKeys.BATTERY_WH),
            step=25.0,
            key=StateKeys.BATTERY_WH,
        )

        row2 = st.columns(2)
        initial_soc = row2[0].slider(
            "Initial battery SoC (%)",
            *DASHBOARD_STATE.slider_bounds(StateKeys.INITIAL_SOC),
            step=0.5,
            key=StateKeys.INITIAL_SOC,
        )
        min_soc_limit = row2[1].slider(
            "Min safe SoC limit (%)",
            *DASHBOARD_STATE.slider_bounds(StateKeys.MIN_SOC_LIMIT),
            step=5.0,
            key=StateKeys.MIN_SOC_LIMIT,
        )

    return BusSizingSettings(
        max_solar_w=float(max_solar_w),
        battery_wh=float(battery_wh),
        initial_soc=float(initial_soc),
        min_soc_limit=float(min_soc_limit),
    )


def render_orbit_geometry_section() -> tuple[OrbitSidebarSettings, Any]:
    """Render Section 2 (Orbit & geometry) and return orbit settings plus a slot for derived metrics."""
    DASHBOARD_STATE.sync_orbit_type_from_angles()
    with st.container(border=True):
        st.subheader("2. Orbit & geometry", icon=":material/public:", anchor=False)
        st.caption("Set orbital altitude, plane inclination/RAAN, and number of simulated orbits.")

        with st.grid(3, min_column_width=210, vertical_alignment="bottom"):
            altitude_km = st.slider(
                "Orbit altitude (km)",
                *DASHBOARD_STATE.slider_bounds(StateKeys.ALTITUDE_KM),
                step=25.0,
                key=StateKeys.ALTITUDE_KM,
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
                filter_mode=None,
                key=StateKeys.ORBIT_TYPE,
                on_change=DASHBOARD_STATE.apply_orbit_preset,
            )
            num_orbits = st.slider(
                "Number of orbits",
                *DASHBOARD_STATE.slider_bounds(StateKeys.NUM_ORBITS),
                step=1.0,
                key=StateKeys.NUM_ORBITS,
            )

        row2 = st.columns(2)
        inclination_deg = row2[0].slider(
            "Inclination i (°)",
            *DASHBOARD_STATE.slider_bounds(StateKeys.INCLINATION_DEG),
            step=0.5,
            key=StateKeys.INCLINATION_DEG,
        )
        raan_deg = row2[1].slider(
            "RAAN Ω (°)",
            *DASHBOARD_STATE.slider_bounds(StateKeys.RAAN_DEG),
            step=5.0,
            key=StateKeys.RAAN_DEG,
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
