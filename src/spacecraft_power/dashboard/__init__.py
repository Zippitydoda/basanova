"""Interactive Streamlit Mission Studio package for spacecraft power and orbit analysis."""

from __future__ import annotations

import numpy as np
import streamlit as st

from ..models import ScenarioConfig
from ..paths import default_spacecraft_path
from ..simulation import SimulationResult
from .sidebar import render_sidebar
from .state import (
    MAX_PINNED_RUNS,
    OrbitSummaryInfo,
    SidebarConfig,
    build_active_simulation,
    cached_load_spacecraft,
    discover_presets,
    init_session_state,
)
from .tabs_analysis import render_capacity_tab, render_verify_tab
from .tabs_mission import render_compare_tab, render_editor_tab
from .tabs_visuals import render_telemetry_tab, render_viz_tab

__all__ = [
    "TAB_CAPACITY",
    "TAB_COMPARE",
    "TAB_EDITOR",
    "TAB_TELEMETRY",
    "TAB_VERIFY",
    "TAB_VIZ",
    "run_dashboard",
]

TAB_VIZ = ":material/public: 3D orbit visualizer"
TAB_TELEMETRY = ":material/show_chart: Telemetry & power"
TAB_EDITOR = ":material/edit_calendar: Schedule & components"
TAB_COMPARE = ":material/compare: Compare runs"
TAB_CAPACITY = ":material/speed: Capacity sweep"
TAB_VERIFY = ":material/verified: Hand-calc verification"


def _signed_delta(value: float, fmt: str) -> int | str:
    if abs(value) < 1e-9:
        return 0
    return fmt.format(value)


def _sparkline(series: np.ndarray, max_points: int = 48) -> list[float]:
    n = len(series)
    if n == 0:
        return []
    if n <= max_points:
        return [round(float(v), 2) for v in series]
    idx = np.linspace(0, n - 1, max_points, dtype=int)
    return [round(float(series[i]), 2) for i in idx]


def _render_mission_badges(
    result: SimulationResult,
    active_scen: ScenarioConfig,
    cfg: SidebarConfig,
    orbit_info: OrbitSummaryInfo,
) -> None:
    s = result.summary
    with st.container(horizontal=True, vertical_alignment="center"):
        st.badge(active_scen.name, icon=":material/rocket_launch:", color="primary")
        st.badge(
            f"{cfg.orbit.altitude_km:.0f} km · i={cfg.orbit.inclination_deg:.1f}° · {s.num_orbits:g} orb",
            icon=":material/public:",
            color="blue",
        )
        st.badge(
            f"{orbit_info.sun_min:.1f}m sun · {orbit_info.ecl_min:.1f}m eclipse",
            icon=":material/wb_sunny:",
            color="orange",
        )
        if s.healthy:
            st.badge("Battery healthy", icon=":material/verified:", color="green")
        else:
            st.badge("Battery breach", icon=":material/error:", color="red")


def _render_kpis(
    result: SimulationResult,
    active_scen: ScenarioConfig,
    cfg: SidebarConfig,
    orbit_info: OrbitSummaryInfo,
) -> None:
    s = result.summary
    _render_mission_badges(result, active_scen, cfg, orbit_info)

    margin_per_orb = s.net_energy_generated_minus_load_wh / s.num_orbits
    if s.healthy:
        ppos_note = (
            f"Power positive ({margin_per_orb:+.2f} Wh/orbit)"
            if s.power_positive
            else (
                f"Net energy deficit ({margin_per_orb:+.2f} Wh/orbit — "
                "survives window, but will eventually drain over more orbits)"
            )
        )
        st.success(
            f"Lowest SoC reached: **{s.min_soc_pct:.2f}%** "
            f"(limit >= {s.min_soc_limit_pct:.0f}%). {ppos_note}.",
            title="Battery healthy (pass)",
            icon=":material/battery_charging_full:",
        )
    else:
        breach_txt = (
            f"at **t = {s.first_breach_time_min:.1f} min**"
            if s.first_breach_time_min is not None
            else ""
        )
        st.error(
            f"Crossed below {s.min_soc_limit_pct:.0f}% SoC {breach_txt}, "
            f"reaching a minimum of **{s.min_soc_pct:.2f}%**.",
            title="Battery limit broken — spacecraft dead (fail)",
            icon=":material/battery_alert:",
        )

    soc_spark = _sparkline(result.battery_soc_pct, max_points=48)
    solar_spark = _sparkline(result.solar_power_w, max_points=48)
    load_spark = _sparkline(result.total_load_w, max_points=48)
    net_spark = _sparkline(result.net_power_w, max_points=32)

    with st.grid(3, min_column_width=230):
        st.metric(
            "Mission verdict",
            "HEALTHY" if s.healthy else "DEAD",
            delta="Power positive" if s.power_positive else "Energy deficit",
            delta_color="normal" if s.power_positive else "inverse",
            delta_arrow="off",
            icon=":material/verified:" if s.healthy else ":material/dangerous:",
            help="Overall pass/fail verdict against the configured minimum safe SoC threshold.",
            chart_data=soc_spark,
            chart_type="area",
            border=True,
            height="stretch",
        )
        st.metric(
            "Lowest SoC",
            f"{s.min_soc_pct:.2f}%",
            delta=_signed_delta(s.min_soc_pct - s.min_soc_limit_pct, "{:+.2f}%"),
            delta_description="vs limit",
            icon=":material/battery_2_bar:",
            help="Minimum battery state of charge reached across the simulated window.",
            chart_data=soc_spark,
            chart_type="line",
            border=True,
            height="stretch",
        )
        st.metric(
            "Final SoC",
            f"{s.final_soc_pct:.2f}%",
            delta=_signed_delta(s.net_soc_change_pct, "{:+.2f}%"),
            delta_description="vs start",
            icon=":material/battery_charging_full:",
            help="Ending battery state of charge compared with initial SoC.",
            chart_data=soc_spark,
            chart_type="area",
            border=True,
            height="stretch",
        )
        st.metric(
            "Solar generated",
            f"{s.total_energy_generated_wh:.1f} Wh",
            delta=f"avg {s.avg_solar_power_w:.1f} W",
            delta_color="off",
            delta_arrow="off",
            icon=":material/solar_power:",
            help="Total solar array energy harvested across all simulated orbits.",
            chart_data=solar_spark,
            chart_type="area",
            border=True,
            height="stretch",
        )
        st.metric(
            "Total bus load",
            f"{s.total_energy_consumed_wh:.1f} Wh",
            delta=f"avg {s.avg_load_power_w:.1f} W",
            delta_color="off",
            delta_arrow="off",
            icon=":material/bolt:",
            help="Cumulative spacecraft subsystem electrical energy consumed.",
            chart_data=load_spark,
            chart_type="line",
            border=True,
            height="stretch",
        )
        st.metric(
            "Margin / orbit",
            f"{margin_per_orb:+.2f} Wh",
            delta=_signed_delta(s.net_energy_generated_minus_load_wh, "{:+.1f} Wh"),
            delta_description="total",
            icon=":material/balance:",
            help="Average net energy balance per orbit (solar generated minus bus load).",
            chart_data=net_spark,
            chart_type="bar",
            border=True,
            height="stretch",
        )


def _render_pin_bar(result: SimulationResult, cfg: SidebarConfig) -> None:
    default_pin_label = (
        f"{cfg.selected_preset.replace('_', ' ').title()} | "
        f"{cfg.orbit.altitude_km:.0f}km i={cfg.orbit.inclination_deg:.0f}° | "
        f"{cfg.bus.max_solar_w:.0f}W/{cfg.bus.battery_wh:.0f}Wh | {cfg.modes.solar_mode}"
    )
    if st.session_state.get("pin_label_source") != default_pin_label:
        st.session_state.pin_label_source = default_pin_label
        st.session_state.pin_run_label = default_pin_label

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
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
                key="save_run_btn",
            )
            pinned_badge = st.empty()

    if save_clicked:
        if len(st.session_state.pinned_runs) >= MAX_PINNED_RUNS:
            st.warning(
                f"Comparison list reached the {MAX_PINNED_RUNS}-run limit. "
                "Clear or remove runs before saving more.",
                title="Comparison limit reached",
                icon=":material/warning:",
            )
        else:
            existing_names = {lbl for lbl, _ in st.session_state.pinned_runs}
            final_lbl = run_label.strip() or default_pin_label
            suffix = 2
            while final_lbl in existing_names:
                final_lbl = f"{run_label.strip() or default_pin_label} ({suffix})"
                suffix += 1
            st.session_state.pinned_runs.append((final_lbl, result))
            st.session_state.pop("compare_displayed_runs", None)
            st.toast(f"Saved '{final_lbl}' to Compare runs tab.", icon=":material/bookmark_added:")

    pinned_badge.badge(
        f"Pinned: {len(st.session_state.pinned_runs)}/{MAX_PINNED_RUNS}",
        icon=":material/bookmarks:",
        color="gray",
    )


def run_dashboard() -> None:
    """Render the interactive Streamlit mission studio."""
    st.set_page_config(
        page_title="Spacecraft power model (Basilisk)",
        page_icon=":material/satellite_alt:",
        layout="wide",
    )

    base_sc = cached_load_spacecraft(str(default_spacecraft_path()))
    presets = discover_presets()
    init_session_state(base_sc, presets)

    cfg = render_sidebar(base_sc, presets)

    st.title(
        "Spacecraft power & orbit mission studio",
        icon=":material/satellite_alt:",
        anchor=False,
    )
    with st.skeleton(height=360):
        active_sc, active_scen, result = build_active_simulation(base_sc, cfg)
        period_min = result.orbital_period_sec / 60.0
        orbit_info = OrbitSummaryInfo(
            period_min=period_min,
            sun_min=result.summary.sunlight_fraction * period_min,
            ecl_min=result.summary.eclipse_duration_min_per_orbit,
        )
        _render_kpis(result, active_scen, cfg, orbit_info)

    with st.sidebar:
        with st.container(border=True):
            st.caption(
                f":material/wb_sunny: Sunlight **{orbit_info.sun_min:.1f} min/orb** "
                f"({result.summary.sunlight_fraction * 100:.1f}%)  \n"
                f":material/dark_mode: Eclipse **{orbit_info.ecl_min:.1f} min/orb** · "
                f"Period **{orbit_info.period_min:.1f} min**"
            )

    _render_pin_bar(result, cfg)

    tabs = st.tabs(
        [
            TAB_VIZ,
            TAB_TELEMETRY,
            TAB_EDITOR,
            TAB_COMPARE,
            TAB_CAPACITY,
            TAB_VERIFY,
        ],
        key="active_tab",
        on_change="rerun",
    )
    if tabs[0].open:
        with tabs[0]:
            render_viz_tab(result, active_sc, active_scen, cfg)
    if tabs[1].open:
        with tabs[1]:
            render_telemetry_tab(result, cfg)
    if tabs[2].open:
        with tabs[2]:
            render_editor_tab(active_sc, active_scen, cfg, orbit_info)
    if tabs[3].open:
        with tabs[3]:
            render_compare_tab(base_sc, active_sc, active_scen, presets)
    if tabs[4].open:
        with tabs[4]:
            render_capacity_tab(active_sc, cfg)
    if tabs[5].open:
        with tabs[5]:
            render_verify_tab(active_sc, cfg.orbit.altitude_km)
