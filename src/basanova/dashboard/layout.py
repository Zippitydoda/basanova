"""Top-level Streamlit Mission Studio page orchestration, KPI cards, and error boundary."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import streamlit as st

from ..dashboard_helpers import events_to_dataframe
from ..models import ScenarioConfig, SpacecraftConfig
from ..paths import default_spacecraft_path
from ..results import SimulationResult
from .cache import cached_load_spacecraft, cached_run_simulation, discover_presets
from .sections_activities import render_activity_definitions_section
from .sections_components import (
    render_component_spec_section,
    render_spacecraft_download_into,
)
from .sections_schedule import render_schedule_section
from .sections_setup import (
    render_orbit_geometry_section,
    render_orbit_metrics_into,
    render_solar_battery_section,
)
from .sidebar import render_sidebar, render_sidebar_footer
from .state import (
    ACTIVITY_STATE,
    DASHBOARD_STATE,
    MissionConfig,
    OrbitSummaryInfo,
    StateKeys,
    assemble_active_configs,
    init_session_state,
)
from .tabs_analysis import render_capacity_tab, render_compare_tab, render_verify_tab
from .tabs_visuals import render_telemetry_tab, render_viz_tab

VISUAL_VIZ = ":material/public: 3D orbit visualizer"
VISUAL_TELEMETRY = ":material/show_chart: Telemetry & power"
ANALYSIS_COMPARE = ":material/compare: Compare runs"
ANALYSIS_CAPACITY = ":material/speed: Capacity sweep"
ANALYSIS_VERIFY = ":material/verified: Hand-calc verification"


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
    active_scenario: ScenarioConfig,
    cfg: MissionConfig,
    orbit_info: OrbitSummaryInfo,
) -> None:
    summary = result.summary
    with st.container(horizontal=True, vertical_alignment="center"):
        st.badge(active_scenario.name, icon=":material/rocket_launch:", color="primary")
        st.badge(
            f"{cfg.orbit.altitude_km:.0f} km · i={cfg.orbit.inclination_deg:.1f}° · {summary.num_orbits:g} orb",
            icon=":material/public:",
            color="blue",
        )
        st.badge(
            f"{orbit_info.sun_min:.1f}m sun · {orbit_info.ecl_min:.1f}m eclipse",
            icon=":material/wb_sunny:",
            color="orange",
        )
        if summary.healthy:
            st.badge("Battery healthy", icon=":material/verified:", color="green")
        else:
            st.badge("Battery breach", icon=":material/error:", color="red")


def _render_kpis(
    result: SimulationResult,
    active_scenario: ScenarioConfig,
    cfg: MissionConfig,
    orbit_info: OrbitSummaryInfo,
) -> None:
    summary = result.summary
    _render_mission_badges(result, active_scenario, cfg, orbit_info)

    margin_per_orbit = summary.net_energy_generated_minus_load_wh / summary.num_orbits
    if summary.healthy:
        power_balance_note = (
            f"Power positive ({margin_per_orbit:+.2f} Wh/orbit)"
            if summary.power_positive
            else (
                f"Net energy deficit ({margin_per_orbit:+.2f} Wh/orbit — "
                "survives window, but will eventually drain over more orbits)"
            )
        )
        st.success(
            f"Lowest SoC reached: **{summary.min_soc_pct:.2f}%** "
            f"(limit >= {summary.min_soc_limit_pct:.0f}%). {power_balance_note}.",
            title="Battery healthy (pass)",
            icon=":material/battery_charging_full:",
        )
    else:
        breach_note = (
            f"at **t = {summary.first_breach_time_min:.1f} min**"
            if summary.first_breach_time_min is not None
            else ""
        )
        st.error(
            f"Crossed below {summary.min_soc_limit_pct:.0f}% SoC {breach_note}, "
            f"reaching a minimum of **{summary.min_soc_pct:.2f}%**.",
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
            "HEALTHY" if summary.healthy else "DEAD",
            delta="Power positive" if summary.power_positive else "Energy deficit",
            delta_color="normal" if summary.power_positive else "inverse",
            delta_arrow="off",
            icon=":material/verified:" if summary.healthy else ":material/dangerous:",
            help="Overall pass/fail verdict against the configured minimum safe SoC threshold.",
            chart_data=soc_spark,
            chart_type="area",
            border=True,
            height="stretch",
        )
        st.metric(
            "Lowest SoC",
            f"{summary.min_soc_pct:.2f}%",
            delta=_signed_delta(summary.min_soc_pct - summary.min_soc_limit_pct, "{:+.2f}%"),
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
            f"{summary.final_soc_pct:.2f}%",
            delta=_signed_delta(summary.net_soc_change_pct, "{:+.2f}%"),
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
            f"{summary.total_energy_generated_wh:.1f} Wh",
            delta=f"avg {summary.avg_solar_power_w:.1f} W",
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
            f"{summary.total_energy_consumed_wh:.1f} Wh",
            delta=f"avg {summary.avg_load_power_w:.1f} W",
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
            f"{margin_per_orbit:+.2f} Wh",
            delta=_signed_delta(summary.net_energy_generated_minus_load_wh, "{:+.1f} Wh"),
            delta_description="total",
            icon=":material/balance:",
            help="Average net energy balance per orbit (solar generated minus bus load).",
            chart_data=net_spark,
            chart_type="bar",
            border=True,
            height="stretch",
        )


def _render_analysis_drawer(active_spacecraft: SpacecraftConfig, cfg: MissionConfig) -> None:
    analysis_exp = st.expander(
        "Analysis & verification",
        icon=":material/analytics:",
        expanded=False,
        on_change="rerun",
        key=StateKeys.ANALYSIS_VERIFY_EXP,
    )
    if analysis_exp.open:
        with analysis_exp:
            analysis_view = str(
                st.segmented_control(
                    "Analysis tool",
                    options=[ANALYSIS_COMPARE, ANALYSIS_CAPACITY, ANALYSIS_VERIFY],
                    default=ANALYSIS_COMPARE,
                    required=True,
                    label_visibility="collapsed",
                    key=StateKeys.ANALYSIS_VIEW,
                )
                or ANALYSIS_COMPARE
            )
            if analysis_view == ANALYSIS_COMPARE:
                render_compare_tab()
            elif analysis_view == ANALYSIS_CAPACITY:
                render_capacity_tab(active_spacecraft, cfg)
            else:
                render_verify_tab(active_spacecraft, cfg.orbit.altitude_km)


def build_active_simulation(
    base_spacecraft: SpacecraftConfig,
    cfg: MissionConfig,
    presets: dict[str, Path],
) -> tuple[SpacecraftConfig, ScenarioConfig, SimulationResult]:
    """Assemble active configs from dashboard state, execute Basilisk, and guard UI errors."""
    base_scenario = DASHBOARD_STATE.base_scenario
    try:
        active_spacecraft, active_scenario = assemble_active_configs(base_spacecraft, cfg)
        result = cached_run_simulation(active_spacecraft, active_scenario)
    except (ValueError, RuntimeError, OSError) as exc:
        err_title = "Configuration error" if isinstance(exc, ValueError) else "Simulation runtime error"
        st.error(str(exc), title=err_title, icon=":material/error:")
        with st.container(horizontal=True):
            st.button(
                "Revert schedule to preset",
                icon=":material/undo:",
                key=StateKeys.REVERT_SCHEDULE_BTN,
                on_click=DASHBOARD_STATE.update_schedule,
                args=(events_to_dataframe(base_scenario.events),),
            )
            st.button(
                "Reset preset",
                icon=":material/restart_alt:",
                key=StateKeys.ERROR_RESET_PRESET_BTN,
                on_click=DASHBOARD_STATE.select_preset,
                args=(base_spacecraft, presets),
            )
        st.stop()

    return active_spacecraft, active_scenario, result


def run_dashboard() -> None:
    """Render the interactive Streamlit mission studio."""
    st.set_page_config(
        page_title="B.A.S.A. Nova",
        page_icon=":material/satellite_alt:",
        layout="wide",
    )

    try:
        base_spacecraft = cached_load_spacecraft(str(default_spacecraft_path()))
        presets = discover_presets()
        init_session_state(base_spacecraft, presets)
    except (ValueError, RuntimeError, OSError) as exc:
        st.error(str(exc), title="Startup configuration error", icon=":material/error:")
        st.stop()

    selected_preset = render_sidebar(base_spacecraft, presets)
    preset_error = DASHBOARD_STATE.pop_preset_error()
    if preset_error:
        st.error(preset_error, title="Scenario file error", icon=":material/error:")

    st.title(
        "B.A.S.A. Nova — Mission Studio",
        icon=":material/satellite_alt:",
        anchor=False,
    )

    bus_cfg = render_solar_battery_section()
    orbit_cfg, orbit_metrics_slot = render_orbit_geometry_section()
    yaml_download_slot = render_component_spec_section(base_spacecraft)
    render_activity_definitions_section(base_spacecraft)
    render_schedule_section(ACTIVITY_STATE.active_activities(base_spacecraft))
    cfg = MissionConfig(selected_preset=selected_preset, orbit=orbit_cfg, bus=bus_cfg)

    with st.skeleton(height=360):
        active_spacecraft, active_scenario, result = build_active_simulation(base_spacecraft, cfg, presets)
        orbit_info = OrbitSummaryInfo(
            period_min=result.orbital_period_sec / 60.0,
            sun_min=result.summary.sunlight_fraction * (result.orbital_period_sec / 60.0),
            ecl_min=result.summary.eclipse_duration_min_per_orbit,
        )
        _render_kpis(result, active_scenario, cfg, orbit_info)

    render_orbit_metrics_into(orbit_metrics_slot, cfg.orbit.altitude_km, orbit_info)
    render_spacecraft_download_into(yaml_download_slot, active_spacecraft)
    render_sidebar_footer(result, cfg, orbit_info)

    visual_view = str(
        st.segmented_control(
            "Visual workspace",
            options=[VISUAL_VIZ, VISUAL_TELEMETRY],
            default=VISUAL_VIZ,
            required=True,
            label_visibility="collapsed",
            key=StateKeys.ACTIVE_VISUAL_VIEW,
        )
        or VISUAL_VIZ
    )
    if visual_view == VISUAL_VIZ:
        render_viz_tab(result, active_spacecraft, active_scenario, cfg)
    else:
        render_telemetry_tab(result)

    _render_analysis_drawer(active_spacecraft, cfg)
