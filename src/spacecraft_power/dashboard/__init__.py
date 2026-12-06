"""Interactive Streamlit Mission Studio package for spacecraft power and orbit analysis."""

from __future__ import annotations

import streamlit as st

from ..models import ScenarioConfig
from ..paths import default_spacecraft_path
from ..simulation import SimulationResult, compute_orbit_parameters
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

__all__ = ["run_dashboard"]


def _render_kpis(result: SimulationResult, active_scen: ScenarioConfig) -> None:
    s = result.summary
    st.title(f"Spacecraft Power & Orbit Mission Studio — {active_scen.name}")
    margin_per_orb = s.net_energy_generated_minus_load_wh / s.num_orbits
    if s.healthy:
        ppos_note = (
            f"Power Positive ({margin_per_orb:+.2f} Wh/orbit)"
            if s.power_positive
            else (
                f"Net Energy Deficit ({margin_per_orb:+.2f} Wh/orbit — "
                "survives window, but will eventually drain over more orbits)"
            )
        )
        st.success(
            f"**BATTERY HEALTHY (PASS)** — Lowest SoC reached: **{s.min_soc_pct:.2f}%** "
            f"(limit >= {s.min_soc_limit_pct:.0f}%). {ppos_note}."
        )
    else:
        breach_txt = (
            f"at **t = {s.first_breach_time_min:.1f} min**"
            if s.first_breach_time_min is not None
            else ""
        )
        st.error(
            f"**BATTERY LIMIT BROKEN — SPACECRAFT DEAD (FAIL)** — Crossed below {s.min_soc_limit_pct:.0f}% SoC "
            f"{breach_txt}, reaching a minimum of **{s.min_soc_pct:.2f}%**."
        )

    cols = st.columns(6)
    cols[0].metric(
        "Verdict",
        "HEALTHY" if s.healthy else "DEAD",
        delta="Power +" if s.power_positive else "Deficit",
        delta_color="normal" if s.power_positive else "inverse",
    )
    cols[1].metric("Lowest SoC", f"{s.min_soc_pct:.2f}%", delta=f"{s.min_soc_pct - s.min_soc_limit_pct:+.2f}% vs limit")
    cols[2].metric("Final SoC", f"{s.final_soc_pct:.2f}%", delta=f"{s.net_soc_change_pct:+.2f}% vs start")
    cols[3].metric(
        "Solar Generated",
        f"{s.total_energy_generated_wh:.1f} Wh",
        delta=f"avg {s.avg_solar_power_w:.1f} W",
        delta_color="off",
    )
    cols[4].metric(
        "Total Bus Load",
        f"{s.total_energy_consumed_wh:.1f} Wh",
        delta=f"avg {s.avg_load_power_w:.1f} W",
        delta_color="off",
    )
    cols[5].metric(
        "Margin / Orbit",
        f"{margin_per_orb:+.2f} Wh",
        delta=f"{s.net_energy_generated_minus_load_wh:+.1f} Wh total",
    )


def _render_pin_bar(result: SimulationResult, cfg: SidebarConfig) -> None:
    default_pin_label = (
        f"{cfg.selected_preset.replace('_', ' ').title()} | "
        f"{cfg.orbit.altitude_km:.0f}km i={cfg.orbit.inclination_deg:.0f}° | "
        f"{cfg.bus.max_solar_w:.0f}W/{cfg.bus.battery_wh:.0f}Wh | {cfg.modes.solar_mode}"
    )
    pin_cols = st.columns([3.2, 1.3, 1.0])
    run_label = pin_cols[0].text_input(
        "Run Label for Comparison",
        value=default_pin_label,
        label_visibility="collapsed",
        placeholder="Name this run to compare...",
    )
    if pin_cols[1].button("Save Run to Comparison", width="stretch", type="primary"):
        if len(st.session_state.pinned_runs) >= MAX_PINNED_RUNS:
            st.warning(
                f"Comparison list reached the {MAX_PINNED_RUNS}-run limit. "
                "Clear or remove runs before saving more."
            )
        else:
            existing_names = {lbl for lbl, _ in st.session_state.pinned_runs}
            final_lbl = run_label.strip() or default_pin_label
            suffix = 2
            while final_lbl in existing_names:
                final_lbl = f"{run_label.strip()} ({suffix})"
                suffix += 1
            st.session_state.pinned_runs.append((final_lbl, result))
            st.toast(f"Saved '{final_lbl}' to Compare Runs tab!")
    pin_cols[2].info(f"Pinned Runs: **{len(st.session_state.pinned_runs)}/{MAX_PINNED_RUNS}**")


def run_dashboard() -> None:
    """Render the interactive Streamlit mission studio."""
    st.set_page_config(page_title="Spacecraft Power Model (Basilisk)", layout="wide")

    base_sc = cached_load_spacecraft(str(default_spacecraft_path()))
    presets = discover_presets()
    init_session_state(base_sc, presets)

    cfg = render_sidebar(base_sc, presets)
    active_sc, active_scen, result = build_active_simulation(base_sc, cfg)

    _, _, _, period_sec, _ = compute_orbit_parameters(
        cfg.orbit.altitude_km,
        inclination_deg=cfg.orbit.inclination_deg,
        raan_deg=cfg.orbit.raan_deg,
    )
    period_min = period_sec / 60.0
    orbit_info = OrbitSummaryInfo(
        period_min=period_min,
        sun_min=result.summary.sunlight_fraction * period_min,
        ecl_min=result.summary.eclipse_duration_min_per_orbit,
    )
    st.sidebar.caption(
        f"Simulated Sunlight: **{orbit_info.sun_min:.1f} min/orb** "
        f"({result.summary.sunlight_fraction * 100:.1f}%) | "
        f"Eclipse: **{orbit_info.ecl_min:.1f} min/orb**"
    )

    _render_kpis(result, active_scen)
    _render_pin_bar(result, cfg)

    tabs = st.tabs(
        [
            "3D Orbit & Attitude Visualizer",
            "Telemetry & Power Plots",
            "Edit Schedule & Components",
            f"Compare Runs ({len(st.session_state.pinned_runs)})",
            "Capacity Sweep",
            "Hand-Calc Verification",
        ]
    )
    with tabs[0]:
        render_viz_tab(result, active_sc, active_scen, cfg)
    with tabs[1]:
        render_telemetry_tab(result, cfg)
    with tabs[2]:
        render_editor_tab(active_sc, active_scen, cfg, orbit_info)
    with tabs[3]:
        render_compare_tab(base_sc, active_sc, active_scen, presets)
    with tabs[4]:
        render_capacity_tab(active_sc, cfg)
    with tabs[5]:
        render_verify_tab(active_sc, cfg.orbit.altitude_km)
