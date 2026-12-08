"""Dashboard tabs for per-orbit pass-capacity sweeps and analytical verification benchmarks."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ..capacity import (
    CapacitySweepConfig,
    CapacitySweepResult,
    PassTimingSpec,
    run_pass_capacity_sweep,
)
from ..dashboard_helpers import apply_bus_overrides, config_cache_key
from ..models import OrbitSpec, ScenarioConfig, SpacecraftConfig
from ..plotly_charts import build_capacity_sweep_figure, build_telemetry_figure
from ..verification import verification_summary_rows
from .state import SidebarConfig, cached_verify


def render_capacity_tab(active_sc: SpacecraftConfig, cfg: SidebarConfig) -> None:
    """Render the interactive per-orbit pass-capacity sweep controls, table, and chart."""
    st.subheader("Per-Orbit Pass Capacity & Brief Questions")
    st.markdown(
        "Sweeps `0` to `N` full **Imaging + Processing + Downlink** cycles per orbit using your "
        "current sidebar spacecraft sizing, orbit geometry, solar model, and initial SoC."
    )

    cols = st.columns(4)
    timing = PassTimingSpec(
        imaging_min=float(cols[0].number_input("Imaging Pass (min)", 1.0, 20.0, 4.0, 0.5)),
        processing_min=float(cols[1].number_input("Processing (min)", 1.0, 20.0, 5.0, 0.5)),
        downlink_min=float(cols[2].number_input("Downlink Pass (min)", 1.0, 20.0, 5.0, 0.5)),
    )
    max_passes = int(cols[3].number_input("Max Passes to Test", 1, 8, 5, 1))

    cap_key = config_cache_key(active_sc, cfg, timing, max_passes)
    if st.session_state.get("capacity_sweep_key") != cap_key:
        st.session_state.pop("capacity_sweep_result", None)

    if st.button("Run Pass Capacity Sweep", type="primary"):
        st.session_state.capacity_sweep_result = run_pass_capacity_sweep(
            active_sc,
            CapacitySweepConfig(
                orbit=cfg.orbit.to_orbit_spec(start_at="dawn", time_step_sec=10.0),
                solar_mode=cfg.modes.solar_mode,
                initial_soc_pct=cfg.bus.initial_soc,
                max_passes=max_passes,
                auto_eclipse_heaters=cfg.modes.auto_heaters,
                timing=timing,
            ),
        )
        st.session_state.capacity_sweep_key = cap_key

    sweep: CapacitySweepResult | None = st.session_state.get("capacity_sweep_result")
    if sweep is None:
        st.info("Click **Run Pass Capacity Sweep** to evaluate 0..N cycles/orbit.")
        return

    qcols = st.columns(3)
    qcols[0].metric(
        "1. Quiet Orbit Recovers?",
        "YES" if sweep.quiet_orbit_recovers else "NO",
        delta="0 passes/orbit",
        delta_color="normal" if sweep.quiet_orbit_recovers else "inverse",
    )
    qcols[1].metric(
        "2. Max Sustainable Passes",
        f"{sweep.max_sustainable_passes} / orbit",
        delta=f"Healthy in window: {sweep.max_healthy_passes}",
    )
    qcols[2].metric(
        "3. First Fatal Workload",
        f"{sweep.first_failing_passes} / orbit" if sweep.first_failing_passes is not None else "None",
        delta=f"Limit < {active_sc.battery.min_soc_pct:.0f}% SoC",
        delta_color="off",
    )

    sweep_df = pd.DataFrame(
        [
            {
                "Passes / Orbit": pt.passes_per_orbit,
                "Status": "HEALTHY" if pt.healthy else "DEAD",
                "Power Positive": "Yes" if pt.power_positive else "No",
                "Min SoC (%)": round(pt.min_soc_pct, 2),
                "Final SoC (%)": round(pt.final_soc_pct, 2),
                "Net Margin (Wh/orb)": round(pt.margin_wh_per_orbit, 2),
                "Breach Time (min)": round(pt.first_breach_time_min, 1)
                if pt.first_breach_time_min is not None
                else None,
            }
            for pt in sweep.points
        ]
    )
    st.dataframe(sweep_df, width="stretch", hide_index=True)
    st.plotly_chart(
        build_capacity_sweep_figure(sweep, min_soc_limit_pct=active_sc.battery.min_soc_pct),
        width="stretch",
    )


def render_verify_tab(active_sc: SpacecraftConfig, altitude_km: float) -> None:
    """Render the closed-form hand-calculation benchmark comparison tab."""
    st.subheader("Closed-Form Hand Calculation vs. Basilisk Verification")
    st.markdown(
        "Sets up a **1-orbit, constant-load, continuously sun-pointing** benchmark on an "
        "equatorial orbit using your current altitude, solar array wattage, and battery capacity, "
        "and checks that Basilisk's numerical integration matches closed-form orbital equations."
    )
    v_cols = st.columns(2)
    test_load_w = v_cols[0].slider("Constant Verification Bus Load (W)", 10.0, 150.0, 50.0, 5.0)
    test_init_soc = v_cols[1].slider(
        "Verification Initial SoC (%) — pick ~50-65% to avoid 100% cap clamping",
        20.0,
        80.0,
        60.0,
        5.0,
    )

    verify_scen = ScenarioConfig(
        name="Interactive Hand-Calculation Benchmark",
        description="Single-orbit constant-load equatorial verification benchmark.",
        orbit=OrbitSpec(
            altitude_km=float(altitude_km),
            inclination_deg=0.0,
            raan_deg=0.0,
            num_orbits=1.0,
            start_at="dawn",
            time_step_sec=2.0,
        ),
        default_activity="charging",
        default_component_modes={
            name: ("high" if name == "flight_computer" else next(iter(comp.modes.keys())))
            for name, comp in active_sc.components.items()
        },
        initial_soc_pct=float(test_init_soc),
        solar_mode="cosine_3d",
        normalize_solar_distance=True,
        auto_eclipse_heaters=False,
        events=[],
    )
    watt_overrides = {
        (name, "high" if name == "flight_computer" else next(iter(comp.modes.keys()))): (
            float(test_load_w) if name == "flight_computer" else 0.0
        )
        for name, comp in active_sc.components.items()
    }
    verify_sc = apply_bus_overrides(active_sc, component_watt_overrides=watt_overrides)

    bench, bench_res = cached_verify(verify_sc, verify_scen)
    if bench.passed:
        st.success(
            f"**VERIFICATION PASSED** — Final SoC agrees to **{bench.final_soc_diff_pct:.4f}%** "
            f"(`{bench.hand_final_soc_pct:.3f}%` hand formula vs `{bench.bsk_final_soc_pct:.3f}%` Basilisk)."
        )
    else:
        st.warning(f"Difference: {bench.final_soc_diff_pct:.4f}% SoC")

    ver_df = pd.DataFrame(
        [
            {
                "Metric": name,
                "Closed-Form Hand Formula": round(hand_val, 4),
                "Basilisk Simulation": round(bsk_val, 4),
                "Abs Difference": round(diff_val, 4),
            }
            for name, hand_val, bsk_val, diff_val in verification_summary_rows(bench)
        ]
    )
    st.dataframe(ver_df, width="stretch", hide_index=True)
    st.plotly_chart(build_telemetry_figure(bench_res, x_mode="minutes"), width="stretch")
