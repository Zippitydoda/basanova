"""Dashboard tabs for run comparison, pass-capacity sweeps, and analytical verification."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ..capacity import (
    CapacitySweepConfig,
    PassTimingSpec,
    usable_orbit_min,
)
from ..dashboard_helpers import comparison_summary_df, config_cache_key
from ..models import SpacecraftConfig
from ..verification import build_constant_load_benchmark_configs, verification_summary_rows
from .cache import (
    active_theme_type,
    cached_capacity_sweep_figure,
    cached_comparison_figure,
    cached_pass_capacity_sweep,
    cached_telemetry_figure,
    cached_verify,
)
from .state import DASHBOARD_STATE, MissionConfig, StateKeys


def _render_compare_results() -> None:
    pinned_runs = DASHBOARD_STATE.pinned_runs
    all_labels = [label for label, _ in pinned_runs]
    filter_cols = st.columns([4, 1], vertical_alignment="bottom")
    chosen_labels = filter_cols[0].multiselect(
        "Displayed runs",
        options=all_labels,
        default=all_labels,
        filter_mode=None,
        key=StateKeys.COMPARE_DISPLAYED_RUNS,
    )
    filter_cols[1].button(
        "Clear all pinned runs",
        icon=":material/delete_sweep:",
        width="stretch",
        key=StateKeys.CLEAR_PINNED_RUNS_BTN,
        on_click=DASHBOARD_STATE.clear_pinned_runs,
    )

    filtered_runs = [(label, result) for label, result in pinned_runs if label in chosen_labels]
    if filtered_runs:
        compare_key = "|".join(
            f"{label}:{config_cache_key(result.spacecraft, result.scenario)}" for label, result in filtered_runs
        )
        with st.container(border=True):
            st.markdown("**Run summary table**")
            st.dataframe(
                comparison_summary_df(filtered_runs),
                hide_index=True,
                key=StateKeys.COMPARE_SUMMARY_DF,
                column_config={
                    "Min SoC (%)": st.column_config.ProgressColumn(
                        "Min SoC", min_value=0.0, max_value=100.0, format="%.1f%%"
                    ),
                    "Final SoC (%)": st.column_config.ProgressColumn(
                        "Final SoC", min_value=0.0, max_value=100.0, format="%.1f%%"
                    ),
                },
                alt=f"Side-by-side power and SoC summary across {len(filtered_runs)} pinned runs",
            )
        with st.container(border=True):
            st.markdown("**Overlaid battery & solar comparison**")
            st.plotly_chart(
                cached_comparison_figure(
                    filtered_runs,
                    compare_key,
                    "orbits",
                    theme=active_theme_type(),
                ),
                key=StateKeys.COMPARE_CHART,
                alt=f"Overlaid battery SoC and solar generation comparison across {len(filtered_runs)} pinned runs",
            )


@st.fragment
def render_compare_tab() -> None:
    """Render pinned-runs summary table and overlaid multi-run comparison plots."""
    if not DASHBOARD_STATE.pinned_runs:
        st.info(
            "Adjust parameters and click **Save run to comparison** in the sidebar to compare "
            "multiple runs side by side.",
            title="No runs pinned yet",
            icon=":material/bookmarks:",
        )
        return

    _render_compare_results()


def _render_capacity_truncation_notice(
    tested_max: int,
    max_passes: int,
    orbital_period_min: float,
    timing: PassTimingSpec,
) -> None:
    if tested_max >= max_passes:
        return
    cycle_min = timing.cycle_duration_min
    usable_min = usable_orbit_min(orbital_period_min)
    st.info(
        f"Stopped at **{tested_max} passes/orbit**: {tested_max + 1} cycles require "
        f"{(tested_max + 1) * cycle_min:.1f} min, which exceeds the {usable_min:.1f} min "
        f"usable window of the {orbital_period_min:.1f} min orbital period "
        f"({cycle_min:.1f} min/cycle including {4.0 * timing.slew_min:.1f} min of slews). "
        "Shorten pass durations or raise orbit altitude to test more passes.",
        title="Orbital period limit reached",
        icon=":material/schedule:",
    )


@st.fragment
def render_capacity_tab(active_spacecraft: SpacecraftConfig, cfg: MissionConfig) -> None:
    """Render the interactive per-orbit pass-capacity sweep controls, table, and chart."""
    with st.container(border=True):
        st.subheader("Per-orbit pass capacity", icon=":material/speed:", anchor=False)
        st.caption(
            "Sweeps 0 to N full Imaging + Processing + Downlink cycles per orbit using your "
            "current spacecraft sizing, orbit geometry, and initial SoC from Sections 1–2."
        )

        with st.form(StateKeys.CAPACITY_FORM, border=False):
            with st.grid(4, min_column_width=170):
                imaging_min = float(
                    st.number_input(
                        "Imaging pass (min)",
                        min_value=1.0,
                        max_value=20.0,
                        value=4.0,
                        step=0.5,
                        key=StateKeys.CAP_IMAGING_MIN,
                        persist_state="page",
                    )
                )
                processing_min = float(
                    st.number_input(
                        "Processing (min)",
                        min_value=1.0,
                        max_value=20.0,
                        value=5.0,
                        step=0.5,
                        key=StateKeys.CAP_PROCESSING_MIN,
                        persist_state="page",
                    )
                )
                downlink_min = float(
                    st.number_input(
                        "Downlink pass (min)",
                        min_value=1.0,
                        max_value=20.0,
                        value=5.0,
                        step=0.5,
                        key=StateKeys.CAP_DOWNLINK_MIN,
                        persist_state="page",
                    )
                )
                max_passes = int(
                    st.number_input(
                        "Max passes to test",
                        min_value=1,
                        max_value=8,
                        value=5,
                        step=1,
                        key=StateKeys.CAP_MAX_PASSES,
                        persist_state="page",
                    )
                )
            timing = PassTimingSpec(
                imaging_min=imaging_min,
                processing_min=processing_min,
                downlink_min=downlink_min,
            )
            run_clicked = st.form_submit_button(
                "Run pass capacity sweep",
                type="primary",
                icon=":material/play_arrow:",
            )

    sweep_cache_key = config_cache_key(active_spacecraft, cfg, timing, max_passes)
    sweep = DASHBOARD_STATE.capacity_sweep_state(sweep_cache_key)
    if run_clicked:
        with st.skeleton(height=420):
            new_sweep = cached_pass_capacity_sweep(
                active_spacecraft,
                CapacitySweepConfig(
                    orbit=cfg.orbit.to_orbit_spec(start_at="dawn", time_step_sec=10.0),
                    initial_soc_pct=cfg.bus.initial_soc,
                    max_passes=max_passes,
                    timing=timing,
                ),
            )
            sweep = DASHBOARD_STATE.capacity_sweep_state(sweep_cache_key, result=new_sweep)

    if sweep is None:
        st.info(
            "Click **Run pass capacity sweep** to evaluate 0 to N imaging, processing, and downlink cycles per orbit.",
            icon=":material/info:",
        )
        return

    _render_capacity_truncation_notice(
        sweep.points[-1].passes_per_orbit if sweep.points else 0,
        max_passes,
        sweep.orbital_period_min,
        timing,
    )

    with st.grid(3, min_column_width=220):
        st.metric(
            "1. Quiet orbit recovers?",
            "YES" if sweep.quiet_orbit_recovers else "NO",
            delta="0 passes/orbit",
            delta_color="off",
            delta_arrow="off",
            icon=":material/wb_sunny:",
            help="Whether a pure sun-pointing orbit with zero payload passes achieves net battery recovery.",
            border=True,
            height="stretch",
        )
        st.metric(
            "2. Max sustainable passes",
            f"{sweep.max_sustainable_passes} / orbit",
            delta=f"Healthy in window: {sweep.max_healthy_passes}",
            delta_color="off",
            delta_arrow="off",
            icon=":material/verified:",
            help="Highest per-orbit pass count that remains both healthy and power positive.",
            border=True,
            height="stretch",
        )
        st.metric(
            "3. First fatal workload",
            f"{sweep.first_failing_passes} / orbit" if sweep.first_failing_passes is not None else "None",
            delta=f"Limit < {active_spacecraft.battery.min_soc_pct:.0f}% SoC",
            delta_color="off",
            delta_arrow="off",
            icon=":material/warning:",
            help="Smallest per-orbit pass count that breaches the minimum safe SoC threshold.",
            border=True,
            height="stretch",
        )

    sweep_df = pd.DataFrame(
        [
            {
                "passes": point.passes_per_orbit,
                "status": "HEALTHY" if point.healthy else "DEAD",
                "power_positive": "Yes" if point.power_positive else "No",
                "min_soc": point.min_soc_pct,
                "final_soc": point.final_soc_pct,
                "margin": point.margin_wh_per_orbit,
                "breach_min": point.first_breach_time_min,
            }
            for point in sweep.points
        ]
    )
    with st.container(border=True):
        st.markdown("**Sweep results by pass count**")
        st.dataframe(
            sweep_df,
            hide_index=True,
            key=StateKeys.CAPACITY_SWEEP_DF,
            column_config={
                "passes": st.column_config.NumberColumn("Passes / orbit", format="%d"),
                "status": st.column_config.TextColumn("Status"),
                "power_positive": st.column_config.TextColumn("Power positive"),
                "min_soc": st.column_config.ProgressColumn(
                    "Min SoC", min_value=0.0, max_value=100.0, format="%.1f%%"
                ),
                "final_soc": st.column_config.ProgressColumn(
                    "Final SoC", min_value=0.0, max_value=100.0, format="%.1f%%"
                ),
                "margin": st.column_config.NumberColumn("Net margin (Wh/orb)", format="%+.2f"),
                "breach_min": st.column_config.NumberColumn("Breach time (min)", format="%.1f"),
            },
            alt=(
                f"Pass capacity sweep from 0 to {max_passes} passes per orbit: "
                f"maximum sustainable workload is {sweep.max_sustainable_passes} passes per orbit"
            ),
        )
    with st.container(border=True):
        st.markdown("**SoC & margin vs. pass workload**")
        st.plotly_chart(
            cached_capacity_sweep_figure(
                sweep,
                sweep_cache_key,
                active_spacecraft.battery.min_soc_pct,
                theme=active_theme_type(),
            ),
            key=StateKeys.CAPACITY_SWEEP_CHART,
            alt=(
                f"Minimum and final battery SoC versus passes per orbit; "
                f"up to {sweep.max_sustainable_passes} passes per orbit stay power positive"
            ),
        )


@st.fragment
def render_verify_tab(active_spacecraft: SpacecraftConfig, altitude_km: float) -> None:
    """Render the closed-form hand-calculation benchmark comparison tab."""
    with st.container(border=True):
        st.subheader("Closed-form vs. Basilisk verification", icon=":material/verified:", anchor=False)
        st.caption(
            "Runs a 1-orbit, constant-load, sun-pointing equatorial benchmark at your current "
            "altitude, solar wattage, and battery capacity against closed-form orbital equations."
        )
        slider_cols = st.columns(2)
        test_load_w = slider_cols[0].slider(
            "Constant verification bus load (W)",
            min_value=10.0,
            max_value=150.0,
            value=50.0,
            step=5.0,
            key=StateKeys.VERIFY_LOAD_W,
            persist_state="page",
        )
        test_init_soc = slider_cols[1].slider(
            "Verification initial SoC (%)",
            min_value=20.0,
            max_value=80.0,
            value=60.0,
            step=5.0,
            help="Pick ~50-65% to avoid 100% battery cap clamping.",
            key=StateKeys.VERIFY_INIT_SOC,
            persist_state="page",
        )

    verify_spacecraft, verify_scenario = build_constant_load_benchmark_configs(
        active_spacecraft,
        altitude_km=float(altitude_km),
        load_w=float(test_load_w),
        initial_soc_pct=float(test_init_soc),
    )

    with st.skeleton(height=460):
        benchmark, benchmark_result = cached_verify(verify_spacecraft, verify_scenario)
        if benchmark.passed:
            st.success(
                f"Final SoC agrees to **{benchmark.final_soc_diff_pct:.4f}%** "
                f"(`{benchmark.hand_final_soc_pct:.3f}%` hand formula vs "
                f"`{benchmark.bsk_final_soc_pct:.3f}%` Basilisk).",
                title="Verification passed",
                icon=":material/verified:",
            )
        else:
            st.warning(
                f"Final SoC difference: **{benchmark.final_soc_diff_pct:.4f}%**.",
                title="Verification tolerance exceeded",
                icon=":material/warning:",
            )

        verification_df = pd.DataFrame(
            [
                {
                    "metric": name,
                    "hand": hand_val,
                    "bsk": bsk_val,
                    "diff": diff_val,
                }
                for name, hand_val, bsk_val, diff_val in verification_summary_rows(benchmark)
            ]
        )
        with st.container(border=True):
            st.markdown("**Analytical vs. numerical comparison**")
            st.dataframe(
                verification_df,
                hide_index=True,
                key=StateKeys.VERIFY_DF,
                column_config={
                    "metric": st.column_config.TextColumn("Metric"),
                    "hand": st.column_config.NumberColumn("Closed-form hand formula", format="%.4f"),
                    "bsk": st.column_config.NumberColumn("Basilisk simulation", format="%.4f"),
                    "diff": st.column_config.NumberColumn("Abs difference", format="%.4f"),
                },
                alt=(
                    f"Closed-form hand calculation versus Basilisk benchmark metrics: "
                    f"final SoC differs by {benchmark.final_soc_diff_pct:.4f}%"
                ),
            )
        with st.container(border=True):
            st.markdown("**Benchmark single-orbit telemetry**")
            st.plotly_chart(
                cached_telemetry_figure(
                    benchmark_result,
                    config_cache_key(verify_spacecraft, verify_scenario),
                    "minutes",
                    theme=active_theme_type(),
                ),
                key=StateKeys.VERIFY_CHART,
                alt=(
                    f"Single-orbit verification telemetry at {test_load_w:.0f} W constant load; "
                    f"final SoC reaches {benchmark.bsk_final_soc_pct:.2f}%"
                ),
            )
