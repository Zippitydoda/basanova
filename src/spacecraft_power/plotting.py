"""Matplotlib diagnostic plots and multi-scenario comparison charts."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from .simulation import SimulationResult
from .telemetry_utils import (
    ACTIVITY_COLORS,
    COMPARISON_PALETTE,
    COMPONENT_PALETTE,
    display_activity_series,
    find_true_spans,
    iter_activity_segments,
)


def _shade_eclipse_intervals(ax: plt.Axes, time_min: np.ndarray, in_eclipse: np.ndarray) -> None:
    for t_start, t_end in find_true_spans(time_min, in_eclipse):
        ax.axvspan(t_start, t_end, color="#cbd5e1", alpha=0.45, zorder=0)


def _draw_orbit_dividers(ax: plt.Axes, max_time_min: float, period_min: float) -> None:
    if period_min <= 0:
        return
    k = 1
    while k * period_min < max_time_min - 1e-6:
        ax.axvline(k * period_min, color="#64748b", linestyle=":", linewidth=0.9, alpha=0.7)
        k += 1


def _plot_soc_panel(ax_soc: plt.Axes, result: SimulationResult, t_min: np.ndarray, period_min: float) -> None:
    s = result.summary
    _shade_eclipse_intervals(ax_soc, t_min, result.in_eclipse)
    _draw_orbit_dividers(ax_soc, float(t_min[-1]), period_min)

    limit_pct = s.min_soc_limit_pct
    ax_soc.axhspan(0.0, limit_pct, color="#fecaca", alpha=0.32, zorder=1)
    ax_soc.axhline(
        limit_pct,
        color="#dc2626",
        linestyle="--",
        linewidth=1.5,
        label=f"Min Safe Limit ({limit_pct:.0f}% SoC)",
        zorder=2,
    )
    ax_soc.plot(t_min, result.battery_soc_pct, color="#0f172a", linewidth=2.2, label="Battery SoC (%)", zorder=4)
    ax_soc.scatter(
        [s.min_soc_time_min],
        [s.min_soc_pct],
        color="#dc2626" if s.limit_broken else "#2563eb",
        s=55,
        zorder=5,
        label=f"Lowest SoC: {s.min_soc_pct:.1f}% @ {s.min_soc_time_min:.1f} min",
    )
    if s.first_breach_time_min is not None:
        ax_soc.axvline(
            s.first_breach_time_min,
            color="#dc2626",
            linestyle="-.",
            linewidth=1.4,
            label=f"Limit Breach @ {s.first_breach_time_min:.1f} min",
        )

    ax_soc.set_ylabel("Battery SoC (%)")
    ax_soc.set_ylim(0.0, 105.0)
    ax_soc.grid(True, linestyle="--", alpha=0.35)

    ax_wh = ax_soc.twinx()
    ax_wh.set_ylim(0.0, 1.05 * result.spacecraft.battery.capacity_wh)
    ax_wh.set_ylabel("Stored Energy (Wh)", color="#475569")
    ax_wh.tick_params(axis="y", labelcolor="#475569")

    ecl_patch = mpatches.Patch(color="#cbd5e1", alpha=0.6, label="Eclipse (Earth Shadow)")
    handles, _ = ax_soc.get_legend_handles_labels()
    ax_soc.legend(handles=[*handles, ecl_patch], loc="lower left", ncol=2, fontsize=8.5, framealpha=0.92)
    status_tag = "HEALTHY (PASS)" if s.healthy else "BATTERY LIMIT BROKEN - SPACECRAFT DEAD (FAIL)"
    status_color = "#15803d" if s.healthy else "#b91c1c"
    ax_soc.text(
        0.99,
        0.91,
        status_tag,
        transform=ax_soc.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        fontweight="bold",
        color="white",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": status_color, "edgecolor": "none", "alpha": 0.9},
    )


def _plot_power_panel(ax_pwr: plt.Axes, result: SimulationResult, t_min: np.ndarray, period_min: float) -> None:
    s = result.summary
    _shade_eclipse_intervals(ax_pwr, t_min, result.in_eclipse)
    _draw_orbit_dividers(ax_pwr, float(t_min[-1]), period_min)

    ax_pwr.fill_between(t_min, 0.0, result.solar_power_w, color="#f59e0b", alpha=0.28, step="post")
    ax_pwr.plot(
        t_min,
        result.solar_power_w,
        color="#d97706",
        linewidth=1.8,
        label=f"Solar Array Power (avg {s.avg_solar_power_w:.1f} W)",
    )
    ax_pwr.plot(
        t_min,
        result.total_load_w,
        color="#1d4ed8",
        linewidth=1.8,
        label=f"Total Bus Load (avg {s.avg_load_power_w:.1f} W)",
    )
    ax_pwr.plot(
        t_min,
        result.net_power_w,
        color="#059669",
        linestyle=":",
        linewidth=1.3,
        label="Net Battery Power (Gen - Load)",
    )
    ax_pwr.axhline(0.0, color="#64748b", linewidth=0.8)
    ax_pwr.set_ylabel("Power (W)")
    ax_pwr.grid(True, linestyle="--", alpha=0.35)
    ax_pwr.legend(loc="upper right", ncol=3, fontsize=8.5, framealpha=0.92)


def _plot_components_panel(ax_comp: plt.Axes, result: SimulationResult, t_min: np.ndarray, period_min: float) -> None:
    _shade_eclipse_intervals(ax_comp, t_min, result.in_eclipse)
    _draw_orbit_dividers(ax_comp, float(t_min[-1]), period_min)

    comp_names = list(result.component_power_w.keys())
    comp_arrays = [result.component_power_w[c] for c in comp_names]
    colors = [COMPONENT_PALETTE[i % len(COMPONENT_PALETTE)] for i in range(len(comp_names))]
    ax_comp.stackplot(
        t_min,
        *comp_arrays,
        labels=[c.replace("_", " ").title() for c in comp_names],
        colors=colors,
        alpha=0.85,
    )
    ax_comp.set_ylabel("Component Load (W)")
    ax_comp.grid(True, linestyle="--", alpha=0.35)
    ax_comp.legend(loc="upper right", ncol=4, fontsize=8, framealpha=0.92)


def _plot_activity_panel(ax_act: plt.Axes, result: SimulationResult, t_min: np.ndarray, period_min: float) -> None:
    _shade_eclipse_intervals(ax_act, t_min, result.in_eclipse)
    _draw_orbit_dividers(ax_act, float(t_min[-1]), period_min)

    ax_act.plot(
        t_min,
        result.panel_sun_angle_deg,
        color="#334155",
        linewidth=1.5,
        label="Array Sun-Tilt Angle (deg)",
    )
    ax_act.set_ylabel("Tilt Angle (°)")
    ax_act.set_ylim(-5.0, 125.0)
    ax_act.set_yticks([0, 30, 60, 90])
    ax_act.grid(True, linestyle="--", alpha=0.35)

    seen_acts: set[str] = set()
    if len(t_min) > 1:
        for seg_start, seg_end, act in iter_activity_segments(display_activity_series(result)):
            t0 = float(t_min[seg_start])
            t1 = float(t_min[min(seg_end, len(t_min) - 1)])
            lbl = f"Act: {act}" if act not in seen_acts else None
            seen_acts.add(act)
            ax_act.fill_between(
                [t0, t1],
                100.0,
                120.0,
                color=ACTIVITY_COLORS.get(act, "#64748b"),
                alpha=0.9,
                label=lbl,
            )

    ax_act.set_xlabel("Mission Elapsed Time (minutes)")
    ax_act.legend(loc="lower right", ncol=min(6, len(seen_acts) + 1), fontsize=8, framealpha=0.92)


def plot_simulation_result(
    result: SimulationResult,
    output_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Create a 4-panel aerospace EPS telemetry plot for a single simulation run."""
    if not show:
        matplotlib.use("Agg", force=False)

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(13, 10.5),
        sharex=True,
        gridspec_kw={"height_ratios": [1.35, 1.15, 1.05, 0.75]},
    )
    t_min = result.time_min
    period_min = result.orbital_period_sec / 60.0
    s = result.summary
    status_tag = "HEALTHY (PASS)" if s.healthy else "BATTERY LIMIT BROKEN - SPACECRAFT DEAD (FAIL)"

    fig.suptitle(
        f"{s.spacecraft_name} — {s.scenario_name}\n"
        f"Alt: {s.altitude_km:.0f} km | Period: {s.orbital_period_min:.1f} min | "
        f"Solar Mode: {s.solar_mode} | Status: {status_tag}",
        fontsize=12.5,
        fontweight="bold",
        color="#0f172a",
        y=0.98,
    )

    _plot_soc_panel(axes[0], result, t_min, period_min)
    _plot_power_panel(axes[1], result, t_min, period_min)
    _plot_components_panel(axes[2], result, t_min, period_min)
    _plot_activity_panel(axes[3], result, t_min, period_min)
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=160)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


def plot_scenario_comparison(
    results: list[SimulationResult],
    output_path: str | Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Plot Battery SoC, Solar Power, and Total Load side-by-side across multiple runs."""
    if not show:
        matplotlib.use("Agg", force=False)

    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=False)

    limit_pct = results[0].summary.min_soc_limit_pct if results else 30.0
    axes[0].axhline(
        limit_pct,
        color="#dc2626",
        linestyle="--",
        linewidth=1.5,
        label=f"Min Safe Limit ({limit_pct:.0f}% SoC)",
    )
    axes[0].axhspan(0.0, limit_pct, color="#fecaca", alpha=0.25)

    for idx, res in enumerate(results):
        col = COMPARISON_PALETTE[idx % len(COMPARISON_PALETTE)]
        tag = f"{res.summary.scenario_name} (min {res.summary.min_soc_pct:.1f}%)"
        axes[0].plot(res.orbit_number, res.battery_soc_pct, color=col, linewidth=2.0, label=tag)
        axes[1].plot(
            res.orbit_number, res.solar_power_w, color=col, linewidth=1.4, alpha=0.85, label=res.summary.scenario_name
        )
        axes[2].plot(
            res.orbit_number, res.total_load_w, color=col, linewidth=1.4, alpha=0.85, label=res.summary.scenario_name
        )

    axes[0].set_title("Multi-Scenario Comparison (Normalized by Orbit Number)", fontsize=12.5, fontweight="bold")
    axes[0].set_ylabel("Battery SoC (%)")
    axes[0].set_ylim(0.0, 105.0)
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(loc="best", fontsize=8.5, ncol=2)

    axes[1].set_ylabel("Solar Power (W)")
    axes[1].grid(True, linestyle="--", alpha=0.35)

    axes[2].set_ylabel("Total Bus Load (W)")
    axes[2].set_xlabel("Orbit Number")
    axes[2].grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=160)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig
