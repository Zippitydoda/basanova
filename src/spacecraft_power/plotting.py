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
    summary = result.summary
    _shade_eclipse_intervals(ax_soc, t_min, result.in_eclipse)
    _draw_orbit_dividers(ax_soc, float(t_min[-1]), period_min)

    limit_pct = summary.min_soc_limit_pct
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
        [summary.min_soc_time_min],
        [summary.min_soc_pct],
        color="#dc2626" if summary.limit_broken else "#2563eb",
        s=55,
        zorder=5,
        label=f"Lowest SoC: {summary.min_soc_pct:.1f}% @ {summary.min_soc_time_min:.1f} min",
    )
    if summary.first_breach_time_min is not None:
        ax_soc.axvline(
            summary.first_breach_time_min,
            color="#dc2626",
            linestyle="-.",
            linewidth=1.4,
            label=f"Limit Breach @ {summary.first_breach_time_min:.1f} min",
        )

    ax_soc.set_ylabel("Battery SoC (%)")
    ax_soc.set_ylim(0.0, 105.0)
    ax_soc.grid(True, linestyle="--", alpha=0.35)

    ax_wh = ax_soc.twinx()
    ax_wh.set_ylim(0.0, 1.05 * result.spacecraft.battery.capacity_wh)
    ax_wh.set_ylabel("Stored Energy (Wh)", color="#475569")
    ax_wh.tick_params(axis="y", labelcolor="#475569")

    eclipse_patch = mpatches.Patch(color="#cbd5e1", alpha=0.6, label="Eclipse (Earth Shadow)")
    handles, _ = ax_soc.get_legend_handles_labels()
    ax_soc.legend(handles=[*handles, eclipse_patch], loc="lower left", ncol=2, fontsize=8.5, framealpha=0.92)
    status_tag = "HEALTHY (PASS)" if summary.healthy else "BATTERY LIMIT BROKEN - SPACECRAFT DEAD (FAIL)"
    status_color = "#15803d" if summary.healthy else "#b91c1c"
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


def _plot_power_panel(ax_power: plt.Axes, result: SimulationResult, t_min: np.ndarray, period_min: float) -> None:
    summary = result.summary
    _shade_eclipse_intervals(ax_power, t_min, result.in_eclipse)
    _draw_orbit_dividers(ax_power, float(t_min[-1]), period_min)

    ax_power.fill_between(t_min, 0.0, result.solar_power_w, color="#f59e0b", alpha=0.28, step="post")
    ax_power.plot(
        t_min,
        result.solar_power_w,
        color="#d97706",
        linewidth=1.8,
        label=f"Solar Array Power (avg {summary.avg_solar_power_w:.1f} W)",
    )
    ax_power.plot(
        t_min,
        result.total_load_w,
        color="#1d4ed8",
        linewidth=1.8,
        label=f"Total Bus Load (avg {summary.avg_load_power_w:.1f} W)",
    )
    ax_power.plot(
        t_min,
        result.net_power_w,
        color="#059669",
        linestyle=":",
        linewidth=1.3,
        label="Net Battery Power (Gen - Load)",
    )
    ax_power.axhline(0.0, color="#64748b", linewidth=0.8)
    ax_power.set_ylabel("Power (W)")
    ax_power.grid(True, linestyle="--", alpha=0.35)
    ax_power.legend(loc="upper right", ncol=3, fontsize=8.5, framealpha=0.92)


def _plot_components_panel(
    ax_components: plt.Axes,
    result: SimulationResult,
    t_min: np.ndarray,
    period_min: float,
) -> None:
    _shade_eclipse_intervals(ax_components, t_min, result.in_eclipse)
    _draw_orbit_dividers(ax_components, float(t_min[-1]), period_min)

    component_names = list(result.component_power_w.keys())
    component_arrays = [result.component_power_w[name] for name in component_names]
    colors = [COMPONENT_PALETTE[idx % len(COMPONENT_PALETTE)] for idx in range(len(component_names))]
    ax_components.stackplot(
        t_min,
        *component_arrays,
        labels=[name.replace("_", " ").title() for name in component_names],
        colors=colors,
        alpha=0.85,
    )
    ax_components.set_ylabel("Component Load (W)")
    ax_components.grid(True, linestyle="--", alpha=0.35)
    ax_components.legend(loc="upper right", ncol=4, fontsize=8, framealpha=0.92)


def _plot_activity_panel(
    ax_activity: plt.Axes,
    result: SimulationResult,
    t_min: np.ndarray,
    period_min: float,
) -> None:
    _shade_eclipse_intervals(ax_activity, t_min, result.in_eclipse)
    _draw_orbit_dividers(ax_activity, float(t_min[-1]), period_min)

    ax_activity.plot(
        t_min,
        result.panel_sun_angle_deg,
        color="#334155",
        linewidth=1.5,
        label="Array Sun-Tilt Angle (deg)",
    )
    ax_activity.set_ylabel("Tilt Angle (°)")
    ax_activity.set_ylim(-5.0, 125.0)
    ax_activity.set_yticks([0, 30, 60, 90])
    ax_activity.grid(True, linestyle="--", alpha=0.35)

    seen_activities: set[str] = set()
    if len(t_min) > 1:
        for seg_start, seg_end, activity in iter_activity_segments(display_activity_series(result)):
            t0 = float(t_min[seg_start])
            t1 = float(t_min[min(seg_end, len(t_min) - 1)])
            legend_label = f"Act: {activity}" if activity not in seen_activities else None
            seen_activities.add(activity)
            ax_activity.fill_between(
                [t0, t1],
                100.0,
                120.0,
                color=ACTIVITY_COLORS.get(activity, "#64748b"),
                alpha=0.9,
                label=legend_label,
            )

    ax_activity.set_xlabel("Mission Elapsed Time (minutes)")
    ax_activity.legend(loc="lower right", ncol=min(6, len(seen_activities) + 1), fontsize=8, framealpha=0.92)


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
    summary = result.summary
    status_tag = "HEALTHY (PASS)" if summary.healthy else "BATTERY LIMIT BROKEN - SPACECRAFT DEAD (FAIL)"

    fig.suptitle(
        f"{summary.spacecraft_name} — {summary.scenario_name}\n"
        f"Alt: {summary.altitude_km:.0f} km | Period: {summary.orbital_period_min:.1f} min | "
        f"Solar Mode: {summary.solar_mode} | Status: {status_tag}",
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

    for idx, result in enumerate(results):
        color = COMPARISON_PALETTE[idx % len(COMPARISON_PALETTE)]
        legend_label = f"{result.summary.scenario_name} (min {result.summary.min_soc_pct:.1f}%)"
        axes[0].plot(result.orbit_number, result.battery_soc_pct, color=color, linewidth=2.0, label=legend_label)
        axes[1].plot(
            result.orbit_number,
            result.solar_power_w,
            color=color,
            linewidth=1.4,
            alpha=0.85,
            label=result.summary.scenario_name,
        )
        axes[2].plot(
            result.orbit_number,
            result.total_load_w,
            color=color,
            linewidth=1.4,
            alpha=0.85,
            label=result.summary.scenario_name,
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
