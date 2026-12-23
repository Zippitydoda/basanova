"""Interactive Plotly telemetry, multi-run comparison, and capacity-sweep figures."""

from __future__ import annotations

import html
from typing import TYPE_CHECKING

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .results import SimulationResult
from .telemetry_utils import (
    COMPARISON_PALETTE,
    activity_color,
    display_activity_series,
    find_true_spans,
    iter_activity_segments,
)

if TYPE_CHECKING:
    from .capacity import CapacitySweepResult


def _decimate_plot_indices(result: SimulationResult, max_points: int = 1500) -> np.ndarray:
    """Return sorted indices capped near ``max_points`` while keeping extrema and state transitions."""
    n = len(result.time_sec)
    if n <= max_points:
        return np.arange(n, dtype=int)

    base = np.linspace(0, n - 1, max_points, dtype=int)
    critical = [
        0,
        n - 1,
        int(np.argmin(result.battery_soc_pct)),
        int(np.argmax(result.battery_soc_pct)),
        int(np.argmax(result.total_load_w)),
    ]
    if result.summary.first_breach_time_min is not None:
        breach_idx = int(np.searchsorted(result.time_min, result.summary.first_breach_time_min))
        critical.append(min(breach_idx, n - 1))

    ecl_changes = np.flatnonzero(result.in_eclipse[1:] != result.in_eclipse[:-1])
    act_arr = np.asarray(result.activity_series)
    act_changes = np.flatnonzero(act_arr[1:] != act_arr[:-1])
    return np.unique(
        np.concatenate(
            [
                base,
                np.asarray(critical, dtype=int),
                ecl_changes,
                ecl_changes + 1,
                act_changes,
                act_changes + 1,
            ]
        )
    )


def _add_soc_and_power_traces(
    fig: go.Figure,
    result: SimulationResult,
    series: tuple[np.ndarray, np.ndarray, list[str]],
    x_mode: str,
) -> None:
    x, plot_idx, display_activities = series
    summary = result.summary
    limit_pct = summary.min_soc_limit_pct
    x_unit = "orbits" if x_mode == "orbits" else "min"
    x_plot = x[plot_idx]
    fig.add_hrect(
        y0=0.0,
        y1=limit_pct,
        fillcolor="rgba(248, 113, 113, 0.16)",
        line_width=0,
        layer="below",
        row=1,
        col=1,
    )
    fig.add_hline(
        y=limit_pct,
        line_dash="dash",
        line_color="#dc2626",
        line_width=1.8,
        annotation_text=f"Min Safe Limit ({limit_pct:.0f}%)",
        annotation_position="bottom right",
        annotation_font_color="#dc2626",
        row=1,
        col=1,
    )

    plot_activities = [html.escape(display_activities[int(i)], quote=True) for i in plot_idx]
    fig.add_trace(
        go.Scatter(
            x=x_plot,
            y=result.battery_soc_pct[plot_idx],
            customdata=np.column_stack((result.battery_energy_wh[plot_idx], plot_activities)),
            mode="lines",
            name="Battery SoC (%)",
            line={"color": "#0f172a", "width": 2.6},
            hovertemplate=(
                "<b>SoC</b>: %{y:.2f}% (%{customdata[0]:.1f} Wh)<br>"
                "Activity: %{customdata[1]}<extra></extra>"
            ),
        ),
        row=1,
        col=1,
    )

    min_idx = int(np.argmin(result.battery_soc_pct))
    fig.add_trace(
        go.Scatter(
            x=[float(x[min_idx])],
            y=[summary.min_soc_pct],
            mode="markers",
            name=f"Lowest SoC ({summary.min_soc_pct:.1f}%)",
            marker={"size": 10, "color": "#dc2626" if summary.limit_broken else "#2563eb", "symbol": "diamond"},
            hovertemplate=f"<b>Lowest SoC</b>: {summary.min_soc_pct:.2f}% @ %{{x:.2f}} {x_unit}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    if summary.first_breach_time_min is not None:
        breach_x = (
            summary.first_breach_time_min / summary.orbital_period_min
            if x_mode == "orbits"
            else summary.first_breach_time_min
        )
        fig.add_vline(x=breach_x, line_dash="dashdot", line_color="#dc2626", line_width=1.8, row=1, col=1)

    fig.add_trace(
        go.Scatter(
            x=x_plot,
            y=result.solar_power_w[plot_idx],
            mode="lines",
            name="Solar Array (W)",
            fill="tozeroy",
            fillcolor="rgba(245, 158, 11, 0.22)",
            line={"color": "#d97706", "width": 2.0},
            hovertemplate="<b>Solar Gen</b>: %{y:.1f} W<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_plot,
            y=result.total_load_w[plot_idx],
            mode="lines",
            name="Total Bus Load (W)",
            line={"color": "#1d4ed8", "width": 2.0},
            hovertemplate="<b>Total Load</b>: %{y:.1f} W<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_plot,
            y=result.net_power_w[plot_idx],
            mode="lines",
            name="Net Battery Power (W)",
            line={"color": "#059669", "width": 1.5, "dash": "dot"},
            hovertemplate="<b>Net Power</b>: %{y:+.1f} W<extra></extra>",
        ),
        row=2,
        col=1,
    )


def _add_activity_ribbon_traces(fig: go.Figure, x: np.ndarray, display_activities: list[str]) -> None:
    if len(x) <= 1:
        return
    grouped: dict[str, tuple[list[float | None], list[float | None]]] = {}
    last_idx = len(x) - 1
    for seg_start, seg_end, activity in iter_activity_segments(display_activities):
        x0 = float(x[seg_start])
        x1 = float(x[seg_end if seg_end < last_idx else last_idx])
        xs, ys = grouped.setdefault(activity, ([], []))
        xs.extend((x0, x1, x1, x0, x0, None))
        ys.extend((100.0, 100.0, 118.0, 118.0, 100.0, None))
    for activity, (xs, ys) in grouped.items():
        safe_activity = html.escape(activity, quote=True)
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                fill="toself",
                fillcolor=activity_color(activity),
                line={"width": 0},
                mode="lines",
                name=f"Act: {safe_activity}",
                legendgroup=f"act_{activity}",
                showlegend=True,
                hoverinfo="skip",
            ),
            row=3,
            col=1,
        )


def _add_attitude_and_activity_traces(
    fig: go.Figure,
    result: SimulationResult,
    series: tuple[np.ndarray, np.ndarray, list[str]],
) -> None:
    x, plot_idx, display_activities = series
    fig.add_trace(
        go.Scatter(
            x=x[plot_idx],
            y=result.panel_sun_angle_deg[plot_idx],
            mode="lines",
            name="Sun-Tilt Angle (°)",
            line={"color": "#334155", "width": 1.8},
            hovertemplate="<b>Tilt Angle</b>: %{y:.1f}°<extra></extra>",
        ),
        row=3,
        col=1,
    )
    _add_activity_ribbon_traces(fig, x, display_activities)


def _eclipse_rect_shapes(x: np.ndarray, in_eclipse: np.ndarray) -> list[dict[str, object]]:
    shapes: list[dict[str, object]] = []
    for x0, x1 in find_true_spans(x, in_eclipse):
        for xref, yref in (("x", "y domain"), ("x2", "y2 domain"), ("x3", "y3 domain")):
            shapes.append(
                {
                    "type": "rect",
                    "xref": xref,
                    "yref": yref,
                    "x0": x0,
                    "x1": x1,
                    "y0": 0.0,
                    "y1": 1.0,
                    "fillcolor": "rgba(148, 163, 184, 0.22)",
                    "line": {"width": 0},
                    "layer": "below",
                }
            )
    return shapes


def build_telemetry_figure(
    result: SimulationResult,
    x_mode: str = "minutes",
) -> go.Figure:
    """Create a 3-panel interactive Plotly figure with synced x-axes and unified hover."""
    x = result.orbit_number if x_mode == "orbits" else result.time_min
    x_label = "Orbit Number" if x_mode == "orbits" else "Mission Elapsed Time (minutes)"

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.40, 0.36, 0.24],
        subplot_titles=(
            "Battery State of Charge (%)",
            "Solar Generation, Total Bus Load & Net Power (W)",
            "Solar Array Sun-Tilt Angle (°) & Activity Ribbon",
        ),
    )

    display_activities = display_activity_series(result)
    plot_idx = _decimate_plot_indices(result, max_points=1500)
    series = (x, plot_idx, display_activities)
    _add_soc_and_power_traces(fig, result, series, x_mode)
    _add_attitude_and_activity_traces(fig, result, series)

    fig.update_yaxes(title_text="SoC (%)", range=[0, 105], row=1, col=1)
    fig.update_yaxes(title_text="Power (W)", row=2, col=1)
    fig.update_yaxes(title_text="Tilt (°)", range=[-5, 122], tickvals=[0, 30, 60, 90], row=3, col=1)
    fig.update_xaxes(title_text=x_label, row=3, col=1)

    eclipse_shapes = _eclipse_rect_shapes(x, result.in_eclipse)
    fig.update_layout(
        shapes=[*(fig.layout.shapes or ()), *eclipse_shapes],
        height=720,
        margin={"l": 60, "r": 30, "t": 50, "b": 50},
        hovermode="x unified",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.03,
            "xanchor": "left",
            "x": 0.0,
            "font": {"size": 11},
        },
        template="plotly_white",
    )
    return fig


def build_comparison_figure(
    named_runs: list[tuple[str, SimulationResult]],
    x_mode: str = "orbits",
) -> go.Figure:
    """Create a 3-panel overlay Plotly chart comparing multiple simulation runs."""
    x_label = "Orbit Number" if x_mode == "orbits" else "Mission Elapsed Time (minutes)"

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.44, 0.28, 0.28],
        subplot_titles=(
            "Battery State of Charge (%)",
            "Solar Array Power Generation (W)",
            "Total Bus Power Consumption (W)",
        ),
    )

    if named_runs:
        limit_pct = named_runs[0][1].summary.min_soc_limit_pct
        fig.add_hrect(
            y0=0.0,
            y1=limit_pct,
            fillcolor="rgba(248, 113, 113, 0.14)",
            line_width=0,
            layer="below",
            row=1,
            col=1,
        )
        fig.add_hline(
            y=limit_pct,
            line_dash="dash",
            line_color="#dc2626",
            line_width=1.8,
            annotation_text=f"Min Safe Limit ({limit_pct:.0f}%)",
            annotation_position="bottom right",
            annotation_font_color="#dc2626",
            row=1,
            col=1,
        )

    for idx, (label, result) in enumerate(named_runs):
        color = COMPARISON_PALETTE[idx % len(COMPARISON_PALETTE)]
        x = result.orbit_number if x_mode == "orbits" else result.time_min
        plot_idx = _decimate_plot_indices(result, max_points=1200)
        x_plot = x[plot_idx]
        safe_label = html.escape(label, quote=True)

        fig.add_trace(
            go.Scatter(
                x=x_plot,
                y=result.battery_soc_pct[plot_idx],
                mode="lines",
                name=f"{safe_label} (min {result.summary.min_soc_pct:.1f}%)",
                meta=safe_label,
                legendgroup=label,
                line={"color": color, "width": 2.5},
                hovertemplate="<b>%{meta}</b>: %{y:.2f}%<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=x_plot,
                y=result.solar_power_w[plot_idx],
                mode="lines",
                name=safe_label,
                meta=safe_label,
                legendgroup=label,
                showlegend=False,
                line={"color": color, "width": 1.7},
                hovertemplate="<b>%{meta}</b>: %{y:.1f} W<extra></extra>",
            ),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=x_plot,
                y=result.total_load_w[plot_idx],
                mode="lines",
                name=safe_label,
                meta=safe_label,
                legendgroup=label,
                showlegend=False,
                line={"color": color, "width": 1.7},
                hovertemplate="<b>%{meta}</b>: %{y:.1f} W<extra></extra>",
            ),
            row=3,
            col=1,
        )

    fig.update_yaxes(title_text="SoC (%)", range=[0, 105], row=1, col=1)
    fig.update_yaxes(title_text="Solar (W)", row=2, col=1)
    fig.update_yaxes(title_text="Load (W)", row=3, col=1)
    fig.update_xaxes(title_text=x_label, row=3, col=1)

    fig.update_layout(
        height=760,
        margin={"l": 60, "r": 30, "t": 55, "b": 50},
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.04, "xanchor": "left", "x": 0.0},
        template="plotly_white",
    )
    return fig


def build_capacity_sweep_figure(
    sweep: CapacitySweepResult,
    min_soc_limit_pct: float = 30.0,
) -> go.Figure:
    """Create a 2-panel chart showing Min SoC (%) and Net Margin (Wh/orbit) vs. passes/orbit."""
    passes = [point.passes_per_orbit for point in sweep.points]
    min_socs = [point.min_soc_pct for point in sweep.points]
    margins = [point.margin_wh_per_orbit for point in sweep.points]
    bar_colors = [
        "#16a34a" if (point.healthy and point.power_positive) else ("#f59e0b" if point.healthy else "#dc2626")
        for point in sweep.points
    ]

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        subplot_titles=(
            "Minimum Battery SoC Reached vs. Passes / Orbit",
            "Net Energy Margin per Orbit (Wh/orbit)",
        ),
    )
    fig.add_hrect(
        y0=0.0,
        y1=min_soc_limit_pct,
        fillcolor="rgba(248, 113, 113, 0.14)",
        line_width=0,
        layer="below",
        row=1,
        col=1,
    )
    fig.add_hline(
        y=min_soc_limit_pct,
        line_dash="dash",
        line_color="#dc2626",
        annotation_text=f"Survival Limit ({min_soc_limit_pct:.0f}%)",
        annotation_position="bottom right",
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=passes,
            y=min_socs,
            mode="lines+markers",
            name="Min SoC (%)",
            line={"color": "#0f172a", "width": 2.4},
            marker={"size": 10, "color": bar_colors},
            hovertemplate="<b>%{x} passes/orbit</b><br>Min SoC: %{y:.2f}%<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_hline(y=0.0, line_color="#64748b", line_width=1.2, row=2, col=1)
    fig.add_trace(
        go.Bar(
            x=passes,
            y=margins,
            name="Margin (Wh/orbit)",
            marker_color=bar_colors,
            hovertemplate="<b>%{x} passes/orbit</b><br>Margin: %{y:+.2f} Wh/orb<extra></extra>",
        ),
        row=2,
        col=1,
    )

    fig.update_yaxes(title_text="Min SoC (%)", range=[0, 105], row=1, col=1)
    fig.update_yaxes(title_text="Margin (Wh/orb)", row=2, col=1)
    fig.update_xaxes(title_text="Imaging + Processing + Downlink Passes per Orbit", dtick=1, row=2, col=1)
    fig.update_layout(
        height=540,
        margin={"l": 60, "r": 30, "t": 50, "b": 50},
        showlegend=False,
        template="plotly_white",
    )
    return fig
