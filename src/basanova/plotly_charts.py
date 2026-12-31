"""Interactive Plotly telemetry, multi-run comparison, and capacity-sweep figures."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import html
from typing import TYPE_CHECKING, TypedDict

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .results import SimulationResult
from .telemetry_utils import (
    COMPARISON_PALETTE,
    display_activity_series,
    display_color_series,
    find_true_spans,
)

if TYPE_CHECKING:
    from .capacity import CapacitySweepResult


class _ChartPalette(TypedDict):
    """Theme-resolved Plotly template and stroke colors for light and dark modes."""

    template: str
    soc_line: str
    soc_marker_ok: str
    breach_red: str
    solar_line: str
    solar_fill: str
    load_line: str
    net_power_line: str
    tilt_line: str
    capacity_line: str
    bar_ok: str
    bar_warn: str
    bar_fail: str
    zero_line: str
    grid_color: str | None
    font_color: str | None


@dataclass(frozen=True)
class _TelemetrySeries:
    """Bundled telemetry series and decimated plot indices for subplot builders."""

    result: SimulationResult
    x: np.ndarray
    plot_idx: np.ndarray
    x_mode: str


_LIGHT_PALETTE: _ChartPalette = {
    "template": "plotly_white",
    "soc_line": "#0f172a",
    "soc_marker_ok": "#2563eb",
    "breach_red": "#dc2626",
    "solar_line": "#d97706",
    "solar_fill": "rgba(245, 158, 11, 0.22)",
    "load_line": "#1d4ed8",
    "net_power_line": "#059669",
    "tilt_line": "#334155",
    "capacity_line": "#0f172a",
    "bar_ok": "#16a34a",
    "bar_warn": "#f59e0b",
    "bar_fail": "#dc2626",
    "zero_line": "#64748b",
    "grid_color": None,
    "font_color": None,
}

_DARK_PALETTE: _ChartPalette = {
    "template": "plotly_dark",
    "soc_line": "#38bdf8",
    "soc_marker_ok": "#38bdf8",
    "breach_red": "#f87171",
    "solar_line": "#fbbf24",
    "solar_fill": "rgba(251, 191, 36, 0.20)",
    "load_line": "#60a5fa",
    "net_power_line": "#34d399",
    "tilt_line": "#cbd5e1",
    "capacity_line": "#e2e8f0",
    "bar_ok": "#34d399",
    "bar_warn": "#fbbf24",
    "bar_fail": "#f87171",
    "zero_line": "#94a3b8",
    "grid_color": "rgba(148, 163, 184, 0.2)",
    "font_color": "#e2e8f0",
}


def _resolve_palette(theme: str) -> _ChartPalette:
    """Return the dark or light Plotly palette for ``theme``."""
    return _DARK_PALETTE if theme == "dark" else _LIGHT_PALETTE


def _apply_theme_chrome(fig: go.Figure, palette: _ChartPalette) -> None:
    """Apply transparent canvas backgrounds and theme-appropriate gridlines/typography."""
    layout_kwargs: dict[str, object] = {
        "template": palette["template"],
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
    }
    if palette["font_color"] is not None:
        layout_kwargs["font"] = {"color": palette["font_color"]}
    fig.update_layout(**layout_kwargs)
    if palette["grid_color"] is not None:
        fig.update_xaxes(gridcolor=palette["grid_color"])
        fig.update_yaxes(gridcolor=palette["grid_color"])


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
    series: _TelemetrySeries,
    palette: _ChartPalette,
) -> None:
    result = series.result
    summary = result.summary
    limit_pct = summary.min_soc_limit_pct
    x_unit = "orbits" if series.x_mode == "orbits" else "min"
    plot_idx = series.plot_idx
    x_plot = series.x[plot_idx]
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
        line_color=palette["breach_red"],
        line_width=1.8,
        annotation_text=f"Min Safe Limit ({limit_pct:.0f}%)",
        annotation_position="bottom right",
        annotation_font_color=palette["breach_red"],
        row=1,
        col=1,
    )

    display_activities = display_activity_series(result)
    plot_activities = [html.escape(display_activities[int(i)], quote=True) for i in plot_idx]
    fig.add_trace(
        go.Scatter(
            x=x_plot,
            y=result.battery_soc_pct[plot_idx],
            customdata=np.column_stack((result.battery_energy_wh[plot_idx], plot_activities)),
            mode="lines",
            name="Battery SoC (%)",
            line={"color": palette["soc_line"], "width": 2.6},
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
            x=[float(series.x[min_idx])],
            y=[summary.min_soc_pct],
            mode="markers",
            name=f"Lowest SoC ({summary.min_soc_pct:.1f}%)",
            marker={
                "size": 10,
                "color": palette["breach_red"] if summary.limit_broken else palette["soc_marker_ok"],
                "symbol": "diamond",
            },
            hovertemplate=f"<b>Lowest SoC</b>: {summary.min_soc_pct:.2f}% @ %{{x:.2f}} {x_unit}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    if summary.first_breach_time_min is not None:
        breach_x = (
            summary.first_breach_time_min / summary.orbital_period_min
            if series.x_mode == "orbits"
            else summary.first_breach_time_min
        )
        fig.add_vline(
            x=breach_x,
            line_dash="dashdot",
            line_color=palette["breach_red"],
            line_width=1.8,
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=x_plot,
            y=result.solar_power_w[plot_idx],
            mode="lines",
            name="Solar Array (W)",
            fill="tozeroy",
            fillcolor=palette["solar_fill"],
            line={"color": palette["solar_line"], "width": 2.0},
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
            line={"color": palette["load_line"], "width": 2.0},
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
            line={"color": palette["net_power_line"], "width": 1.5, "dash": "dot"},
            hovertemplate="<b>Net Power</b>: %{y:+.1f} W<extra></extra>",
        ),
        row=2,
        col=1,
    )


def _iter_activity_color_segments(
    activities: Sequence[str],
    colors: Sequence[str],
) -> list[tuple[int, int, str, str]]:
    """Return contiguous (start_idx, end_idx_exclusive, activity, color) segments."""
    n = min(len(activities), len(colors))
    if n == 0:
        return []

    segments: list[tuple[int, int, str, str]] = []
    seg_start = 0
    for idx in range(1, n + 1):
        if (
            idx == n
            or activities[idx] != activities[seg_start]
            or colors[idx] != colors[seg_start]
        ):
            segments.append((seg_start, idx, activities[seg_start], colors[seg_start]))
            seg_start = idx
    return segments


def _add_activity_ribbon_traces(fig: go.Figure, result: SimulationResult, x: np.ndarray) -> None:
    if len(x) <= 1:
        return
    seen_activities: set[str] = set()
    segments = _iter_activity_color_segments(
        display_activity_series(result),
        display_color_series(result),
    )
    for seg_start, seg_end, activity, color in segments:
        x0 = float(x[seg_start])
        x1 = float(x[min(seg_end, len(x) - 1)])
        show_legend = activity not in seen_activities
        seen_activities.add(activity)
        safe_activity = html.escape(activity, quote=True)
        fig.add_trace(
            go.Scatter(
                x=[x0, x1, x1, x0],
                y=[100.0, 100.0, 118.0, 118.0],
                fill="toself",
                fillcolor=color,
                line={"width": 0},
                mode="lines",
                name=f"Act: {safe_activity}",
                legendgroup=f"act_{activity}",
                showlegend=show_legend,
                hoverinfo="skip",
            ),
            row=3,
            col=1,
        )


def _add_attitude_and_activity_traces(
    fig: go.Figure,
    series: _TelemetrySeries,
    palette: _ChartPalette,
) -> None:
    fig.add_trace(
        go.Scatter(
            x=series.x[series.plot_idx],
            y=series.result.panel_sun_angle_deg[series.plot_idx],
            mode="lines",
            name="Sun-Tilt Angle (°)",
            line={"color": palette["tilt_line"], "width": 1.8},
            hovertemplate="<b>Tilt Angle</b>: %{y:.1f}°<extra></extra>",
        ),
        row=3,
        col=1,
    )
    _add_activity_ribbon_traces(fig, series.result, series.x)


def build_telemetry_figure(
    result: SimulationResult,
    x_mode: str = "minutes",
    theme: str = "light",
) -> go.Figure:
    """Create a 3-panel interactive Plotly figure with synced x-axes and unified hover."""
    palette = _resolve_palette(theme)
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

    for x0, x1 in find_true_spans(x, result.in_eclipse):
        fig.add_vrect(x0=x0, x1=x1, fillcolor="rgba(148, 163, 184, 0.22)", line_width=0, layer="below")

    series = _TelemetrySeries(
        result=result,
        x=x,
        plot_idx=_decimate_plot_indices(result, max_points=1500),
        x_mode=x_mode,
    )
    _add_soc_and_power_traces(fig, series, palette)
    _add_attitude_and_activity_traces(fig, series, palette)

    fig.update_yaxes(title_text="SoC (%)", range=[0, 105], row=1, col=1)
    fig.update_yaxes(title_text="Power (W)", row=2, col=1)
    fig.update_yaxes(title_text="Tilt (°)", range=[-5, 122], tickvals=[0, 30, 60, 90], row=3, col=1)
    fig.update_xaxes(title_text=x_label, row=3, col=1)

    fig.update_layout(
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
    )
    _apply_theme_chrome(fig, palette)
    return fig


def build_comparison_figure(
    named_runs: list[tuple[str, SimulationResult]],
    x_mode: str = "orbits",
    theme: str = "light",
) -> go.Figure:
    """Create a 3-panel overlay Plotly chart comparing multiple simulation runs."""
    palette = _resolve_palette(theme)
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
            line_color=palette["breach_red"],
            line_width=1.8,
            annotation_text=f"Min Safe Limit ({limit_pct:.0f}%)",
            annotation_position="bottom right",
            annotation_font_color=palette["breach_red"],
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
    )
    _apply_theme_chrome(fig, palette)
    return fig


def build_capacity_sweep_figure(
    sweep: CapacitySweepResult,
    min_soc_limit_pct: float = 30.0,
    theme: str = "light",
) -> go.Figure:
    """Create a 2-panel chart showing Min SoC (%) and Net Margin (Wh/orbit) vs. passes/orbit."""
    palette = _resolve_palette(theme)
    passes = [point.passes_per_orbit for point in sweep.points]
    min_socs = [point.min_soc_pct for point in sweep.points]
    margins = [point.margin_wh_per_orbit for point in sweep.points]
    bar_colors = [
        palette["bar_ok"]
        if (point.healthy and point.power_positive)
        else (palette["bar_warn"] if point.healthy else palette["bar_fail"])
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
        line_color=palette["breach_red"],
        annotation_text=f"Survival Limit ({min_soc_limit_pct:.0f}%)",
        annotation_position="bottom right",
        annotation_font_color=palette["breach_red"],
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=passes,
            y=min_socs,
            mode="lines+markers",
            name="Min SoC (%)",
            line={"color": palette["capacity_line"], "width": 2.4},
            marker={"size": 10, "color": bar_colors},
            hovertemplate="<b>%{x} passes/orbit</b><br>Min SoC: %{y:.2f}%<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_hline(y=0.0, line_color=palette["zero_line"], line_width=1.2, row=2, col=1)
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
    )
    _apply_theme_chrome(fig, palette)
    return fig
