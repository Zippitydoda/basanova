"""Interactive Plotly telemetry, multi-run comparison, and capacity-sweep figures."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .simulation import SimulationResult
from .telemetry_utils import (
    ACTIVITY_COLORS,
    COMPARISON_PALETTE,
    COMPONENT_PALETTE,
    display_activity_series,
    find_true_spans,
    iter_activity_segments,
)

if TYPE_CHECKING:
    from .capacity import CapacitySweepResult


def _add_soc_and_power_traces(
    fig: go.Figure,
    result: SimulationResult,
    x: np.ndarray,
    x_mode: str,
    x_unit: str,
) -> None:
    summary = result.summary
    limit_pct = summary.min_soc_limit_pct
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

    display_activities = display_activity_series(result)
    fig.add_trace(
        go.Scatter(
            x=x,
            y=result.battery_soc_pct,
            customdata=np.column_stack((result.battery_energy_wh, display_activities)),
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
            x=x,
            y=result.solar_power_w,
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
            x=x,
            y=result.total_load_w,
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
            x=x,
            y=result.net_power_w,
            mode="lines",
            name="Net Battery Power (W)",
            line={"color": "#059669", "width": 1.5, "dash": "dot"},
            hovertemplate="<b>Net Power</b>: %{y:+.1f} W<extra></extra>",
        ),
        row=2,
        col=1,
    )


def _add_component_and_activity_traces(fig: go.Figure, result: SimulationResult, x: np.ndarray) -> None:
    for idx, (component_name, watts) in enumerate(result.component_power_w.items()):
        color = COMPONENT_PALETTE[idx % len(COMPONENT_PALETTE)]
        display_name = component_name.replace("_", " ").title()
        fig.add_trace(
            go.Scatter(
                x=x,
                y=watts,
                mode="lines",
                name=display_name,
                stackgroup="components",
                line={"width": 0.6, "color": color},
                hovertemplate=f"<b>{display_name}</b>: %{{y:.1f}} W<extra></extra>",
            ),
            row=3,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=x,
            y=result.panel_sun_angle_deg,
            mode="lines",
            name="Sun-Tilt Angle (°)",
            line={"color": "#334155", "width": 1.8},
            hovertemplate="<b>Tilt Angle</b>: %{y:.1f}°<extra></extra>",
        ),
        row=4,
        col=1,
    )

    seen_activities: set[str] = set()
    if len(x) > 1:
        for seg_start, seg_end, activity in iter_activity_segments(display_activity_series(result)):
            x0 = float(x[seg_start])
            x1 = float(x[min(seg_end, len(x) - 1)])
            show_legend = activity not in seen_activities
            seen_activities.add(activity)
            fig.add_trace(
                go.Scatter(
                    x=[x0, x1, x1, x0],
                    y=[100.0, 100.0, 118.0, 118.0],
                    fill="toself",
                    fillcolor=ACTIVITY_COLORS.get(activity, "#64748b"),
                    line={"width": 0},
                    mode="lines",
                    name=f"Act: {activity}",
                    legendgroup=f"act_{activity}",
                    showlegend=show_legend,
                    hoverinfo="skip",
                ),
                row=4,
                col=1,
            )


def build_telemetry_figure(
    result: SimulationResult,
    x_mode: str = "minutes",
) -> go.Figure:
    """Create a 4-panel interactive Plotly figure with synced x-axes and unified hover."""
    x = result.orbit_number if x_mode == "orbits" else result.time_min
    x_label = "Orbit Number" if x_mode == "orbits" else "Mission Elapsed Time (minutes)"
    x_unit = "orbits" if x_mode == "orbits" else "min"

    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.055,
        row_heights=[0.32, 0.26, 0.24, 0.18],
        subplot_titles=(
            "Battery State of Charge (%)",
            "Solar Generation, Total Bus Load & Net Power (W)",
            "Component Power Draw Breakdown (W)",
            "Solar Array Sun-Tilt Angle (°) & Activity Ribbon",
        ),
    )

    for x0, x1 in find_true_spans(x, result.in_eclipse):
        fig.add_vrect(x0=x0, x1=x1, fillcolor="rgba(148, 163, 184, 0.22)", line_width=0, layer="below")

    _add_soc_and_power_traces(fig, result, x, x_mode, x_unit)
    _add_component_and_activity_traces(fig, result, x)

    fig.update_yaxes(title_text="SoC (%)", range=[0, 105], row=1, col=1)
    fig.update_yaxes(title_text="Power (W)", row=2, col=1)
    fig.update_yaxes(title_text="Load (W)", row=3, col=1)
    fig.update_yaxes(title_text="Tilt (°)", range=[-5, 122], tickvals=[0, 30, 60, 90], row=4, col=1)
    fig.update_xaxes(title_text=x_label, row=4, col=1)

    fig.update_layout(
        height=880,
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

        fig.add_trace(
            go.Scatter(
                x=x,
                y=result.battery_soc_pct,
                mode="lines",
                name=f"{label} (min {result.summary.min_soc_pct:.1f}%)",
                legendgroup=label,
                line={"color": color, "width": 2.5},
                hovertemplate=f"<b>{label}</b>: %{{y:.2f}}%<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=x,
                y=result.solar_power_w,
                mode="lines",
                name=label,
                legendgroup=label,
                showlegend=False,
                line={"color": color, "width": 1.7},
                hovertemplate=f"<b>{label}</b>: %{{y:.1f}} W<extra></extra>",
            ),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=x,
                y=result.total_load_w,
                mode="lines",
                name=label,
                legendgroup=label,
                showlegend=False,
                line={"color": color, "width": 1.7},
                hovertemplate=f"<b>{label}</b>: %{{y:.1f}} W<extra></extra>",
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
