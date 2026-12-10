"""2D companion ecliptic-plane projection and inertial sub-satellite ground-track figure builder."""

from __future__ import annotations

import math

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ._viz_3d import decimate_segment_indices
from .constants import REQ_EARTH_KM
from .simulation import SimulationResult
from .telemetry_utils import ACTIVITY_COLORS, display_activity_series

_DARK_GRID = "rgba(148, 163, 184, 0.16)"
_DARK_ZERO = "rgba(148, 163, 184, 0.28)"
_DARK_LINE = "#334155"
_DARK_TEXT = "#cbd5e1"


def _style_dark_axis(fig: go.Figure, *, row: int, col: int) -> None:
    axis_style = {
        "gridcolor": _DARK_GRID,
        "zerolinecolor": _DARK_ZERO,
        "linecolor": _DARK_LINE,
        "tickfont": {"color": _DARK_TEXT},
        "title_font": {"color": _DARK_TEXT},
    }
    fig.update_xaxes(**axis_style, row=row, col=col)
    fig.update_yaxes(**axis_style, row=row, col=col)


def _add_ecliptic_plane_panel(
    fig: go.Figure,
    r_km: np.ndarray,
    background_idx: np.ndarray,
    background_colors: list[str],
    clamped_idx: int,
) -> None:
    earth_radius_km = REQ_EARTH_KM
    orbit_radius_km = float(np.max(np.linalg.norm(r_km, axis=1))) if len(r_km) else earth_radius_km + 500.0
    axis_limit_km = max(9000.0, orbit_radius_km * 1.32)

    fig.add_shape(
        type="rect",
        x0=-axis_limit_km,
        x1=0.0,
        y0=-earth_radius_km,
        y1=earth_radius_km,
        fillcolor="rgba(148, 163, 184, 0.12)",
        line={"width": 0},
        layer="below",
        row=1,
        col=1,
    )
    angles_rad = np.linspace(0.0, 2.0 * math.pi, 120)
    fig.add_trace(
        go.Scatter(
            x=earth_radius_km * np.cos(angles_rad),
            y=earth_radius_km * np.sin(angles_rad),
            fill="toself",
            fillcolor="rgba(56, 189, 248, 0.24)",
            line={"color": "#38bdf8", "width": 2},
            name="Earth",
            showlegend=False,
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=r_km[background_idx, 0],
            y=r_km[background_idx, 1],
            mode="markers",
            marker={"size": 4.5, "color": background_colors},
            name="Orbit Path",
            showlegend=False,
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[float(r_km[clamped_idx, 0])],
            y=[float(r_km[clamped_idx, 1])],
            mode="markers",
            marker={"size": 12, "color": "#facc15", "line": {"color": "#060b19", "width": 2}},
            name="Spacecraft Now",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.update_xaxes(
        title_text="X — Toward Sun (km)",
        range=[-axis_limit_km, axis_limit_km],
        scaleanchor="y",
        scaleratio=1,
        row=1,
        col=1,
    )
    fig.update_yaxes(title_text="Y (km)", range=[-axis_limit_km, axis_limit_km], row=1, col=1)
    _style_dark_axis(fig, row=1, col=1)


def _add_ground_track_panel(
    fig: go.Figure,
    r_km: np.ndarray,
    background_idx: np.ndarray,
    background_colors: list[str],
    clamped_idx: int,
) -> None:
    r_norm = np.linalg.norm(r_km, axis=1)
    lat_deg = np.degrees(np.arcsin(np.clip(r_km[:, 2] / np.maximum(1e-6, r_norm), -1.0, 1.0)))
    lon_deg = np.degrees(np.arctan2(r_km[:, 1], r_km[:, 0]))

    for night_start_lon, night_end_lon in [(-180.0, -90.0), (90.0, 180.0)]:
        fig.add_shape(
            type="rect",
            x0=night_start_lon,
            x1=night_end_lon,
            y0=-95.0,
            y1=95.0,
            fillcolor="rgba(148, 163, 184, 0.12)",
            line={"width": 0},
            layer="below",
            row=1,
            col=2,
        )

    fig.add_trace(
        go.Scatter(
            x=lon_deg[background_idx],
            y=lat_deg[background_idx],
            mode="markers",
            marker={"size": 5, "color": background_colors},
            name="Ground Track",
            showlegend=False,
            hovertemplate="Lon: %{x:.1f}° | Lat: %{y:.1f}°<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=[float(lon_deg[clamped_idx])],
            y=[float(lat_deg[clamped_idx])],
            mode="markers",
            marker={"size": 12, "color": "#facc15", "line": {"color": "#060b19", "width": 2}},
            name="Sub-Sat Point",
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    fig.update_xaxes(
        title_text="Subsolar Longitude (°) — 0° = Noon, ±180° = Midnight",
        range=[-185, 185],
        tickvals=[-180, -90, 0, 90, 180],
        row=1,
        col=2,
    )
    fig.update_yaxes(title_text="Latitude (°)", range=[-95, 95], tickvals=[-60, -30, 0, 30, 60], row=1, col=2)
    _style_dark_axis(fig, row=1, col=2)


def build_2d_ground_track_figure(result: SimulationResult, step_idx: int = 0) -> go.Figure:
    """Create a 2-panel companion visual: (Left) X-Y Sun/Eclipse Plane, (Right) Lat/Lon Ground Track."""
    r_km = result.r_BN_N_m / 1000.0
    n_total = len(result.time_sec)
    clamped_idx = max(0, min(n_total - 1, int(step_idx)))

    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.46, 0.54],
        subplot_titles=(
            "Ecliptic / Equatorial Projection (Sun +X, Shadow -X)",
            "Sub-Satellite Ground Track (Inertial Lon vs. Lat)",
        ),
    )

    point_colors = [ACTIVITY_COLORS.get(activity, "#64748b") for activity in display_activity_series(result)]
    background_idx = decimate_segment_indices(0, n_total, max(1, n_total // 450))
    background_colors = [point_colors[int(idx)] for idx in background_idx]

    _add_ecliptic_plane_panel(fig, r_km, background_idx, background_colors, clamped_idx)
    _add_ground_track_panel(fig, r_km, background_idx, background_colors, clamped_idx)

    fig.update_annotations(font={"color": "#e2e8f0", "size": 13})
    fig.update_layout(
        height=340,
        uirevision="ground_track_2d",
        font={"size": 12, "color": "#e2e8f0"},
        margin={"l": 50, "r": 24, "t": 40, "b": 42},
        paper_bgcolor="#0b1220",
        plot_bgcolor="#060b19",
    )
    return fig
