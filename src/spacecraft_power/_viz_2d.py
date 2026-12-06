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


def _add_ecliptic_plane_panel(
    fig: go.Figure,
    r_km: np.ndarray,
    bg_idx: np.ndarray,
    bg_colors: list[str],
    clamped_idx: int,
) -> None:
    req_km = REQ_EARTH_KM
    r_orb_km = float(np.max(np.linalg.norm(r_km, axis=1))) if len(r_km) else req_km + 500.0
    r_lim = max(9000.0, r_orb_km * 1.32)

    fig.add_shape(
        type="rect",
        x0=-r_lim,
        x1=0.0,
        y0=-req_km,
        y1=req_km,
        fillcolor="rgba(71, 85, 105, 0.25)",
        line={"width": 0},
        layer="below",
        row=1,
        col=1,
    )
    ang = np.linspace(0.0, 2.0 * math.pi, 120)
    fig.add_trace(
        go.Scatter(
            x=req_km * np.cos(ang),
            y=req_km * np.sin(ang),
            fill="toself",
            fillcolor="rgba(56, 189, 248, 0.28)",
            line={"color": "#0284c7", "width": 2},
            name="Earth",
            showlegend=False,
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=r_km[bg_idx, 0],
            y=r_km[bg_idx, 1],
            mode="markers",
            marker={"size": 4.5, "color": bg_colors},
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
            marker={"size": 12, "color": "#facc15", "line": {"color": "#0f172a", "width": 2}},
            name="Spacecraft Now",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.update_xaxes(
        title_text="X — Toward Sun (km)",
        range=[-r_lim, r_lim],
        scaleanchor="y",
        scaleratio=1,
        row=1,
        col=1,
    )
    fig.update_yaxes(title_text="Y (km)", range=[-r_lim, r_lim], row=1, col=1)


def _add_ground_track_panel(
    fig: go.Figure,
    r_km: np.ndarray,
    bg_idx: np.ndarray,
    bg_colors: list[str],
    clamped_idx: int,
) -> None:
    r_norm = np.linalg.norm(r_km, axis=1)
    lat_deg = np.degrees(np.arcsin(np.clip(r_km[:, 2] / np.maximum(1e-6, r_norm), -1.0, 1.0)))
    lon_deg = np.degrees(np.arctan2(r_km[:, 1], r_km[:, 0]))

    for x0_n, x1_n in [(-180.0, -90.0), (90.0, 180.0)]:
        fig.add_shape(
            type="rect",
            x0=x0_n,
            x1=x1_n,
            y0=-95.0,
            y1=95.0,
            fillcolor="rgba(100, 116, 139, 0.18)",
            line={"width": 0},
            layer="below",
            row=1,
            col=2,
        )

    fig.add_trace(
        go.Scatter(
            x=lon_deg[bg_idx],
            y=lat_deg[bg_idx],
            mode="markers",
            marker={"size": 5, "color": bg_colors},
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
            marker={"size": 12, "color": "#facc15", "line": {"color": "#0f172a", "width": 2}},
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

    colors_pts = [ACTIVITY_COLORS.get(a, "#64748b") for a in display_activity_series(result)]
    bg_idx = decimate_segment_indices(0, n_total, max(1, n_total // 450))
    bg_colors = [colors_pts[int(i)] for i in bg_idx]

    _add_ecliptic_plane_panel(fig, r_km, bg_idx, bg_colors, clamped_idx)
    _add_ground_track_panel(fig, r_km, bg_idx, bg_colors, clamped_idx)

    fig.update_layout(
        height=400,
        uirevision="ground_track_2d",
        font={"size": 13},
        margin={"l": 50, "r": 30, "t": 45, "b": 45},
        template="plotly_white",
    )
    return fig
