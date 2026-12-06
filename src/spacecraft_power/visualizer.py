"""Stage 3: Interactive 3D Earth, sunlight/eclipse shadow, orbital activity, and attitude visualizer."""

from __future__ import annotations

import html
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import cast

import numpy as np
import plotly.graph_objects as go
from Basilisk.architecture import astroConstants
from plotly.basedatatypes import BaseTraceType
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots
from plotly.utils import PlotlyJSONEncoder

from ._visualizer_template import RealtimeHtmlContext, render_realtime_html
from .simulation import SimulationResult
from .telemetry_utils import (
    ACTIVITY_COLORS,
    dead_mask_for_result,
    display_activity_label,
    display_activity_series,
    iter_activity_segments,
)

VIZ_ACTIVITY_COLORS = ACTIVITY_COLORS


@lru_cache(maxsize=1)
def _get_plotlyjs_bundle() -> str:
    return get_plotlyjs()


def _safe_json_for_script(obj: object) -> str:
    raw = json.dumps(obj, cls=PlotlyJSONEncoder, separators=(",", ":"))
    return raw.replace("</", "<\\/")


def _earth_graticule_trace(r_grid: float) -> go.Scatter3d:
    """Build latitude/longitude graticule lines just above the Earth sphere."""
    gx: list[float | None] = []
    gy: list[float | None] = []
    gz: list[float | None] = []

    lon_ring = np.linspace(0.0, 2.0 * math.pi, 60)
    for lat_deg in (-60, -30, 30, 60):
        lat_r = math.radians(lat_deg)
        gx.extend((r_grid * math.cos(lat_r) * np.cos(lon_ring)).tolist() + [None])
        gy.extend((r_grid * math.cos(lat_r) * np.sin(lon_ring)).tolist() + [None])
        gz.extend([r_grid * math.sin(lat_r)] * len(lon_ring) + [None])

    lat_arc = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 30)
    for lon_deg in range(0, 360, 45):
        lon_r = math.radians(lon_deg)
        gx.extend((r_grid * np.cos(lat_arc) * np.cos(lon_r)).tolist() + [None])
        gy.extend((r_grid * np.cos(lat_arc) * np.sin(lon_r)).tolist() + [None])
        gz.extend((r_grid * np.sin(lat_arc)).tolist() + [None])

    return go.Scatter3d(
        x=gx,
        y=gy,
        z=gz,
        mode="lines",
        line={"color": "rgba(226, 232, 240, 0.22)", "width": 1.5},
        hoverinfo="skip",
        showlegend=False,
    )


def _earth_reference_ring_traces(r_grid: float) -> list[go.Scatter3d]:
    """Build highlighted Equator and Day/Night Terminator rings on Earth."""
    lon_ring = np.linspace(0.0, 2.0 * math.pi, 60)
    equator = go.Scatter3d(
        x=(r_grid * np.cos(lon_ring)).tolist(),
        y=(r_grid * np.sin(lon_ring)).tolist(),
        z=[0.0] * len(lon_ring),
        mode="lines",
        line={"color": "rgba(125, 211, 252, 0.55)", "width": 2.5},
        name="Equator",
        showlegend=False,
        hoverinfo="skip",
    )
    terminator = go.Scatter3d(
        x=[0.0] * len(lon_ring),
        y=(r_grid * np.cos(lon_ring)).tolist(),
        z=(r_grid * np.sin(lon_ring)).tolist(),
        mode="lines",
        line={"color": "rgba(251, 191, 36, 0.65)", "width": 2.5, "dash": "dot"},
        name="Day/Night Terminator",
        hoverinfo="skip",
    )
    return [equator, terminator]


def _earth_sphere_traces(req_km: float) -> list[BaseTraceType]:
    """Create a day/night solar-illuminated 3D Earth sphere (+X sunlit, -X nightside) plus graticule."""
    u = np.linspace(0.0, 2.0 * math.pi, 44)
    v = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 23)
    uu, vv = np.meshgrid(u, v)

    x = req_km * np.cos(vv) * np.cos(uu)
    earth_colorscale = [
        [0.00, "#071126"],
        [0.44, "#0d1f42"],
        [0.49, "#1b3b6f"],
        [0.51, "#1d6fa5"],
        [0.72, "#2892d7"],
        [1.00, "#67c7f5"],
    ]
    earth_surface = go.Surface(
        x=x,
        y=req_km * np.cos(vv) * np.sin(uu),
        z=req_km * np.sin(vv),
        surfacecolor=x / req_km,  # Solar illumination cosine (+1 subsolar +X, -1 midnight -X)
        cmin=-1.0,
        cmax=1.0,
        colorscale=earth_colorscale,
        showscale=False,
        hoverinfo="skip",
        name="Earth",
        lighting={"ambient": 0.78, "diffuse": 0.45, "specular": 0.12, "roughness": 0.65},
    )

    r_grid = req_km * 1.004
    return [earth_surface, _earth_graticule_trace(r_grid), *_earth_reference_ring_traces(r_grid)]


def _shadow_cylinder_trace(req_km: float, shadow_len_km: float) -> go.Surface:
    """Translucent 3D Earth umbra cylinder extending along -X behind Earth."""
    theta = np.linspace(0.0, 2.0 * math.pi, 32)
    x_vals = np.array([0.0, -shadow_len_km], dtype=float)
    tt, xx = np.meshgrid(theta, x_vals)

    return go.Surface(
        x=xx,
        y=req_km * np.cos(tt),
        z=req_km * np.sin(tt),
        surfacecolor=np.zeros_like(xx),
        colorscale=[[0.0, "#312e81"], [1.0, "#312e81"]],
        opacity=0.20,
        showscale=False,
        name="Earth Shadow (Eclipse)",
        hoverinfo="skip",
    )


def _sun_rays_traces(r_view_km: float, req_km: float) -> list[BaseTraceType]:
    """Golden incoming sunlight rays from +X."""
    rx: list[float | None] = []
    ry: list[float | None] = []
    rz: list[float | None] = []
    x_outer = r_view_km * 0.96
    x_inner = req_km * 1.32

    offsets = [
        (0.0, 0.0),
        (0.42 * req_km, 0.0),
        (-0.42 * req_km, 0.0),
        (0.0, 0.42 * req_km),
        (0.0, -0.42 * req_km),
    ]
    for oy, oz in offsets:
        rx.extend([x_outer, x_inner, None])
        ry.extend([oy, oy, None])
        rz.extend([oz, oz, None])

    rays = go.Scatter3d(
        x=rx,
        y=ry,
        z=rz,
        mode="lines",
        line={"color": "#fbbf24", "width": 3.5, "dash": "dash"},
        name="Incoming Sunlight (+X)",
        hoverinfo="skip",
    )
    sun_label = go.Scatter3d(
        x=[x_outer],
        y=[0.0],
        z=[0.58 * req_km],
        mode="text",
        text=["<b>SUN (+X)</b>"],
        textfont={"color": "#fde047", "size": 18},
        showlegend=False,
        hoverinfo="skip",
    )
    return [rays, sun_label]


def _decimate_segment_indices(seg_start: int, end_i: int, stride: int) -> np.ndarray:
    """Return decimated indices in [seg_start, end_i) preserving both endpoints."""
    if end_i <= seg_start:
        return np.empty(0, dtype=int)
    step = max(1, int(stride))
    pts = np.arange(seg_start, end_i, step, dtype=int)
    if pts[-1] != end_i - 1:
        pts = np.append(pts, end_i - 1)
    return pts


def _orbit_activity_traces(result: SimulationResult) -> list[go.Scatter3d]:
    """Group orbital path segments by activity (1 trace per unique activity for fast redraws)."""
    r_km = result.r_BN_N_m / 1000.0
    n = len(r_km)
    if n < 2:
        return []

    stride = max(1, n // 900)
    grouped: dict[str, dict[str, list]] = {}
    for seg_start, seg_end, act in iter_activity_segments(display_activity_series(result)):
        end_i = min(seg_end + 1, n)  # overlap 1 vertex so segments connect seamlessly
        bucket = grouped.setdefault(act, {"x": [], "y": [], "z": [], "custom": []})
        if bucket["x"]:
            bucket["x"].append(None)
            bucket["y"].append(None)
            bucket["z"].append(None)
            bucket["custom"].append([0.0, 0.0, "", 0.0, 0.0, 0.0])

        idx_arr = _decimate_segment_indices(seg_start, end_i, stride)
        illum_labels = np.where(result.in_eclipse[idx_arr], "Eclipse (Shadow)", "Sunlight")
        custom = np.column_stack(
            (
                result.time_min[idx_arr],
                result.orbit_number[idx_arr],
                illum_labels,
                np.round(result.solar_power_w[idx_arr], 1),
                np.round(result.total_load_w[idx_arr], 1),
                np.round(result.battery_soc_pct[idx_arr], 2),
            )
        )
        bucket["x"].extend(r_km[idx_arr, 0].tolist())
        bucket["y"].extend(r_km[idx_arr, 1].tolist())
        bucket["z"].extend(r_km[idx_arr, 2].tolist())
        bucket["custom"].extend(custom.tolist())

    return [
        go.Scatter3d(
            x=bucket["x"],
            y=bucket["y"],
            z=bucket["z"],
            mode="lines",
            line={"color": VIZ_ACTIVITY_COLORS.get(act, "#94a3b8"), "width": 5.5},
            name=f"Orbit: {act}",
            legendgroup=f"orb_{act}",
            showlegend=True,
            customdata=bucket["custom"],
            hovertemplate=(
                f"<b>Activity: {act}</b><br>"
                "t = %{customdata[0]:.1f} min (Orbit %{customdata[1]:.2f})<br>"
                "Illumination: %{customdata[2]}<br>"
                "Solar: %{customdata[3]} W | Load: %{customdata[4]} W<br>"
                "Battery SoC: %{customdata[5]}%<extra></extra>"
            ),
        )
        for act, bucket in grouped.items()
    ]


def _ground_target_pins_trace(result: SimulationResult) -> list[go.Scatter3d]:
    """Plot unique imaging ground targets and downlink ground stations on Earth's surface."""
    img_pts: list[np.ndarray] = []
    gs_pts: list[np.ndarray] = []

    for ev in result.resolved_events:
        if ev.target_pos_N is None:
            continue
        pt_km = ev.target_pos_N / 1000.0
        if ev.activity == "downlinking":
            if not any(np.linalg.norm(pt_km - p) < 25.0 for p in gs_pts):
                gs_pts.append(pt_km)
        elif ev.activity == "imaging":
            if not any(np.linalg.norm(pt_km - p) < 25.0 for p in img_pts):
                img_pts.append(pt_km)

    out: list[go.Scatter3d] = []
    if img_pts:
        arr = np.vstack(img_pts) * 1.008
        out.append(
            go.Scatter3d(
                x=arr[:, 0],
                y=arr[:, 1],
                z=arr[:, 2],
                mode="markers",
                marker={"size": 5.5, "color": "#38bdf8", "symbol": "diamond"},
                name="Imaging Ground Target",
                hovertemplate="<b>Imaging Target</b><extra></extra>",
            )
        )
    if gs_pts:
        arr = np.vstack(gs_pts) * 1.008
        out.append(
            go.Scatter3d(
                x=arr[:, 0],
                y=arr[:, 1],
                z=arr[:, 2],
                mode="markers",
                marker={"size": 6.5, "color": "#f87171", "symbol": "square"},
                name="Ground Station",
                hovertemplate="<b>Ground Station</b><extra></extra>",
            )
        )
    return out


def _is_dead_at(result: SimulationResult, idx: int) -> bool:
    breach_t = result.summary.first_breach_time_min
    return bool(breach_t is not None and float(result.time_min[idx]) >= breach_t - 1e-9)


def _spacecraft_marker_trace(result: SimulationResult, idx: int, is_dead: bool) -> go.Scatter3d:
    r_km = result.r_BN_N_m[idx] / 1000.0
    in_ecl = bool(result.in_eclipse[idx])
    act = display_activity_label(result.activity_series[idx], in_ecl, is_dead=is_dead)
    soc = float(result.battery_soc_pct[idx])
    rim_color = "#ef4444" if is_dead else ("#64748b" if in_ecl else "#fde047")

    return go.Scatter3d(
        x=[float(r_km[0])],
        y=[float(r_km[1])],
        z=[float(r_km[2])],
        mode="markers+text",
        text=[f"<b>  {act.upper()}  {soc:.1f}%</b>"],
        textposition="top center",
        textfont={"color": "#ffffff", "size": 16},
        marker={
            "size": 13,
            "color": VIZ_ACTIVITY_COLORS.get(act, "#f8fafc"),
            "line": {"color": rim_color, "width": 4.0},
            "symbol": "circle",
        },
        name="Spacecraft",
        hovertemplate=(
            f"<b>{result.spacecraft.name}</b><br>"
            f"t = {result.time_min[idx]:.1f} min | {act}<br>"
            f"State: {'ECLIPSE' if in_ecl else 'SUNLIGHT'}<br>"
            f"Solar: {float(result.solar_power_w[idx]):.1f} W | "
            f"Load: {float(result.total_load_w[idx]):.1f} W<br>"
            f"SoC: {soc:.2f}%<extra></extra>"
        ),
    )


def _target_los_trace(
    result: SimulationResult,
    idx: int,
    is_dead: bool,
    req_km: float,
) -> go.Scatter3d:
    r_km = result.r_BN_N_m[idx] / 1000.0
    tgt_m = result.target_pos_N_m[idx]
    if (not is_dead) and np.all(np.isfinite(tgt_m)):
        tgt_km = tgt_m / 1000.0
        act = result.activity_series[idx]
        beam_color = "#f87171" if act == "downlinking" else "#38bdf8"
        return go.Scatter3d(
            x=[float(r_km[0]), float(tgt_km[0])],
            y=[float(r_km[1]), float(tgt_km[1])],
            z=[float(r_km[2]), float(tgt_km[2])],
            mode="lines+markers",
            line={"color": beam_color, "width": 6, "dash": "solid"},
            marker={"size": [2, 8], "color": beam_color},
            name="Target / Downlink Beam",
            hoverinfo="skip",
        )

    r_hat = r_km / max(1e-6, float(np.linalg.norm(r_km)))
    sub_sat_km = req_km * 1.005 * r_hat
    return go.Scatter3d(
        x=[float(r_km[0]), float(sub_sat_km[0])],
        y=[float(r_km[1]), float(sub_sat_km[1])],
        z=[float(r_km[2]), float(sub_sat_km[2])],
        mode="lines",
        line={"color": "rgba(148, 163, 184, 0.55)", "width": 3, "dash": "dot"},
        name="Nadir Sub-Sat Line",
        hoverinfo="skip",
    )


def _dynamic_spacecraft_traces_at(
    result: SimulationResult,
    idx: int,
    vec_len_km: float,
    req_km: float,
) -> list[go.Scatter3d]:
    """Build the 3 dynamic traces updated at each scrubbed/animated timestep."""
    is_dead = _is_dead_at(result, idx)
    r_km = result.r_BN_N_m[idx] / 1000.0
    tip_panel = r_km + vec_len_km * result.panel_normal_N[idx]

    panel_vec = go.Scatter3d(
        x=[float(r_km[0]), float(tip_panel[0])],
        y=[float(r_km[1]), float(tip_panel[1])],
        z=[float(r_km[2]), float(tip_panel[2])],
        mode="lines+markers",
        line={"color": "#facc15", "width": 7},
        marker={"size": [2, 7], "color": "#facc15", "symbol": "diamond"},
        name="Solar Array Normal",
        hoverinfo="skip",
    )
    return [
        _spacecraft_marker_trace(result, idx, is_dead),
        panel_vec,
        _target_los_trace(result, idx, is_dead, req_km),
    ]


def _hud_annotation_at(result: SimulationResult, idx: int) -> dict:
    """High-contrast live telemetry HUD pinned to the top-right corner of the 3D scene."""
    t_min = float(result.time_min[idx])
    orb = float(result.orbit_number[idx]) + 1.0
    in_ecl = bool(result.in_eclipse[idx])
    is_dead = _is_dead_at(result, idx)
    state_str = "ECLIPSE" if in_ecl else "SUNLIGHT"
    if is_dead:
        state_str = f"{state_str} | DEAD"
    act_str = display_activity_label(result.activity_series[idx], in_ecl, is_dead=is_dead).upper()

    hud_text = (
        f"<b>Time:</b> {t_min:.1f} min (Orbit {orb:.2f}) | <b>{state_str}</b><br>"
        f"<b>Activity:</b> {act_str} | <b>Sun Tilt:</b> {float(result.panel_sun_angle_deg[idx]):.1f}° "
        f"(cos={float(result.cosine_factor[idx]):.2f})<br>"
        f"<b>Solar:</b> +{float(result.solar_power_w[idx]):.0f} W | "
        f"<b>Load:</b> -{float(result.total_load_w[idx]):.0f} W | "
        f"<b>SoC:</b> {float(result.battery_soc_pct[idx]):.2f}% ({float(result.battery_energy_wh[idx]):.1f} Wh)"
    )
    return {
        "text": hud_text,
        "xref": "paper",
        "yref": "paper",
        "x": 0.99,
        "y": 0.98,
        "xanchor": "right",
        "yanchor": "top",
        "showarrow": False,
        "align": "left",
        "bgcolor": "rgba(15, 23, 42, 0.92)",
        "bordercolor": "#38bdf8",
        "borderwidth": 1.5,
        "borderpad": 10,
        "font": {"size": 14, "color": "#f8fafc", "family": "Consolas, monospace"},
    }


def _build_3d_animation_controls(
    result: SimulationResult,
    clamped_idx: int,
    dyn_start_idx: int,
    vec_len_km: float,
    max_anim_frames: int,
) -> tuple[list[go.Frame], list[dict], list[dict]]:
    """Build Plotly animation frames, Play/Pause buttons, and time slider."""
    n_total = len(result.time_sec)
    stride = max(1, n_total // max_anim_frames)
    frame_indices = list(range(0, n_total, stride))
    if frame_indices[-1] != n_total - 1:
        frame_indices.append(n_total - 1)
    if clamped_idx not in frame_indices:
        frame_indices.append(clamped_idx)
        frame_indices.sort()

    dyn_indices = [dyn_start_idx, dyn_start_idx + 1, dyn_start_idx + 2]
    frames: list[go.Frame] = []
    slider_steps: list[dict] = []

    for f_idx in frame_indices:
        frames.append(
            go.Frame(
                data=_dynamic_spacecraft_traces_at(result, f_idx, vec_len_km, astroConstants.REQ_EARTH),
                traces=dyn_indices,
                name=f"step_{f_idx}",
                layout={"annotations": [_hud_annotation_at(result, f_idx)]},
            )
        )
        slider_steps.append(
            {
                "args": [
                    [f"step_{f_idx}"],
                    {"frame": {"duration": 65, "redraw": True}, "mode": "immediate", "transition": {"duration": 0}},
                ],
                "label": f"{result.time_min[f_idx]:.1f}m",
                "method": "animate",
            }
        )

    updatemenus = [
        {
            "type": "buttons",
            "showactive": False,
            "x": 0.02,
            "y": 0.04,
            "xanchor": "left",
            "yanchor": "bottom",
            "bgcolor": "#1e293b",
            "bordercolor": "#475569",
            "font": {"color": "#f8fafc", "size": 14},
            "buttons": [
                {
                    "label": "Play Orbit",
                    "method": "animate",
                    "args": [
                        None,
                        {"frame": {"duration": 65, "redraw": True}, "fromcurrent": True, "transition": {"duration": 0}},
                    ],
                },
                {
                    "label": "Pause",
                    "method": "animate",
                    "args": [
                        [None],
                        {"frame": {"duration": 0, "redraw": False}, "mode": "immediate", "transition": {"duration": 0}},
                    ],
                },
            ],
        }
    ]
    sliders = [
        {
            "active": frame_indices.index(clamped_idx),
            "x": 0.19,
            "y": 0.02,
            "len": 0.78,
            "pad": {"b": 8, "t": 15},
            "currentvalue": {"prefix": "Mission Time: ", "visible": True, "font": {"color": "#f8fafc", "size": 15}},
            "font": {"color": "#cbd5e1", "size": 13},
            "steps": slider_steps,
        }
    ]
    return frames, updatemenus, sliders


def build_3d_orbit_visualizer(
    result: SimulationResult,
    step_idx: int = 0,
    animate: bool = False,
    max_anim_frames: int = 110,
) -> go.Figure:
    """Create the Stage 3 interactive 3D Earth, shadow cylinder, orbit, and pointing scene."""
    req_km = astroConstants.REQ_EARTH
    r_view_km = max(9600.0, (req_km + result.altitude_km) * 1.42)
    vec_len_km = max(1800.0, (req_km + result.altitude_km) * 0.28)
    clamped_idx = max(0, min(len(result.time_sec) - 1, int(step_idx)))

    static_traces: list[BaseTraceType] = [
        *_earth_sphere_traces(req_km),
        _shadow_cylinder_trace(req_km, shadow_len_km=r_view_km * 0.98),
        *_sun_rays_traces(r_view_km, req_km),
        *_orbit_activity_traces(result),
        *_ground_target_pins_trace(result),
    ]
    fig = go.Figure(data=[*static_traces, *_dynamic_spacecraft_traces_at(result, clamped_idx, vec_len_km, req_km)])

    updatemenus = None
    sliders = None
    if animate and len(result.time_sec) > 2:
        fig.frames, updatemenus, sliders = _build_3d_animation_controls(
            result, clamped_idx, len(static_traces), vec_len_km, max_anim_frames
        )

    axis_style = {
        "range": [-r_view_km, r_view_km],
        "backgroundcolor": "#060b19",
        "gridcolor": "rgba(148, 163, 184, 0.22)",
        "zerolinecolor": "rgba(148, 163, 184, 0.35)",
        "showbackground": True,
        "tickfont": {"color": "#e2e8f0", "size": 13},
        "title": {"font": {"color": "#f8fafc", "size": 15}},
    }

    fig.update_layout(
        height=760,
        uirevision="orbit_3d_scene",
        paper_bgcolor="#060b19",
        plot_bgcolor="#060b19",
        font={"color": "#f8fafc", "size": 14},
        margin={"l": 0, "r": 0, "t": 40, "b": 10},
        annotations=[_hud_annotation_at(result, clamped_idx)],
        hoverlabel={"bgcolor": "#0f172a", "bordercolor": "#38bdf8", "font": {"size": 14, "color": "#f8fafc"}},
        scene={
            "xaxis": {
                **axis_style,
                "title": {"text": "<b>X — Sunward (km)</b>", "font": {"color": "#fde047", "size": 15}},
            },
            "yaxis": {**axis_style, "title": {"text": "<b>Y (km)</b>", "font": {"color": "#f8fafc", "size": 15}}},
            "zaxis": {
                **axis_style,
                "title": {"text": "<b>Z — North (km)</b>", "font": {"color": "#f8fafc", "size": 15}},
            },
            "aspectmode": "cube",
            "camera": {"eye": {"x": 1.15, "y": -1.55, "z": 0.95}},
        },
        legend={
            "x": 0.01,
            "y": 0.98,
            "bgcolor": "rgba(15, 23, 42, 0.90)",
            "bordercolor": "rgba(148, 163, 184, 0.50)",
            "borderwidth": 1,
            "font": {"color": "#f8fafc", "size": 14},
        },
        updatemenus=updatemenus,
        sliders=sliders,
    )
    return fig


def _add_ecliptic_plane_panel(
    fig: go.Figure,
    r_km: np.ndarray,
    bg_idx: np.ndarray,
    bg_colors: list[str],
    clamped_idx: int,
) -> None:
    """Populate the left X-Y Sun/Shadow projection panel on the 2D figure."""
    req_km = astroConstants.REQ_EARTH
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
    """Populate the right inertial Lat/Lon ground-track panel on the 2D figure."""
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

    colors_pts = [VIZ_ACTIVITY_COLORS.get(a, "#64748b") for a in display_activity_series(result)]
    bg_idx = _decimate_segment_indices(0, n_total, max(1, n_total // 450))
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


def _build_realtime_frame_entry(
    result: SimulationResult,
    idx: int,
    is_dead: bool,
    vec_len_km: float,
    req_km: float,
) -> dict[str, object]:
    r_km = result.r_BN_N_m[idx] / 1000.0
    in_ecl = bool(result.in_eclipse[idx])
    act = display_activity_label(str(result.activity_series[idx]), in_ecl, is_dead=is_dead)
    tip_panel = r_km + vec_len_km * result.panel_normal_N[idx]

    tgt_m = result.target_pos_N_m[idx]
    r_norm = max(1e-6, float(np.linalg.norm(r_km)))
    if (not is_dead) and np.all(np.isfinite(tgt_m)):
        beam_end = tgt_m / 1000.0
        beam_target = 1
        beam_color = "#f87171" if act == "downlinking" else "#38bdf8"
    else:
        beam_end = req_km * 1.005 * (r_km / r_norm)
        beam_target = 0
        beam_color = "rgba(148, 163, 184, 0.55)"

    return {
        "t": round(float(result.time_min[idx]), 2),
        "orb": round(float(result.orbit_number[idx]) + 1.0, 2),
        "ecl": 1 if in_ecl else 0,
        "dead": 1 if is_dead else 0,
        "act": act,
        "col": VIZ_ACTIVITY_COLORS.get(act, "#f8fafc"),
        "rim": "#ef4444" if is_dead else ("#64748b" if in_ecl else "#fde047"),
        "tilt": round(float(result.panel_sun_angle_deg[idx]), 1),
        "cos": round(float(result.cosine_factor[idx]), 2),
        "sol": round(float(result.solar_power_w[idx]), 0),
        "load": round(float(result.total_load_w[idx]), 0),
        "soc": round(float(result.battery_soc_pct[idx]), 2),
        "wh": round(float(result.battery_energy_wh[idx]), 1),
        "r": [round(float(r_km[0]), 2), round(float(r_km[1]), 2), round(float(r_km[2]), 2)],
        "p": [round(float(tip_panel[0]), 2), round(float(tip_panel[1]), 2), round(float(tip_panel[2]), 2)],
        "b": [round(float(beam_end[0]), 2), round(float(beam_end[1]), 2), round(float(beam_end[2]), 2)],
        "bt": beam_target,
        "bc": beam_color,
        "lon": round(math.degrees(math.atan2(float(r_km[1]), float(r_km[0]))), 2),
        "lat": round(math.degrees(math.asin(max(-1.0, min(1.0, float(r_km[2]) / r_norm)))), 2),
    }


def _build_realtime_frames_payload(
    result: SimulationResult,
    indices: list[int],
    vec_len_km: float,
    req_km: float,
) -> list[dict[str, object]]:
    dead_mask = dead_mask_for_result(result)
    return [
        _build_realtime_frame_entry(result, idx, bool(dead_mask[idx]), vec_len_km, req_km)
        for idx in indices
    ]


def build_realtime_visualizer_html(
    result: SimulationResult,
    *,
    max_points: int = 1200,
    include_plotlyjs: bool = True,
) -> str:
    """Build a self-contained HTML/JS real-time player using Plotly.restyle + requestAnimationFrame."""
    req_km = astroConstants.REQ_EARTH
    vec_len_km = max(1800.0, (req_km + result.altitude_km) * 0.28)

    fig_3d = build_3d_orbit_visualizer(result, step_idx=0, animate=False)
    fig_3d.update_layout(annotations=[], height=700, margin={"l": 0, "r": 0, "t": 16, "b": 10})
    n3 = len(cast(tuple[BaseTraceType, ...], fig_3d.data))
    if n3 >= 3 and len(result.activity_series) > 0:
        init_dead = _is_dead_at(result, 0)
        init_act = display_activity_label(str(result.activity_series[0]), bool(result.in_eclipse[0]), is_dead=init_dead)
        fig_3d.update_traces(
            text=[f"<b>  {init_act.upper()}</b>"],
            selector={"name": "Spacecraft"},
        )

    fig_2d = build_2d_ground_track_figure(result, step_idx=0)
    fig_2d.update_layout(height=360)

    n_total = len(result.time_sec)
    if n_total <= 0:
        indices = [0]
    elif n_total <= max_points:
        indices = list(range(n_total))
    else:
        indices = np.linspace(0, n_total - 1, max_points, dtype=int).tolist()
        if indices[-1] != n_total - 1:
            indices.append(n_total - 1)

    meta_payload = {
        "minSocLimit": float(result.summary.min_soc_limit_pct),
        "scName": str(result.spacecraft.name),
        "maxTimeMin": round(float(result.time_min[-1]) if n_total > 0 else 1.0, 2),
        "dyn3d": [n3 - 3, n3 - 2, n3 - 1],
        "dyn2d": [2, 4],
    }

    return render_realtime_html(
        RealtimeHtmlContext(
            escaped_title=html.escape(result.spacecraft.name),
            plotly_script_tag=f"<script>{_get_plotlyjs_bundle()}</script>" if include_plotlyjs else "",
            fig3d_json=_safe_json_for_script(fig_3d.to_plotly_json()),
            fig2d_json=_safe_json_for_script(fig_2d.to_plotly_json()),
            frames_json=_safe_json_for_script(_build_realtime_frames_payload(result, indices, vec_len_km, req_km)),
            meta_json=_safe_json_for_script(meta_payload),
        )
    )


def save_3d_visualizer_html(
    result: SimulationResult,
    output_path: str | Path,
    animate: bool = True,
    include_plotlyjs: bool | str = True,
) -> Path:
    """Export a standalone interactive HTML file of the 3D Stage 3 orbit visualizer."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if animate and include_plotlyjs is True:
        out.write_text(build_realtime_visualizer_html(result, include_plotlyjs=True), encoding="utf-8")
        return out
    fig = build_3d_orbit_visualizer(result, step_idx=0, animate=animate)
    fig.write_html(str(out), include_plotlyjs=include_plotlyjs)
    return out
