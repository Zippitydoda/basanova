"""Interactive 3D Earth, shadow cylinder, orbit, and attitude figure builder."""

from __future__ import annotations

import html
import math

import numpy as np
import plotly.graph_objects as go
from plotly.basedatatypes import BaseTraceType

from .constants import REQ_EARTH_KM
from .simulation import SimulationResult
from .telemetry_utils import (
    ACTIVITY_COLORS,
    display_activity_label,
    display_activity_series,
    iter_activity_segments,
)


def decimate_segment_indices(seg_start: int, end_i: int, stride: int) -> np.ndarray:
    """Return decimated indices in [seg_start, end_i) preserving both endpoints."""
    if end_i <= seg_start:
        return np.empty(0, dtype=int)
    step = max(1, int(stride))
    pts = np.arange(seg_start, end_i, step, dtype=int)
    if pts[-1] != end_i - 1:
        pts = np.append(pts, end_i - 1)
    return pts


def is_dead_at(result: SimulationResult, idx: int) -> bool:
    """Return True if the spacecraft has crossed the survival SoC breach timestamp at ``idx``."""
    breach_t = result.summary.first_breach_time_min
    return bool(breach_t is not None and float(result.time_min[idx]) >= breach_t - 1e-9)


def _earth_graticule_trace(r_grid: float) -> go.Scatter3d:
    grid_x: list[float | None] = []
    grid_y: list[float | None] = []
    grid_z: list[float | None] = []

    lon_ring = np.linspace(0.0, 2.0 * math.pi, 60)
    for lat_deg in (-60, -30, 30, 60):
        lat_r = math.radians(lat_deg)
        grid_x.extend((r_grid * math.cos(lat_r) * np.cos(lon_ring)).tolist() + [None])
        grid_y.extend((r_grid * math.cos(lat_r) * np.sin(lon_ring)).tolist() + [None])
        grid_z.extend([r_grid * math.sin(lat_r)] * len(lon_ring) + [None])

    lat_arc = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 30)
    for lon_deg in range(0, 360, 45):
        lon_r = math.radians(lon_deg)
        grid_x.extend((r_grid * np.cos(lat_arc) * np.cos(lon_r)).tolist() + [None])
        grid_y.extend((r_grid * np.cos(lat_arc) * np.sin(lon_r)).tolist() + [None])
        grid_z.extend((r_grid * np.sin(lat_arc)).tolist() + [None])

    return go.Scatter3d(
        x=grid_x,
        y=grid_y,
        z=grid_z,
        mode="lines",
        line={"color": "rgba(226, 232, 240, 0.22)", "width": 1.5},
        hoverinfo="skip",
        showlegend=False,
    )


def _earth_reference_ring_traces(r_grid: float) -> list[go.Scatter3d]:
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


def _sun_rays_traces(r_view_km: float, earth_radius_km: float) -> list[BaseTraceType]:
    ray_x: list[float | None] = []
    ray_y: list[float | None] = []
    ray_z: list[float | None] = []
    x_outer = r_view_km * 0.96
    x_inner = earth_radius_km * 1.32

    offsets = [
        (0.0, 0.0),
        (0.42 * earth_radius_km, 0.0),
        (-0.42 * earth_radius_km, 0.0),
        (0.0, 0.42 * earth_radius_km),
        (0.0, -0.42 * earth_radius_km),
    ]
    for offset_y, offset_z in offsets:
        ray_x.extend([x_outer, x_inner, None])
        ray_y.extend([offset_y, offset_y, None])
        ray_z.extend([offset_z, offset_z, None])

    rays = go.Scatter3d(
        x=ray_x,
        y=ray_y,
        z=ray_z,
        mode="lines",
        line={"color": "#fbbf24", "width": 3.5, "dash": "dash"},
        name="Incoming Sunlight (+X)",
        hoverinfo="skip",
    )
    sun_label = go.Scatter3d(
        x=[x_outer],
        y=[0.0],
        z=[0.58 * earth_radius_km],
        mode="text",
        text=["<b>SUN (+X)</b>"],
        textfont={"color": "#fde047", "size": 18},
        showlegend=False,
        hoverinfo="skip",
    )
    return [rays, sun_label]


def _orbit_activity_traces(result: SimulationResult) -> list[go.Scatter3d]:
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

        idx_arr = decimate_segment_indices(seg_start, end_i, stride)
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
            line={"color": ACTIVITY_COLORS.get(act, "#94a3b8"), "width": 5.5},
            name=f"Orbit: {act}",
            legendgroup=f"orb_{act}",
            showlegend=True,
            customdata=bucket["custom"],
            hovertemplate=(
                f"<b>Activity: {html.escape(act)}</b><br>"
                "t = %{customdata[0]:.1f} min (Orbit %{customdata[1]:.2f})<br>"
                "Illumination: %{customdata[2]}<br>"
                "Solar: %{customdata[3]} W | Load: %{customdata[4]} W<br>"
                "Battery SoC: %{customdata[5]}%<extra></extra>"
            ),
        )
        for act, bucket in grouped.items()
    ]


def collect_surface_target_points_km(result: SimulationResult) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Collect deduplicated surface target and ground-station coordinates (km) from resolved events."""
    imaging_target_pts: list[np.ndarray] = []
    ground_station_pts: list[np.ndarray] = []

    for event in result.resolved_events:
        if event.target_pos_N is None:
            continue
        point_km = event.target_pos_N / 1000.0
        if event.activity == "downlinking":
            if not any(np.linalg.norm(point_km - existing) < 25.0 for existing in ground_station_pts):
                ground_station_pts.append(point_km)
        elif event.activity == "imaging":
            if not any(np.linalg.norm(point_km - existing) < 25.0 for existing in imaging_target_pts):
                imaging_target_pts.append(point_km)
    return imaging_target_pts, ground_station_pts


def _ground_target_pins_trace(result: SimulationResult) -> list[go.Scatter3d]:
    imaging_target_pts, ground_station_pts = collect_surface_target_points_km(result)

    traces: list[go.Scatter3d] = []
    if imaging_target_pts:
        coords_km = np.vstack(imaging_target_pts) * 1.008
        traces.append(
            go.Scatter3d(
                x=coords_km[:, 0],
                y=coords_km[:, 1],
                z=coords_km[:, 2],
                mode="markers",
                marker={"size": 5.5, "color": "#38bdf8", "symbol": "diamond"},
                name="Imaging Ground Target",
                hovertemplate="<b>Imaging Target</b><extra></extra>",
            )
        )
    if ground_station_pts:
        coords_km = np.vstack(ground_station_pts) * 1.008
        traces.append(
            go.Scatter3d(
                x=coords_km[:, 0],
                y=coords_km[:, 1],
                z=coords_km[:, 2],
                mode="markers",
                marker={"size": 6.5, "color": "#f87171", "symbol": "square"},
                name="Ground Station",
                hovertemplate="<b>Ground Station</b><extra></extra>",
            )
        )
    return traces


def _spacecraft_marker_trace(result: SimulationResult, idx: int, is_dead: bool) -> go.Scatter3d:
    r_km = result.r_BN_N_m[idx] / 1000.0
    in_ecl = bool(result.in_eclipse[idx])
    act = display_activity_label(result.activity_series[idx], in_ecl, is_dead=is_dead)
    soc = float(result.battery_soc_pct[idx])
    rim_color = "#ef4444" if is_dead else ("#64748b" if in_ecl else "#fde047")

    safe_act_upper = html.escape(act.upper())
    safe_act = html.escape(act)
    safe_sc_name = html.escape(result.spacecraft.name)

    return go.Scatter3d(
        x=[float(r_km[0])],
        y=[float(r_km[1])],
        z=[float(r_km[2])],
        mode="markers+text",
        text=[f"<b>  {safe_act_upper}  {soc:.1f}%</b>"],
        textposition="top center",
        textfont={"color": "#ffffff", "size": 16},
        marker={
            "size": 13,
            "color": ACTIVITY_COLORS.get(act, "#f8fafc"),
            "line": {"color": rim_color, "width": 4.0},
            "symbol": "circle",
        },
        name="Spacecraft",
        hovertemplate=(
            f"<b>{safe_sc_name}</b><br>"
            f"t = {result.time_min[idx]:.1f} min | {safe_act}<br>"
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
        beam_color = "#f87171" if result.activity_series[idx] == "downlinking" else "#38bdf8"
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
    is_dead = is_dead_at(result, idx)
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
    t_min = float(result.time_min[idx])
    orb = float(result.orbit_number[idx]) + 1.0
    in_ecl = bool(result.in_eclipse[idx])
    is_dead = is_dead_at(result, idx)
    state_str = "ECLIPSE" if in_ecl else "SUNLIGHT"
    if is_dead:
        state_str = f"{state_str} | DEAD"
    act_str = html.escape(display_activity_label(result.activity_series[idx], in_ecl, is_dead=is_dead).upper())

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

    for frame_idx in frame_indices:
        frames.append(
            go.Frame(
                data=_dynamic_spacecraft_traces_at(result, frame_idx, vec_len_km, REQ_EARTH_KM),
                traces=dyn_indices,
                name=f"step_{frame_idx}",
                layout={"annotations": [_hud_annotation_at(result, frame_idx)]},
            )
        )
        slider_steps.append(
            {
                "args": [
                    [f"step_{frame_idx}"],
                    {"frame": {"duration": 65, "redraw": True}, "mode": "immediate", "transition": {"duration": 0}},
                ],
                "label": f"{result.time_min[frame_idx]:.1f}m",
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
    """Create the interactive 3D Earth, shadow cylinder, orbit, and attitude scene."""
    req_km = REQ_EARTH_KM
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
