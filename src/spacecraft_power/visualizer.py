"""Stage 3: Interactive 3D Earth, sunlight/eclipse shadow, orbital activity, and attitude visualizer."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from Basilisk.architecture import astroConstants
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots
from plotly.utils import PlotlyJSONEncoder

from .simulation import SimulationResult
from .telemetry_utils import (
    ACTIVITY_COLORS,
    dead_mask_for_result,
    display_activity_label,
    display_activity_series,
    iter_activity_segments,
)

VIZ_ACTIVITY_COLORS = ACTIVITY_COLORS
_PLOTLY_JS_CACHE: str | None = None


def _get_plotlyjs_bundle() -> str:
    global _PLOTLY_JS_CACHE
    if _PLOTLY_JS_CACHE is None:
        _PLOTLY_JS_CACHE = get_plotlyjs()
    return _PLOTLY_JS_CACHE


def _safe_json_for_script(obj: object) -> str:
    raw = json.dumps(obj, cls=PlotlyJSONEncoder, separators=(",", ":"))
    return raw.replace("</", "<\\/")


def _earth_sphere_traces(req_km: float) -> list[go.BaseTraceType]:
    """Create a day/night solar-illuminated 3D Earth sphere (+X sunlit, -X nightside) plus graticule."""
    u = np.linspace(0.0, 2.0 * math.pi, 44)
    v = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 23)
    uu, vv = np.meshgrid(u, v)

    x = req_km * np.cos(vv) * np.cos(uu)
    y = req_km * np.cos(vv) * np.sin(uu)
    z = req_km * np.sin(vv)

    # Solar illumination cosine (+1 at subsolar +X, -1 at midnight -X)
    illum = x / req_km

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
        y=y,
        z=z,
        surfacecolor=illum,
        cmin=-1.0,
        cmax=1.0,
        colorscale=earth_colorscale,
        showscale=False,
        hoverinfo="skip",
        name="Earth",
        lighting={
            "ambient": 0.78,
            "diffuse": 0.45,
            "specular": 0.12,
            "roughness": 0.65,
        },
    )

    # Graticule parallels & meridians for clear 3D orientation
    gx: list[float | None] = []
    gy: list[float | None] = []
    gz: list[float | None] = []
    r_grid = req_km * 1.004
    lon_ring = np.linspace(0.0, 2.0 * math.pi, 60)
    for lat_deg in (-60, -30, 30, 60):
        lat_r = math.radians(lat_deg)
        gx.extend((r_grid * math.cos(lat_r) * np.cos(lon_ring)).tolist() + [None])
        gy.extend((r_grid * math.cos(lat_r) * np.sin(lon_ring)).tolist() + [None])
        gz.extend([r_grid * math.sin(lat_r)] * len(lon_ring) + [None])

    lat_arc = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 30)
    for lon_deg in range(0, 360, 45):
        lon_r = math.radians(lon_deg)
        gx.extend((r_grid * np.cos(lat_arc) * math.cos(lon_r)).tolist() + [None])
        gy.extend((r_grid * np.cos(lat_arc) * math.sin(lon_r)).tolist() + [None])
        gz.extend((r_grid * np.sin(lat_arc)).tolist() + [None])

    graticule = go.Scatter3d(
        x=gx,
        y=gy,
        z=gz,
        mode="lines",
        line={"color": "rgba(226, 232, 240, 0.22)", "width": 1.5},
        hoverinfo="skip",
        showlegend=False,
    )

    # Highlighted Equator & Day-Night Terminator ring (x = 0)
    eq_x = (r_grid * np.cos(lon_ring)).tolist()
    eq_y = (r_grid * np.sin(lon_ring)).tolist()
    eq_z = [0.0] * len(lon_ring)
    equator = go.Scatter3d(
        x=eq_x,
        y=eq_y,
        z=eq_z,
        mode="lines",
        line={"color": "rgba(125, 211, 252, 0.55)", "width": 2.5},
        name="Equator",
        showlegend=False,
        hoverinfo="skip",
    )

    term_x = [0.0] * len(lon_ring)
    term_y = (r_grid * np.cos(lon_ring)).tolist()
    term_z = (r_grid * np.sin(lon_ring)).tolist()
    terminator = go.Scatter3d(
        x=term_x,
        y=term_y,
        z=term_z,
        mode="lines",
        line={"color": "rgba(251, 191, 36, 0.65)", "width": 2.5, "dash": "dot"},
        name="Day/Night Terminator",
        hoverinfo="skip",
    )

    return [earth_surface, graticule, equator, terminator]


def _shadow_cylinder_trace(req_km: float, shadow_len_km: float) -> go.Surface:
    """Translucent 3D Earth umbra cylinder extending along -X behind Earth."""
    theta = np.linspace(0.0, 2.0 * math.pi, 32)
    x_vals = np.array([0.0, -shadow_len_km], dtype=float)
    tt, xx = np.meshgrid(theta, x_vals)
    yy = req_km * np.cos(tt)
    zz = req_km * np.sin(tt)

    return go.Surface(
        x=xx,
        y=yy,
        z=zz,
        surfacecolor=np.zeros_like(xx),
        colorscale=[[0.0, "#312e81"], [1.0, "#312e81"]],
        opacity=0.20,
        showscale=False,
        name="Earth Shadow (Eclipse)",
        hoverinfo="skip",
    )


def _sun_rays_traces(r_view_km: float, req_km: float) -> list[go.BaseTraceType]:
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
        text=["<b>☀️ SUN (+X)</b>"],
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
        bucket = grouped.setdefault(
            act,
            {"x": [], "y": [], "z": [], "custom": []},
        )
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

    traces: list[go.Scatter3d] = []
    for act, bucket in grouped.items():
        col = VIZ_ACTIVITY_COLORS.get(act, "#94a3b8")
        traces.append(
            go.Scatter3d(
                x=bucket["x"],
                y=bucket["y"],
                z=bucket["z"],
                mode="lines",
                line={"color": col, "width": 5.5},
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
        )

    return traces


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


def _dynamic_spacecraft_traces_at(
    result: SimulationResult,
    idx: int,
    vec_len_km: float,
    req_km: float,
) -> list[go.Scatter3d]:
    """Build the 3 dynamic traces updated at each scrubbed/animated timestep:
    [0] Spacecraft body marker
    [1] Solar array normal vector (gold)
    [2] Active boresight / target line-of-sight beam (cyan/red/green)
    """
    r_km = result.r_BN_N_m[idx] / 1000.0
    in_ecl = bool(result.in_eclipse[idx])
    is_dead = bool(
        result.summary.first_breach_time_min is not None
        and float(result.time_min[idx]) >= result.summary.first_breach_time_min - 1e-9
    )
    act = display_activity_label(result.activity_series[idx], in_ecl, is_dead=is_dead)
    soc = float(result.battery_soc_pct[idx])
    p_sol = float(result.solar_power_w[idx])
    p_load = float(result.total_load_w[idx])

    act_color = VIZ_ACTIVITY_COLORS.get(act, "#f8fafc")
    rim_color = "#ef4444" if is_dead else ("#64748b" if in_ecl else "#fde047")
    icon = "💀" if is_dead else "🛰️"

    sc_marker = go.Scatter3d(
        x=[float(r_km[0])],
        y=[float(r_km[1])],
        z=[float(r_km[2])],
        mode="markers+text",
        text=[f"<b>  {icon} {act.upper()}  {soc:.1f}%</b>"],
        textposition="top center",
        textfont={"color": "#ffffff", "size": 16},
        marker={
            "size": 13,
            "color": act_color,
            "line": {"color": rim_color, "width": 4.0},
            "symbol": "circle",
        },
        name="Spacecraft",
        hovertemplate=(
            f"<b>{result.spacecraft.name}</b><br>"
            f"t = {result.time_min[idx]:.1f} min | {act}<br>"
            f"State: {'ECLIPSE' if in_ecl else 'SUNLIGHT'}<br>"
            f"Solar: {p_sol:.1f} W | Load: {p_load:.1f} W<br>"
            f"SoC: {soc:.2f}%<extra></extra>"
        ),
    )

    # Solar panel normal arrow
    p_norm = result.panel_normal_N[idx]
    tip_panel = r_km + vec_len_km * p_norm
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

    # Active target LOS beam (during imaging / downlinking) or boresight vector
    tgt_m = result.target_pos_N_m[idx]
    if (not is_dead) and np.all(np.isfinite(tgt_m)):
        tgt_km = tgt_m / 1000.0
        beam_color = "#f87171" if act == "downlinking" else "#38bdf8"
        los_vec = go.Scatter3d(
            x=[float(r_km[0]), float(tgt_km[0])],
            y=[float(r_km[1]), float(tgt_km[1])],
            z=[float(r_km[2]), float(tgt_km[2])],
            mode="lines+markers",
            line={"color": beam_color, "width": 6, "dash": "solid"},
            marker={"size": [2, 8], "color": beam_color},
            name="Target / Downlink Beam",
            hoverinfo="skip",
        )
    else:
        r_hat = r_km / max(1e-6, float(np.linalg.norm(r_km)))
        sub_sat_km = req_km * 1.005 * r_hat
        los_vec = go.Scatter3d(
            x=[float(r_km[0]), float(sub_sat_km[0])],
            y=[float(r_km[1]), float(sub_sat_km[1])],
            z=[float(r_km[2]), float(sub_sat_km[2])],
            mode="lines",
            line={"color": "rgba(148, 163, 184, 0.55)", "width": 3, "dash": "dot"},
            name="Nadir Sub-Sat Line",
            hoverinfo="skip",
        )

    return [sc_marker, panel_vec, los_vec]


def _hud_annotation_at(result: SimulationResult, idx: int) -> dict:
    """High-contrast live telemetry HUD pinned to the top-right corner of the 3D scene."""
    t_min = float(result.time_min[idx])
    orb = float(result.orbit_number[idx]) + 1.0
    in_ecl = bool(result.in_eclipse[idx])
    is_dead = bool(
        result.summary.first_breach_time_min is not None
        and t_min >= result.summary.first_breach_time_min - 1e-9
    )
    state_str = "🌑 ECLIPSE" if in_ecl else "☀️ SUNLIGHT"
    if is_dead:
        state_str = f"{state_str} | 💀 DEAD"
    act_str = display_activity_label(result.activity_series[idx], in_ecl, is_dead=is_dead).upper()
    tilt = float(result.panel_sun_angle_deg[idx])
    cos_f = float(result.cosine_factor[idx])
    sol = float(result.solar_power_w[idx])
    load = float(result.total_load_w[idx])
    soc = float(result.battery_soc_pct[idx])
    wh = float(result.battery_energy_wh[idx])

    hud_text = (
        f"<b>Time:</b> {t_min:.1f} min (Orbit {orb:.2f}) | <b>{state_str}</b><br>"
        f"<b>Activity:</b> {act_str} | <b>Sun Tilt:</b> {tilt:.1f}° (cos={cos_f:.2f})<br>"
        f"<b>Solar:</b> +{sol:.0f} W | <b>Load:</b> -{load:.0f} W | <b>SoC:</b> {soc:.2f}% ({wh:.1f} Wh)"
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


def build_3d_orbit_visualizer(
    result: SimulationResult,
    step_idx: int = 0,
    animate: bool = False,
    max_anim_frames: int = 110,
) -> go.Figure:
    """Create the Stage 3 interactive 3D Earth, shadow cylinder, orbit, and pointing scene."""
    req_km = astroConstants.REQ_EARTH
    r_orb_km = req_km + result.altitude_km
    r_view_km = max(9600.0, r_orb_km * 1.42)
    vec_len_km = max(1800.0, r_orb_km * 0.28)

    n_total = len(result.time_sec)
    clamped_idx = max(0, min(n_total - 1, int(step_idx)))

    static_traces: list[go.BaseTraceType] = []
    static_traces.extend(_earth_sphere_traces(req_km))
    static_traces.append(_shadow_cylinder_trace(req_km, shadow_len_km=r_view_km * 0.98))
    static_traces.extend(_sun_rays_traces(r_view_km, req_km))
    static_traces.extend(_orbit_activity_traces(result))
    static_traces.extend(_ground_target_pins_trace(result))

    dyn_start_idx = len(static_traces)
    dyn_traces = _dynamic_spacecraft_traces_at(result, clamped_idx, vec_len_km, req_km)

    fig = go.Figure(data=[*static_traces, *dyn_traces])

    updatemenus = None
    sliders = None
    if animate and n_total > 2:
        stride = max(1, n_total // max_anim_frames)
        frame_indices = list(range(0, n_total, stride))
        if frame_indices[-1] != n_total - 1:
            frame_indices.append(n_total - 1)
        if clamped_idx not in frame_indices:
            frame_indices.append(clamped_idx)
            frame_indices.sort()

        active_frame_pos = frame_indices.index(clamped_idx)
        frames: list[go.Frame] = []
        slider_steps = []
        dyn_indices = [dyn_start_idx, dyn_start_idx + 1, dyn_start_idx + 2]

        for f_idx in frame_indices:
            f_name = f"step_{f_idx}"
            f_traces = _dynamic_spacecraft_traces_at(result, f_idx, vec_len_km, req_km)
            frames.append(
                go.Frame(
                    data=f_traces,
                    traces=dyn_indices,
                    name=f_name,
                    layout={"annotations": [_hud_annotation_at(result, f_idx)]},
                )
            )
            slider_steps.append(
                {
                    "args": [
                        [f_name],
                        {
                            "frame": {"duration": 65, "redraw": True},
                            "mode": "immediate",
                            "transition": {"duration": 0},
                        },
                    ],
                    "label": f"{result.time_min[f_idx]:.1f}m",
                    "method": "animate",
                }
            )

        fig.frames = frames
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
                        "label": "▶ Play Orbit",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {"duration": 65, "redraw": True},
                                "fromcurrent": True,
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                    {
                        "label": "⏸ Pause",
                        "method": "animate",
                        "args": [
                            [None],
                            {
                                "frame": {"duration": 0, "redraw": False},
                                "mode": "immediate",
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                ],
            }
        ]
        sliders = [
            {
                "active": active_frame_pos,
                "x": 0.19,
                "y": 0.02,
                "len": 0.78,
                "pad": {"b": 8, "t": 15},
                "currentvalue": {
                    "prefix": "Mission Time: ",
                    "visible": True,
                    "font": {"color": "#f8fafc", "size": 15},
                },
                "font": {"color": "#cbd5e1", "size": 13},
                "steps": slider_steps,
            }
        ]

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


def build_2d_ground_track_figure(result: SimulationResult, step_idx: int = 0) -> go.Figure:
    """Create a 2-panel companion visual: (Left) X-Y Sun/Eclipse Plane, (Right) Lat/Lon Ground Track."""
    req_km = astroConstants.REQ_EARTH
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

    # --- Left: Top-Down X-Y Sun/Shadow Diagram ---
    r_lim = max(9000.0, (req_km + result.altitude_km) * 1.32)
    # Shadow corridor x < 0, |y| <= req_km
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

    colors_pts = [VIZ_ACTIVITY_COLORS.get(a, "#64748b") for a in display_activity_series(result)]
    bg_idx = _decimate_segment_indices(0, n_total, max(1, n_total // 450))
    bg_colors = [colors_pts[int(i)] for i in bg_idx]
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

    # --- Right: Sub-Satellite Ground Track (Lon vs Lat) ---
    r_norm = np.linalg.norm(r_km, axis=1)
    lat_deg = np.degrees(np.arcsin(np.clip(r_km[:, 2] / np.maximum(1e-6, r_norm), -1.0, 1.0)))
    lon_deg = np.degrees(np.arctan2(r_km[:, 1], r_km[:, 0]))

    # Night hemisphere on inertial map is |lon| > 90 deg
    for x0_n, x1_n in [(-180.0, -90.0), (90.0, 180.0)]:
        fig.add_vrect(
            x0=x0_n,
            x1=x1_n,
            fillcolor="rgba(100, 116, 139, 0.18)",
            line_width=0,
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

    fig.update_layout(
        height=400,
        uirevision="ground_track_2d",
        font={"size": 13},
        margin={"l": 50, "r": 30, "t": 45, "b": 45},
        template="plotly_white",
    )
    return fig


def build_realtime_visualizer_html(
    result: SimulationResult,
    *,
    max_points: int = 1200,
    include_plotlyjs: bool = True,
) -> str:
    """Build a self-contained HTML/JS real-time player using Plotly.restyle + requestAnimationFrame."""
    req_km = astroConstants.REQ_EARTH
    r_orb_km = req_km + result.altitude_km
    vec_len_km = max(1800.0, r_orb_km * 0.28)

    fig_3d = build_3d_orbit_visualizer(result, step_idx=0, animate=False)
    fig_3d.update_layout(annotations=[], height=700, margin={"l": 0, "r": 0, "t": 16, "b": 10})
    if len(fig_3d.data) >= 3:
        init_ecl = bool(result.in_eclipse[0]) if len(result.in_eclipse) > 0 else False
        init_dead = bool(
            result.summary.first_breach_time_min is not None
            and len(result.time_min) > 0
            and float(result.time_min[0]) >= result.summary.first_breach_time_min - 1e-9
        )
        init_act = (
            display_activity_label(str(result.activity_series[0]), init_ecl, is_dead=init_dead)
            if len(result.activity_series) > 0
            else "charging"
        )
        init_icon = "💀" if init_dead else "🛰️"
        fig_3d.data[-3].text = [f"<b>  {init_icon} {init_act.upper()}</b>"]

    fig_2d = build_2d_ground_track_figure(result, step_idx=0)
    fig_2d.update_layout(height=360)

    n3 = len(fig_3d.data)
    dyn3d = [n3 - 3, n3 - 2, n3 - 1]
    dyn2d = [2, 4]

    n_total = len(result.time_sec)
    if n_total <= 0:
        indices = [0]
    elif n_total <= max_points:
        indices = list(range(n_total))
    else:
        indices = np.linspace(0, n_total - 1, max_points, dtype=int).tolist()
        if indices[-1] != n_total - 1:
            indices.append(n_total - 1)

    dead_mask = dead_mask_for_result(result)
    frames_payload: list[dict[str, object]] = []
    for idx in indices:
        r_km = result.r_BN_N_m[idx] / 1000.0
        in_ecl = bool(result.in_eclipse[idx])
        is_dead = bool(dead_mask[idx])
        act = display_activity_label(str(result.activity_series[idx]), in_ecl, is_dead=is_dead)
        soc = float(result.battery_soc_pct[idx])
        p_sol = float(result.solar_power_w[idx])
        p_load = float(result.total_load_w[idx])

        p_norm = result.panel_normal_N[idx]
        tip_panel = r_km + vec_len_km * p_norm

        tgt_m = result.target_pos_N_m[idx]
        if (not is_dead) and np.all(np.isfinite(tgt_m)):
            beam_end = tgt_m / 1000.0
            beam_target = 1
            beam_color = "#f87171" if act == "downlinking" else "#38bdf8"
        else:
            r_hat = r_km / max(1e-6, float(np.linalg.norm(r_km)))
            beam_end = req_km * 1.005 * r_hat
            beam_target = 0
            beam_color = "rgba(148, 163, 184, 0.55)"

        r_norm = max(1e-6, float(np.linalg.norm(r_km)))
        lat_deg = math.degrees(math.asin(max(-1.0, min(1.0, float(r_km[2]) / r_norm))))
        lon_deg = math.degrees(math.atan2(float(r_km[1]), float(r_km[0])))

        frames_payload.append(
            {
                "t": round(float(result.time_min[idx]), 2),
                "orb": round(float(result.orbit_number[idx]) + 1.0, 2),
                "ecl": 1 if in_ecl else 0,
                "dead": 1 if is_dead else 0,
                "act": act,
                "col": VIZ_ACTIVITY_COLORS.get(act, "#f8fafc"),
                "rim": "#ef4444" if is_dead else ("#64748b" if in_ecl else "#fde047"),
                "tilt": round(float(result.panel_sun_angle_deg[idx]), 1),
                "cos": round(float(result.cosine_factor[idx]), 2),
                "sol": round(p_sol, 0),
                "load": round(p_load, 0),
                "soc": round(soc, 2),
                "wh": round(float(result.battery_energy_wh[idx]), 1),
                "r": [round(float(r_km[0]), 2), round(float(r_km[1]), 2), round(float(r_km[2]), 2)],
                "p": [
                    round(float(tip_panel[0]), 2),
                    round(float(tip_panel[1]), 2),
                    round(float(tip_panel[2]), 2),
                ],
                "b": [
                    round(float(beam_end[0]), 2),
                    round(float(beam_end[1]), 2),
                    round(float(beam_end[2]), 2),
                ],
                "bt": beam_target,
                "bc": beam_color,
                "lon": round(lon_deg, 2),
                "lat": round(lat_deg, 2),
            }
        )

    meta_payload = {
        "minSocLimit": float(result.summary.min_soc_limit_pct),
        "scName": str(result.spacecraft.name),
        "maxTimeMin": round(float(result.time_min[-1]) if n_total > 0 else 1.0, 2),
        "dyn3d": dyn3d,
        "dyn2d": dyn2d,
    }

    plotly_script_tag = (
        f"<script>{_get_plotlyjs_bundle()}</script>"
        if include_plotlyjs
        else ""
    )

    fig3d_json = _safe_json_for_script(fig_3d.to_plotly_json())
    fig2d_json = _safe_json_for_script(fig_2d.to_plotly_json())
    frames_json = _safe_json_for_script(frames_payload)
    meta_json = _safe_json_for_script(meta_payload)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{html.escape(result.spacecraft.name)} — 3D Orbit &amp; Attitude Visualizer</title>
{plotly_script_tag}
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 0;
    background: #060b19;
    color: #f8fafc;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  .viz-shell {{
    background: #060b19;
    border: 1px solid #1e293b;
    border-radius: 12px;
    padding: 14px;
  }}
  .controls {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    background: #0f172a;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 10px 14px;
    margin-bottom: 12px;
  }}
  button.ctrl-btn {{
    border: 1px solid #38bdf8;
    background: #0284c7;
    color: #ffffff;
    font-size: 14px;
    font-weight: 600;
    padding: 7px 14px;
    border-radius: 7px;
    cursor: pointer;
    white-space: nowrap;
  }}
  button.ctrl-btn.secondary {{
    border-color: #475569;
    background: #1e293b;
    color: #e2e8f0;
  }}
  button.ctrl-btn:hover {{ filter: brightness(1.1); }}
  select.ctrl-select {{
    background: #1e293b;
    color: #f8fafc;
    border: 1px solid #475569;
    border-radius: 7px;
    padding: 7px 10px;
    font-size: 14px;
  }}
  input.scrubber {{
    flex: 1 1 260px;
    accent-color: #38bdf8;
    cursor: pointer;
    height: 8px;
  }}
  .time-readout {{
    font-family: Consolas, monospace;
    font-size: 14px;
    color: #cbd5e1;
    white-space: nowrap;
  }}
  .hud-grid {{
    display: grid;
    grid-template-columns: repeat(6, minmax(120px, 1fr));
    gap: 10px;
    margin-bottom: 12px;
  }}
  @media (max-width: 900px) {{
    .hud-grid {{ grid-template-columns: repeat(3, minmax(120px, 1fr)); }}
  }}
  .hud-card {{
    background: #0f172a;
    border: 1px solid #334155;
    border-radius: 9px;
    padding: 9px 12px;
  }}
  .hud-label {{
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #94a3b8;
    margin-bottom: 4px;
  }}
  .hud-val {{
    font-size: 17px;
    font-weight: 700;
    color: #f8fafc;
    font-family: Consolas, monospace;
  }}
  .hud-sub {{
    font-size: 13px;
    color: #cbd5e1;
    margin-top: 2px;
  }}
  .plot-wrap {{
    border: 1px solid #1e293b;
    border-radius: 10px;
    overflow: hidden;
    margin-bottom: 12px;
  }}
</style>
</head>
<body>
<div class="viz-shell">
  <div class="controls">
    <button id="btnPlay" class="ctrl-btn" type="button">▶ Play</button>
    <button id="btnReset" class="ctrl-btn secondary" type="button">⏮ Reset</button>
    <select id="selSpeed" class="ctrl-select" aria-label="Playback Speed">
      <option value="3">3 min/s</option>
      <option value="6" selected>6 min/s</option>
      <option value="15">15 min/s</option>
      <option value="30">30 min/s</option>
    </select>
    <input id="scrubber" class="scrubber" type="range" min="0" max="0" step="1" value="0" />
    <span id="timeCounter" class="time-readout">t = 0.0 / 0.0 min</span>
  </div>

  <div class="hud-grid">
    <div class="hud-card">
      <div class="hud-label">Time / Orbit</div>
      <div id="hudTime" class="hud-val">-</div>
      <div id="hudOrb" class="hud-sub">-</div>
    </div>
    <div class="hud-card">
      <div class="hud-label">Illumination</div>
      <div id="hudEcl" class="hud-val">-</div>
      <div id="hudEclSub" class="hud-sub">Earth Shadow Check</div>
    </div>
    <div class="hud-card">
      <div class="hud-label">Activity</div>
      <div id="hudAct" class="hud-val">-</div>
      <div id="hudActSub" class="hud-sub">Active Mode</div>
    </div>
    <div class="hud-card">
      <div class="hud-label">Array Sun-Tilt</div>
      <div id="hudTilt" class="hud-val">-</div>
      <div id="hudCos" class="hud-sub">-</div>
    </div>
    <div class="hud-card">
      <div class="hud-label">Power Balance</div>
      <div id="hudPower" class="hud-val">-</div>
      <div id="hudNet" class="hud-sub">-</div>
    </div>
    <div class="hud-card">
      <div class="hud-label">Battery SoC</div>
      <div id="hudSoc" class="hud-val">-</div>
      <div id="hudWh" class="hud-sub">-</div>
    </div>
  </div>

  <div class="plot-wrap"><div id="plot3d"></div></div>
  <div class="plot-wrap" style="background:#ffffff;"><div id="plot2d"></div></div>
</div>

<script>
(function() {{
  const FIG3D = {fig3d_json};
  const FIG2D = {fig2d_json};
  const FRAMES = {frames_json};
  const META = {meta_json};

  const btnPlay = document.getElementById("btnPlay");
  const btnReset = document.getElementById("btnReset");
  const selSpeed = document.getElementById("selSpeed");
  const scrubber = document.getElementById("scrubber");
  const timeCounter = document.getElementById("timeCounter");

  const hudTime = document.getElementById("hudTime");
  const hudOrb = document.getElementById("hudOrb");
  const hudEcl = document.getElementById("hudEcl");
  const hudAct = document.getElementById("hudAct");
  const hudActSub = document.getElementById("hudActSub");
  const hudTilt = document.getElementById("hudTilt");
  const hudCos = document.getElementById("hudCos");
  const hudPower = document.getElementById("hudPower");
  const hudNet = document.getElementById("hudNet");
  const hudSoc = document.getElementById("hudSoc");
  const hudWh = document.getElementById("hudWh");

  scrubber.max = String(Math.max(0, FRAMES.length - 1));

  let currentIdx = 0;
  let simTimeMin = FRAMES.length > 0 ? FRAMES[0].t : 0.0;
  let playing = false;
  let lastTs = null;
  let last2dTs = -1e9;
  let lastStyleKey = "";
  let inFlight = false;
  let rafId = null;

  function updateHud(f) {{
    timeCounter.textContent = "t = " + f.t.toFixed(1) + " / " + META.maxTimeMin.toFixed(1) + " min";
    hudTime.textContent = f.t.toFixed(1) + " min";
    hudOrb.textContent = "Orbit #" + f.orb.toFixed(2);
    hudEcl.textContent = f.ecl ? "🌑 ECLIPSE" : "☀️ SUNLIGHT";
    hudEcl.style.color = f.ecl ? "#94a3b8" : "#fde047";
    hudAct.textContent = f.act.toUpperCase();
    hudAct.style.color = f.dead ? "#f87171" : f.col;
    hudActSub.textContent = f.dead ? "Survival Limit Breached!" : "Active Mode";
    hudTilt.textContent = f.tilt.toFixed(1) + "°";
    hudCos.textContent = "cos = " + f.cos.toFixed(2);
    hudPower.textContent = "+" + f.sol.toFixed(0) + "W / -" + f.load.toFixed(0) + "W";
    const net = f.sol - f.load;
    hudNet.textContent = "Net " + (net >= 0 ? "+" : "") + net.toFixed(0) + " W";
    hudSoc.textContent = f.soc.toFixed(2) + "%";
    hudSoc.style.color = f.soc < META.minSocLimit ? "#f87171" : "#4ade80";
    hudWh.textContent = f.wh.toFixed(1) + " Wh";
  }}

  function lerp(a, b, alpha) {{
    return a + (b - a) * alpha;
  }}

  function lerpVec3(v0, v1, alpha) {{
    return [lerp(v0[0], v1[0], alpha), lerp(v0[1], v1[1], alpha), lerp(v0[2], v1[2], alpha)];
  }}

  function findIndexForTime(targetMin) {{
    let lo = 0;
    let hi = FRAMES.length - 1;
    while (lo < hi) {{
      const mid = (lo + hi) >> 1;
      if (FRAMES[mid].t < targetMin) lo = mid + 1;
      else hi = mid;
    }}
    return lo;
  }}

  function sampleFrameAtTime(targetMin) {{
    if (FRAMES.length === 0) return null;
    const hiIdx = findIndexForTime(targetMin);
    const loIdx = Math.max(0, hiIdx - 1);
    const f0 = FRAMES[loIdx];
    const f1 = FRAMES[hiIdx];
    const span = f1.t - f0.t;
    const alpha = span > 1e-6 ? Math.max(0.0, Math.min(1.0, (targetMin - f0.t) / span)) : 0.0;
    const base = alpha >= 0.5 ? f1 : f0;
    const sameBeam = f0.bt === f1.bt;
    const wrapLon = Math.abs(f1.lon - f0.lon) >= 180.0;

    return {{
      idx: alpha >= 0.5 ? hiIdx : loIdx,
      sample: {{
        t: lerp(f0.t, f1.t, alpha),
        orb: lerp(f0.orb, f1.orb, alpha),
        ecl: base.ecl,
        dead: base.dead,
        act: base.act,
        col: base.col,
        rim: base.rim,
        tilt: base.tilt,
        cos: base.cos,
        sol: base.sol,
        load: base.load,
        soc: lerp(f0.soc, f1.soc, alpha),
        wh: lerp(f0.wh, f1.wh, alpha),
        r: lerpVec3(f0.r, f1.r, alpha),
        p: lerpVec3(f0.p, f1.p, alpha),
        b: sameBeam ? lerpVec3(f0.b, f1.b, alpha) : base.b,
        bt: base.bt,
        bc: base.bc,
        lon: wrapLon ? base.lon : lerp(f0.lon, f1.lon, alpha),
        lat: lerp(f0.lat, f1.lat, alpha)
      }}
    }};
  }}

  function applySample(f, idx, force2d, nowTs) {{
    if (!f) return Promise.resolve();
    currentIdx = idx;
    scrubber.value = String(idx);
    updateHud(f);

    const iMarker = META.dyn3d[0];
    const iBeam = META.dyn3d[2];
    const styleKey = f.act + "|" + f.dead + "|" + f.ecl + "|" + f.bt + "|" + f.bc;

    const jobs = [
      Plotly.restyle("plot3d", {{
        x: [[f.r[0]], [f.r[0], f.p[0]], [f.r[0], f.b[0]]],
        y: [[f.r[1]], [f.r[1], f.p[1]], [f.r[1], f.b[1]]],
        z: [[f.r[2]], [f.r[2], f.p[2]], [f.r[2], f.b[2]]]
      }}, META.dyn3d)
    ];

    if (styleKey !== lastStyleKey) {{
      lastStyleKey = styleKey;
      jobs.push(
        Plotly.restyle("plot3d", {{
          text: [["<b>  " + (f.dead ? "💀 " : "🛰️ ") + f.act.toUpperCase() + "</b>"]],
          "marker.color": [f.col],
          "marker.line.color": [f.rim]
        }}, [iMarker]),
        Plotly.restyle("plot3d", {{
          mode: [f.bt ? "lines+markers" : "lines"],
          "line.color": [f.bc],
          "line.width": [f.bt ? 6 : 3],
          "line.dash": [f.bt ? "solid" : "dot"],
          "marker.color": [f.bc]
        }}, [iBeam])
      );
    }}

    const tsNow = typeof nowTs === "number" ? nowTs : performance.now();
    if (force2d || (tsNow - last2dTs >= 90.0)) {{
      last2dTs = tsNow;
      jobs.push(
        Plotly.restyle("plot2d", {{
          x: [[f.r[0]], [f.lon]],
          y: [[f.r[1]], [f.lat]]
        }}, META.dyn2d)
      );
    }}

    return Promise.all(jobs);
  }}

  function applyFrame(idx, force2d) {{
    if (FRAMES.length === 0) return Promise.resolve();
    const clamped = Math.max(0, Math.min(FRAMES.length - 1, idx));
    return applySample(FRAMES[clamped], clamped, force2d !== false, performance.now());
  }}

  function loop(ts) {{
    if (!playing) return;
    if (lastTs === null) lastTs = ts;
    const dtSec = Math.min(0.25, Math.max(0.0, (ts - lastTs) / 1000.0));
    lastTs = ts;

    const speed = parseFloat(selSpeed.value) || 6.0;
    simTimeMin += dtSec * speed;
    if (simTimeMin > META.maxTimeMin) {{
      simTimeMin = 0.0;
    }}

    if (!inFlight) {{
      const sampled = sampleFrameAtTime(simTimeMin);
      if (sampled) {{
        inFlight = true;
        applySample(sampled.sample, sampled.idx, false, ts).finally(function() {{
          inFlight = false;
        }});
      }}
    }}
    rafId = window.requestAnimationFrame(loop);
  }}

  function setPlaying(state) {{
    playing = state;
    btnPlay.textContent = playing ? "⏸ Pause" : "▶ Play";
    lastTs = null;
    if (playing) {{
      if (rafId !== null) window.cancelAnimationFrame(rafId);
      rafId = window.requestAnimationFrame(loop);
    }} else if (rafId !== null) {{
      window.cancelAnimationFrame(rafId);
      rafId = null;
      applySample((sampleFrameAtTime(simTimeMin) || {{ sample: FRAMES[currentIdx] }}).sample, currentIdx, true, performance.now());
    }}
  }}

  btnPlay.addEventListener("click", function() {{
    setPlaying(!playing);
  }});

  btnReset.addEventListener("click", function() {{
    setPlaying(false);
    simTimeMin = 0.0;
    applyFrame(0, true);
  }});

  scrubber.addEventListener("input", function() {{
    setPlaying(false);
    const idx = parseInt(scrubber.value, 10) || 0;
    if (FRAMES[idx]) simTimeMin = FRAMES[idx].t;
    if (!inFlight) {{
      inFlight = true;
      applyFrame(idx, true).finally(function() {{ inFlight = false; }});
    }}
  }});

  const plotConfig = {{ responsive: true, displaylogo: false }};
  Promise.all([
    Plotly.newPlot("plot3d", FIG3D.data, FIG3D.layout, plotConfig),
    Plotly.newPlot("plot2d", FIG2D.data, FIG2D.layout, plotConfig)
  ]).then(function() {{
    applyFrame(0, true);
  }});
}})();
</script>
</body>
</html>
"""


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
