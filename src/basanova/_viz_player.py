"""Real-time HTML5 Canvas animation payload serializer and standalone HTML exporter."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path

import numpy as np
from plotly.utils import PlotlyJSONEncoder

from ._viz_3d import build_3d_orbit_visualizer, decimate_segment_indices
from ._visualizer_template import RealtimeHtmlContext, render_realtime_html
from .constants import REQ_EARTH_KM
from .simulation import SimulationResult
from .telemetry_utils import (
    ACTIVITY_COLORS,
    dead_mask_for_result,
    display_activity_series,
    display_activity_label,
    iter_activity_segments,
)


def _safe_json_for_script(obj: object) -> str:
    raw = json.dumps(obj, cls=PlotlyJSONEncoder, separators=(",", ":"))
    return (
        raw.replace("</", "<\\/")
        .replace("<!--", "<\\!--")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _build_orbit_segments_payload(result: SimulationResult) -> tuple[list[dict[str, object]], list[list[str]]]:
    r_km = result.r_BN_N_m / 1000.0
    n_total = len(r_km)
    if n_total < 2:
        return [], []

    stride = max(1, n_total // 550)
    segments: list[dict[str, object]] = []
    legend_seen: dict[str, str] = {}
    for seg_start, seg_end, act in iter_activity_segments(display_activity_series(result)):
        end_i = min(seg_end + 1, n_total)
        idx_arr = decimate_segment_indices(seg_start, end_i, stride)
        if len(idx_arr) < 2:
            continue
        color = ACTIVITY_COLORS.get(act, "#94a3b8")
        legend_seen.setdefault(act, color)
        pts = [
            [round(float(r_km[i, 0]), 1), round(float(r_km[i, 1]), 1), round(float(r_km[i, 2]), 1)]
            for i in idx_arr
        ]
        segments.append({"act": act, "col": color, "pts": pts})
    legend = [[act, col] for act, col in legend_seen.items()]
    return segments, legend


def _build_track2d_payload(result: SimulationResult) -> list[list[object]]:
    r_km = result.r_BN_N_m / 1000.0
    n_total = len(r_km)
    if n_total == 0:
        return []

    idx_arr = decimate_segment_indices(0, n_total, max(1, n_total // 420))
    pts = r_km[idx_arr]
    norms = np.maximum(1e-6, np.linalg.norm(pts, axis=1))
    lons = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
    lats = np.degrees(np.arcsin(np.clip(pts[:, 2] / norms, -1.0, 1.0)))
    activities = display_activity_series(result)
    return [
        [
            round(float(pts[k, 0]), 1),
            round(float(pts[k, 1]), 1),
            round(float(lons[k]), 1),
            round(float(lats[k]), 1),
            ACTIVITY_COLORS.get(activities[int(idx)], "#64748b"),
        ]
        for k, idx in enumerate(idx_arr)
    ]


def _build_surface_pins_payload(result: SimulationResult) -> tuple[list[list[float]], list[list[float]]]:
    imaging_pts: list[np.ndarray] = []
    station_pts: list[np.ndarray] = []
    for event in result.resolved_events:
        if event.target_pos_N is None:
            continue
        point_km = event.target_pos_N / 1000.0
        if event.activity == "downlinking":
            if not any(np.linalg.norm(point_km - existing) < 25.0 for existing in station_pts):
                station_pts.append(point_km)
        elif event.activity == "imaging":
            if not any(np.linalg.norm(point_km - existing) < 25.0 for existing in imaging_pts):
                imaging_pts.append(point_km)

    def _serialize(pts: list[np.ndarray]) -> list[list[float]]:
        return [
            [round(float(p[0] * 1.008), 1), round(float(p[1] * 1.008), 1), round(float(p[2] * 1.008), 1)]
            for p in pts
        ]

    return _serialize(imaging_pts), _serialize(station_pts)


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

    # Compact JSON keys minimize payload size for the Canvas browser player:
    # t=time_min, orb=1-based orbit, ecl=eclipse flag, dead=breach flag, act=activity,
    # col=fill color, rim=border color, tilt=sun tilt deg, cos=cosine factor,
    # sol=solar W, load=bus load W, soc=SoC %, wh=energy Wh,
    # r=position km, p=panel normal tip km, b=beam end km, bt=hits target flag, bc=beam color.
    return {
        "t": round(float(result.time_min[idx]), 2),
        "orb": round(float(result.orbit_number[idx]) + 1.0, 2),
        "ecl": 1 if in_ecl else 0,
        "dead": 1 if is_dead else 0,
        "act": act,
        "col": ACTIVITY_COLORS.get(act, "#f8fafc"),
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
    max_points: int = 600,
    include_plotlyjs: bool = False,  # pylint: disable=unused-argument
    plotly_script_src: str | None = None,  # pylint: disable=unused-argument
) -> str:
    """Build a lightweight self-contained HTML5 Canvas 3D/2D real-time orbit player."""
    req_km = REQ_EARTH_KM
    r_view_km = max(9600.0, (req_km + result.altitude_km) * 1.42)
    vec_len_km = max(1800.0, (req_km + result.altitude_km) * 0.28)

    orbit_segments, legend = _build_orbit_segments_payload(result)
    imaging_pins, station_pins = _build_surface_pins_payload(result)
    scene_payload = {
        "reqKm": round(req_km, 3),
        "rViewKm": round(r_view_km, 1),
        "orbitSegments": orbit_segments,
        "legend": legend,
        "track2d": _build_track2d_payload(result),
        "imagingPins": imaging_pins,
        "stationPins": station_pins,
    }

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
        "renderer": "canvas2d",
    }

    return render_realtime_html(
        RealtimeHtmlContext(
            escaped_title=html.escape(result.spacecraft.name),
            scene_json=_safe_json_for_script(scene_payload),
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
    """Export a standalone interactive HTML file of the 3D orbit visualizer."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if animate and include_plotlyjs is True:
        out.write_text(build_realtime_visualizer_html(result), encoding="utf-8")
        return out
    fig = build_3d_orbit_visualizer(result, step_idx=0, animate=animate)
    fig.write_html(str(out), include_plotlyjs=include_plotlyjs)
    return out
