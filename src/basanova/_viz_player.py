"""Real-time HTML5 Canvas animation payload serializer."""

from __future__ import annotations

from collections.abc import Sequence
import html
import json
import math
from typing import TypedDict

import numpy as np

from ._visualizer_template import RealtimeHtmlContext, render_realtime_html
from .constants import REQ_EARTH_KM
from .results import SimulationResult
from .telemetry_utils import (
    activity_color,
    collect_surface_target_points_km,
    dead_mask_for_result,
    decimate_segment_indices,
    display_activity_label,
    display_activity_series,
)


class OrbitSegmentPayload(TypedDict):
    """Per-orbit contiguous activity polyline segment for 3D scene rendering."""

    orb: int
    act: str
    col: str
    pts: list[list[float]]


class Track2dPoint(TypedDict):
    """Named-field subsampled 2D ground-track and ecliptic-plane point."""

    x: float
    y: float
    lon: float
    lat: float
    col: str
    orb: int


class RealtimeFramePayload(TypedDict):
    """Compact telemetry and attitude frame sent to the Canvas browser player."""

    t: float
    orb: float
    ecl: int
    dead: int
    act: str
    col: str
    rim: str
    tilt: float
    cos: float
    sol: float
    load: float
    soc: float
    wh: float
    r: list[float]
    p: list[float]
    b: list[float]
    bt: int
    bc: str
    lon: float
    lat: float


class ScenePayload(TypedDict):
    """Static orbital scene geometry, ground tracks, and surface target pins."""

    reqKm: float
    rViewKm: float
    orbitSegments: list[OrbitSegmentPayload]
    legend: list[list[str]]
    track2d: list[Track2dPoint]
    imagingPins: list[list[float]]
    stationPins: list[list[float]]


class MetaPayload(TypedDict):
    """Player metadata and mission limits for the Canvas runtime."""

    minSocLimit: float
    scName: str
    maxTimeMin: float
    maxOrbit: int
    renderer: str


def _json_default(obj: object) -> object:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _safe_json_for_script(obj: object) -> str:
    raw = json.dumps(obj, default=_json_default, separators=(",", ":"), allow_nan=False)
    return (
        raw.replace("</", "<\\/")
        .replace("<!--", "<\\!--")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _orbit_indices(result: SimulationResult) -> tuple[np.ndarray, int]:
    if len(result.orbit_number) == 0:
        return np.empty(0, dtype=int), 1
    max_orbit = max(1, int(math.ceil(float(result.orbit_number[-1]) - 1e-9)))
    orb_arr = np.clip(np.floor(result.orbit_number + 1e-9).astype(int) + 1, 1, max_orbit)
    return orb_arr, max_orbit


def _iter_orbit_activity_segments(
    orbit_indices: np.ndarray,
    activities: Sequence[str],
) -> list[tuple[int, int, int, str]]:
    n = min(len(orbit_indices), len(activities))
    if n == 0:
        return []

    orb_list = orbit_indices.tolist()
    segments: list[tuple[int, int, int, str]] = []
    seg_start = 0
    for idx in range(1, n + 1):
        at_end = idx == n
        if (
            at_end
            or orb_list[idx] != orb_list[seg_start]
            or activities[idx] != activities[seg_start]
        ):
            segments.append((seg_start, idx, int(orb_list[seg_start]), activities[seg_start]))
            seg_start = idx
    return segments


def _build_orbit_segments_payload(
    r_km: np.ndarray,
    activities: list[str],
    orb_indices: np.ndarray,
    max_orbit: int,
) -> tuple[list[OrbitSegmentPayload], list[list[str]]]:
    n_total = len(r_km)
    if n_total < 2:
        return [], []

    stride = max(1, (n_total // max(1, max_orbit)) // 180)
    segments: list[OrbitSegmentPayload] = []
    legend_seen: dict[str, str] = {}
    for seg_start, seg_end, orb_num, act in _iter_orbit_activity_segments(orb_indices, activities):
        idx_arr = decimate_segment_indices(seg_start, min(seg_end + 1, n_total), stride)
        if len(idx_arr) < 2:
            continue
        color = activity_color(act)
        legend_seen.setdefault(act, color)
        segments.append(
            {
                "orb": int(orb_num),
                "act": act,
                "col": color,
                "pts": [
                    [round(float(r_km[i, 0]), 1), round(float(r_km[i, 1]), 1), round(float(r_km[i, 2]), 1)]
                    for i in idx_arr
                ],
            }
        )
    return segments, [[act, col] for act, col in legend_seen.items()]


def _build_track2d_payload(
    r_km: np.ndarray,
    activities: list[str],
    orb_indices: np.ndarray,
) -> list[Track2dPoint]:
    n_total = len(r_km)
    if n_total == 0:
        return []

    idx_arr = decimate_segment_indices(0, n_total, max(1, n_total // 420))
    pts = r_km[idx_arr]
    norms = np.maximum(1e-6, np.linalg.norm(pts, axis=1))
    lons = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
    lats = np.degrees(np.arcsin(np.clip(pts[:, 2] / norms, -1.0, 1.0)))
    return [
        {
            "x": round(float(pts[k, 0]), 1),
            "y": round(float(pts[k, 1]), 1),
            "lon": round(float(lons[k]), 1),
            "lat": round(float(lats[k]), 1),
            "col": activity_color(activities[int(idx)]),
            "orb": int(orb_indices[int(idx)]),
        }
        for k, idx in enumerate(idx_arr)
    ]


def _build_surface_pins_payload(result: SimulationResult) -> tuple[list[list[float]], list[list[float]]]:
    imaging_pts, station_pts = collect_surface_target_points_km(result)

    def _serialize(pts: list[np.ndarray]) -> list[list[float]]:
        return [
            [round(float(p[0] * 1.008), 1), round(float(p[1] * 1.008), 1), round(float(p[2] * 1.008), 1)]
            for p in pts
        ]

    return _serialize(imaging_pts), _serialize(station_pts)


def _resolve_active_boresight(
    result: SimulationResult,
    idx: int,
    event_cursor: list[int] | None = None,
) -> str:
    """Determine the active boresight name at frame index ``idx`` from resolved events or templates."""
    t_sec = float(result.time_sec[idx])
    events = result.resolved_events
    n_ev = len(events)
    active_boresight: str | None = None
    if event_cursor is not None:
        cursor = event_cursor[0]
        while cursor < n_ev and events[cursor].end_sec + 1e-6 <= t_sec:
            cursor += 1
        event_cursor[0] = cursor
        for pos in range(cursor, n_ev):
            event = events[pos]
            if event.start_sec - 1e-6 > t_sec:
                break
            if event.start_sec - 1e-6 <= t_sec < event.end_sec + 1e-6:
                active_boresight = event.boresight
    else:
        for event in events:
            if event.start_sec - 1e-6 > t_sec:
                break
            if event.start_sec - 1e-6 <= t_sec < event.end_sec + 1e-6:
                active_boresight = event.boresight
    if active_boresight is not None:
        return active_boresight
    raw_act = str(result.activity_series[idx])
    template = result.scenario.activities.get(raw_act) or result.spacecraft.activities.get(raw_act)
    return template.boresight if template is not None else "panel"


def _build_realtime_frame_entry(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    result: SimulationResult,
    idx: int,
    is_dead: bool,
    vec_len_km: float,
    req_km: float,
    event_cursor: list[int] | None = None,
) -> RealtimeFramePayload:
    r_km = result.r_BN_N_m[idx] / 1000.0
    in_ecl = bool(result.in_eclipse[idx])
    act = display_activity_label(
        str(result.activity_series[idx]),
        in_ecl,
        is_dead=is_dead,
        default_activity=result.scenario.default_activity,
    )
    tip_panel = r_km + vec_len_km * result.panel_normal_N[idx]

    tgt_m = result.target_pos_N_m[idx]
    r_norm = max(1e-6, float(np.linalg.norm(r_km)))
    if (not is_dead) and np.all(np.isfinite(tgt_m)):
        beam_end = tgt_m / 1000.0
        beam_target = 1
        beam_color = "#f87171" if _resolve_active_boresight(result, idx, event_cursor) == "antenna" else "#38bdf8"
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
        "col": activity_color(act),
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
) -> list[RealtimeFramePayload]:
    dead_mask = dead_mask_for_result(result)
    event_cursor = [0]
    return [
        _build_realtime_frame_entry(result, idx, bool(dead_mask[idx]), vec_len_km, req_km, event_cursor)
        for idx in indices
    ]


def _sample_frame_indices(n_total: int, max_points: int) -> list[int]:
    if n_total <= 0:
        return [0]
    if n_total <= max_points:
        return list(range(n_total))
    indices = np.linspace(0, n_total - 1, max_points, dtype=int).tolist()
    if indices[-1] != n_total - 1:
        indices.append(n_total - 1)
    return list(indices)


def build_realtime_visualizer_html(
    result: SimulationResult,
    *,
    max_points: int = 600,
) -> str:
    """Build a lightweight self-contained HTML5 Canvas 3D/2D real-time orbit player."""
    r_km = result.r_BN_N_m / 1000.0
    activities = display_activity_series(result)
    orb_indices, max_orbit = _orbit_indices(result)
    orbit_segments, legend = _build_orbit_segments_payload(r_km, activities, orb_indices, max_orbit)
    imaging_pins, station_pins = _build_surface_pins_payload(result)
    scene_payload: ScenePayload = {
        "reqKm": round(REQ_EARTH_KM, 3),
        "rViewKm": round(max(9600.0, (REQ_EARTH_KM + result.altitude_km) * 1.42), 1),
        "orbitSegments": orbit_segments,
        "legend": legend,
        "track2d": _build_track2d_payload(r_km, activities, orb_indices),
        "imagingPins": imaging_pins,
        "stationPins": station_pins,
    }
    n_total = len(result.time_sec)
    meta_payload: MetaPayload = {
        "minSocLimit": float(result.summary.min_soc_limit_pct),
        "scName": str(result.spacecraft.name),
        "maxTimeMin": round(float(result.time_min[-1]) if n_total > 0 else 1.0, 2),
        "maxOrbit": int(max_orbit),
        "renderer": "canvas2d",
    }
    frames = _build_realtime_frames_payload(
        result,
        _sample_frame_indices(n_total, max_points),
        max(1800.0, (REQ_EARTH_KM + result.altitude_km) * 0.28),
        REQ_EARTH_KM,
    )
    return render_realtime_html(
        RealtimeHtmlContext(
            escaped_title=html.escape(result.spacecraft.name),
            scene_json=_safe_json_for_script(scene_payload),
            frames_json=_safe_json_for_script(frames),
            meta_json=_safe_json_for_script(meta_payload),
        )
    )
