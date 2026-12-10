"""Real-time HTML/JS animation payload serializer and standalone HTML exporter."""

from __future__ import annotations

import html
import json
import math
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import cast

import numpy as np
from plotly.basedatatypes import BaseTraceType
from plotly.offline import get_plotlyjs
from plotly.utils import PlotlyJSONEncoder

from ._viz_2d import build_2d_ground_track_figure
from ._viz_3d import build_3d_orbit_visualizer, is_dead_at
from ._visualizer_template import RealtimeHtmlContext, render_realtime_html
from .constants import REQ_EARTH_KM
from .simulation import SimulationResult
from .telemetry_utils import ACTIVITY_COLORS, dead_mask_for_result, display_activity_label


@lru_cache(maxsize=1)
def _get_plotlyjs_bundle() -> str:
    return get_plotlyjs()


def _safe_json_for_script(obj: object) -> str:
    raw = json.dumps(obj, cls=PlotlyJSONEncoder, separators=(",", ":"))
    return (
        raw.replace("</", "<\\/")
        .replace("<!--", "<\\!--")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _resolve_trace_indices(
    traces: tuple[BaseTraceType, ...],
    selectors: Sequence[set[str]],
    fig_label: str,
) -> list[int]:
    indices: list[int] = []
    for allowed_names in selectors:
        matched = next(
            (idx for idx, tr in enumerate(traces) if getattr(tr, "name", None) in allowed_names),
            None,
        )
        if matched is None:
            names_desc = " / ".join(sorted(allowed_names))
            raise RuntimeError(f"Missing expected dynamic trace '{names_desc}' in {fig_label} figure.")
        indices.append(matched)
    return indices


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

    # Compact JSON keys minimize 1,200-frame payload size for the browser player:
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
    max_points: int = 1200,
    include_plotlyjs: bool = True,
    plotly_script_src: str | None = None,
) -> str:
    """Build a self-contained HTML/JS real-time player using Plotly.restyle + requestAnimationFrame."""
    req_km = REQ_EARTH_KM
    vec_len_km = max(1800.0, (req_km + result.altitude_km) * 0.28)

    fig_3d = build_3d_orbit_visualizer(result, step_idx=0, animate=False)
    fig_3d.update_layout(annotations=[], height=560, margin={"l": 0, "r": 0, "t": 12, "b": 8})
    dyn3d_indices = _resolve_trace_indices(
        cast(tuple[BaseTraceType, ...], fig_3d.data),
        [
            {"Spacecraft"},
            {"Solar Array Normal"},
            {"Target / Downlink Beam", "Nadir Sub-Sat Line"},
        ],
        "3D",
    )
    if len(result.activity_series) > 0:
        init_act = display_activity_label(
            str(result.activity_series[0]),
            bool(result.in_eclipse[0]),
            is_dead=is_dead_at(result, 0),
        )
        fig_3d.update_traces(
            text=[f"<b>  {html.escape(init_act.upper())}</b>"],
            selector={"name": "Spacecraft"},
        )

    fig_2d = build_2d_ground_track_figure(result, step_idx=0)
    fig_2d.update_layout(height=300, margin={"l": 48, "r": 22, "t": 36, "b": 40})
    dyn2d_indices = _resolve_trace_indices(
        cast(tuple[BaseTraceType, ...], fig_2d.data),
        [{"Spacecraft Now"}, {"Sub-Sat Point"}],
        "2D",
    )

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
        "dyn3d": dyn3d_indices,
        "dyn2d": dyn2d_indices,
    }

    if plotly_script_src:
        script_tag = f'<script src="{html.escape(plotly_script_src, quote=True)}"></script>'
    elif include_plotlyjs:
        script_tag = f"<script>{_get_plotlyjs_bundle()}</script>"
    else:
        script_tag = ""

    return render_realtime_html(
        RealtimeHtmlContext(
            escaped_title=html.escape(result.spacecraft.name),
            plotly_script_tag=script_tag,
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
    """Export a standalone interactive HTML file of the 3D orbit visualizer."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if animate and include_plotlyjs is True:
        out.write_text(build_realtime_visualizer_html(result, include_plotlyjs=True), encoding="utf-8")
        return out
    fig = build_3d_orbit_visualizer(result, step_idx=0, animate=animate)
    fig.write_html(str(out), include_plotlyjs=include_plotlyjs)
    return out
