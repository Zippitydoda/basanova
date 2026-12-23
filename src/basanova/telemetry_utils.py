"""Shared telemetry palettes and span/segment helpers."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Sequence

import numpy as np

if TYPE_CHECKING:
    from .results import SimulationResult

ACTIVITY_COLORS: dict[str, str] = {
    "charging": "#22c55e",
    "standby": "#94a3b8",
    "dead (low battery)": "#991b1b",
    "warmup": "#86efac",
    "slew_slow": "#fdba74",
    "slew_fast": "#fb923c",
    "imaging": "#2563eb",
    "processing": "#9333ea",
    "downlinking": "#dc2626",
}

DYNAMIC_ACTIVITY_PALETTE: tuple[str, ...] = (
    "#0284c7",
    "#059669",
    "#7c3aed",
    "#db2777",
    "#d97706",
    "#0d9488",
    "#4f46e5",
    "#e11d48",
    "#65a30d",
    "#9333ea",
    "#2563eb",
    "#ea580c",
    "#0891b2",
    "#c026d3",
    "#ca8a04",
    "#475569",
)


def activity_color(activity: str) -> str:
    """Return canonical hex color for built-in activities or a deterministic color for custom macros."""
    if activity in ACTIVITY_COLORS:
        return ACTIVITY_COLORS[activity]
    digest = hashlib.sha256(activity.encode("utf-8")).digest()
    return DYNAMIC_ACTIVITY_PALETTE[int.from_bytes(digest[:2], "big") % len(DYNAMIC_ACTIVITY_PALETTE)]

COMPONENT_PALETTE: list[str] = [
    "#264653",
    "#2a9d8f",
    "#e9c46a",
    "#f4a261",
    "#e76f51",
    "#6d597a",
    "#355070",
    "#b56576",
]

COMPARISON_PALETTE: list[str] = [
    "#2563eb",
    "#16a34a",
    "#d97706",
    "#dc2626",
    "#7c3aed",
    "#0891b2",
    "#db2777",
    "#4f46e5",
]


def find_true_spans(x_vals: np.ndarray, mask: np.ndarray) -> list[tuple[float, float]]:
    """Return contiguous (x_start, x_end) intervals where mask is True."""
    spans: list[tuple[float, float]] = []
    if len(x_vals) < 2 or len(mask) == 0:
        return spans

    in_span = False
    x_start = 0.0
    for idx, flag in enumerate(mask):
        if flag and not in_span:
            in_span = True
            x_start = float(x_vals[idx])
        elif not flag and in_span:
            in_span = False
            spans.append((x_start, float(x_vals[idx])))
    if in_span:
        spans.append((x_start, float(x_vals[-1])))
    return spans


def iter_activity_segments(activity_series: Sequence[str]) -> list[tuple[int, int, str]]:
    """Return contiguous (start_idx, end_idx_exclusive, activity_name) segments."""
    n = len(activity_series)
    if n == 0:
        return []

    segments: list[tuple[int, int, str]] = []
    seg_start = 0
    for idx in range(1, n + 1):
        if idx == n or activity_series[idx] != activity_series[seg_start]:
            segments.append((seg_start, idx, activity_series[seg_start]))
            seg_start = idx
    return segments


def dead_mask_for_result(result: SimulationResult) -> np.ndarray:
    """Return boolean mask marking timesteps at or after the first battery survival breach."""
    if result.summary.first_breach_time_min is None:
        return np.zeros(len(result.time_min), dtype=bool)
    return result.time_min >= (result.summary.first_breach_time_min - 1e-9)


def display_activity_label(
    activity: str,
    in_eclipse: bool,
    is_dead: bool = False,
    *,
    default_activity: str = "charging",
) -> str:
    """Return user-facing activity label accounting for breach state and standby."""
    if is_dead or activity == "dead (low battery)":
        return "dead (low battery)"
    if in_eclipse and activity == default_activity:
        return "standby"
    return activity


def display_activity_series(result: SimulationResult) -> list[str]:
    """Return per-timestep user-facing activity labels accounting for eclipse and breach state."""
    dead_mask = dead_mask_for_result(result)
    default_activity = result.scenario.default_activity
    return [
        display_activity_label(
            activity,
            bool(in_eclipse),
            bool(is_dead),
            default_activity=default_activity,
        )
        for activity, in_eclipse, is_dead in zip(result.activity_series, result.in_eclipse, dead_mask)
    ]


def decimate_segment_indices(seg_start: int, end_i: int, stride: int) -> np.ndarray:
    """Return decimated indices in [seg_start, end_i) preserving both endpoints."""
    if end_i <= seg_start:
        return np.empty(0, dtype=int)
    step = max(1, int(stride))
    pts = np.arange(seg_start, end_i, step, dtype=int)
    if pts[-1] != end_i - 1:
        pts = np.append(pts, end_i - 1)
    return pts


def collect_surface_target_points_km(result: SimulationResult) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Collect deduplicated surface target and ground-station coordinates (km) from resolved events."""
    imaging_target_pts: list[np.ndarray] = []
    ground_station_pts: list[np.ndarray] = []

    for event in result.resolved_events:
        if event.target_pos_N is None:
            continue
        point_km = event.target_pos_N / 1000.0
        if event.boresight == "antenna":
            if not any(np.linalg.norm(point_km - existing) < 25.0 for existing in ground_station_pts):
                ground_station_pts.append(point_km)
        elif event.boresight == "camera":
            if not any(np.linalg.norm(point_km - existing) < 25.0 for existing in imaging_target_pts):
                imaging_target_pts.append(point_km)
    return imaging_target_pts, ground_station_pts
