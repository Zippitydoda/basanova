"""Shared telemetry palettes and span/segment helpers."""

from __future__ import annotations

from bisect import bisect_right
import hashlib
import math
import re
from typing import TYPE_CHECKING, Iterable, Sequence

import numpy as np

if TYPE_CHECKING:
    from .models import ScenarioConfig, SpacecraftConfig
    from .results import ResolvedEvent, SimulationResult

AUTO_COLOR_LABEL = "Auto"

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

EVENT_COLOR_PALETTE: dict[str, str] = {
    "Cyan": "#06b6d4",
    "Magenta": "#ec4899",
    "Teal": "#14b8a6",
    "Fuchsia": "#d946ef",
    "Lime": "#84cc16",
    "Sky": "#38bdf8",
    "Rose": "#f43f5e",
    "Indigo": "#6366f1",
    "Amber": "#f59e0b",
    "Coral": "#fb7185",
    "Violet": "#8b5cf6",
    "Emerald": "#10b981",
    "Green": "#22c55e",
    "Mint": "#86efac",
    "Peach": "#fdba74",
    "Orange": "#fb923c",
    "Purple": "#9333ea",
    "Blue": "#2563eb",
    "Red": "#dc2626",
}

_PALETTE_BY_NAME_LOWER: dict[str, str] = {
    name.lower(): hex_val.lower() for name, hex_val in EVENT_COLOR_PALETTE.items()
}
_PALETTE_BY_HEX_LOWER: dict[str, str] = {
    hex_val.lower(): name for name, hex_val in EVENT_COLOR_PALETTE.items()
}
_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")

_ACTIVITY_COLOR_CANDIDATES: tuple[str, ...] = (
    "#06b6d4",
    "#ec4899",
    "#14b8a6",
    "#d946ef",
    "#84cc16",
    "#38bdf8",
    "#f43f5e",
    "#6366f1",
    "#2dd4bf",
    "#a855f7",
)

_CONTRAST_AVOID_COLORS: tuple[str, ...] = (
    "#fde047",
    "#facc15",
    "#f59e0b",
    "#94a3b8",
    "#64748b",
    "#0f172a",
)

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


def normalize_color_value(raw: str | None) -> str | None:
    """Normalize an optional color name or ``#rrggbb`` hex string; return ``None`` for Auto/blank."""
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError(f"Invalid color {raw!r}; expected a palette name, '#rrggbb' hex string, or 'Auto'")
    text = raw.strip()
    if not text or text.lower() == AUTO_COLOR_LABEL.lower():
        return None
    by_name = _PALETTE_BY_NAME_LOWER.get(text.lower())
    if by_name is not None:
        return by_name
    if _HEX_COLOR_RE.match(text):
        return text.lower()
    raise ValueError(
        f"Invalid color {raw!r}; expected a '#rrggbb' hex string or one of {sorted(EVENT_COLOR_PALETTE)}"
    )


def color_hex_to_label(color: str | None) -> str:
    """Convert an optional hex color (or palette name) to its palette label, hex string, or ``'Auto'``."""
    normalized = normalize_color_value(color)
    if normalized is None:
        return AUTO_COLOR_LABEL
    return _PALETTE_BY_HEX_LOWER.get(normalized, normalized)


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    return (int(hex_color[1:3], 16), int(hex_color[3:5], 16), int(hex_color[5:7], 16))


def _color_distance(c1: tuple[int, int, int], c2: tuple[int, int, int]) -> float:
    rmean = 0.5 * (c1[0] + c2[0])
    dr = c1[0] - c2[0]
    dg = c1[1] - c2[1]
    db = c1[2] - c2[2]
    return math.sqrt(
        (2.0 + rmean / 256.0) * dr * dr
        + 4.0 * dg * dg
        + (2.0 + (255.0 - rmean) / 256.0) * db * db
    )


def pick_contrasting_activity_color(existing_colors: Iterable[str] = ()) -> str:
    """Pick a high-contrast hex color maximizing minimum distance from existing, sun, and dark colors."""
    normalized_existing: set[str] = set()
    for raw_color in existing_colors:
        try:
            norm = normalize_color_value(raw_color)
        except ValueError:
            continue
        if norm is not None:
            normalized_existing.add(norm)

    avoid_hex = normalized_existing | set(ACTIVITY_COLORS.values()) | set(_CONTRAST_AVOID_COLORS)
    avoid_rgbs = [_hex_to_rgb(hex_val) for hex_val in avoid_hex]
    pool = [c for c in _ACTIVITY_COLOR_CANDIDATES if c not in normalized_existing] or list(
        _ACTIVITY_COLOR_CANDIDATES
    )

    best_color = pool[0]
    best_min_dist = -1.0
    for candidate in pool:
        cand_rgb = _hex_to_rgb(candidate)
        min_dist = min(_color_distance(cand_rgb, ref_rgb) for ref_rgb in avoid_rgbs)
        if min_dist > best_min_dist:
            best_min_dist = min_dist
            best_color = candidate
    return best_color


def default_activity_color(
    activity: str,
    spacecraft: SpacecraftConfig | None = None,
    scenario: ScenarioConfig | None = None,
) -> str:
    """Resolve default display hex color for an activity name (scenario -> spacecraft -> built-in -> fallback)."""
    if scenario is not None and activity in scenario.activities:
        scen_color = normalize_color_value(scenario.activities[activity].color)
        if scen_color is not None:
            return scen_color
    if spacecraft is not None and activity in spacecraft.activities:
        sc_color = normalize_color_value(spacecraft.activities[activity].color)
        if sc_color is not None:
            return sc_color
    known = ACTIVITY_COLORS.get(activity)
    if known is not None:
        return known
    digest = hashlib.sha256(activity.encode("utf-8")).digest()
    idx = int.from_bytes(digest[:4], "big") % len(_ACTIVITY_COLOR_CANDIDATES)
    return _ACTIVITY_COLOR_CANDIDATES[idx]


def _active_event_at_time(
    sorted_events: Sequence[ResolvedEvent],
    starts: Sequence[float],
    max_ends: Sequence[float],
    t_sec: float,
) -> ResolvedEvent | None:
    lo = bisect_right(max_ends, t_sec)
    hi = bisect_right(starts, t_sec)
    active: ResolvedEvent | None = None
    for candidate in sorted_events[lo:hi]:
        if candidate.start_sec <= t_sec < candidate.end_sec:
            active = candidate
    return active


def display_color_series(result: SimulationResult) -> list[str]:
    """Return per-timestep hex colors honoring dead breach state, per-event colors, standby, and activity defaults."""
    dead_mask = dead_mask_for_result(result)
    display_activities = display_activity_series(result)
    sorted_events = sorted(result.resolved_events, key=lambda ev: (ev.start_sec, ev.end_sec))
    starts = [ev.start_sec for ev in sorted_events]
    max_ends: list[float] = []
    running_max = -math.inf
    for ev in sorted_events:
        running_max = max(running_max, ev.end_sec)
        max_ends.append(running_max)

    dead_color = ACTIVITY_COLORS["dead (low battery)"]
    standby_color = ACTIVITY_COLORS["standby"]
    colors: list[str] = []
    for t_val, disp_act, is_dead in zip(result.time_sec, display_activities, dead_mask):
        if bool(is_dead):
            colors.append(dead_color)
            continue
        active_ev = _active_event_at_time(sorted_events, starts, max_ends, float(t_val))
        if active_ev is not None and active_ev.color is not None:
            colors.append(active_ev.color)
            continue
        if disp_act == "standby":
            colors.append(standby_color)
            continue
        colors.append(default_activity_color(disp_act, result.spacecraft, result.scenario))
    return colors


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
