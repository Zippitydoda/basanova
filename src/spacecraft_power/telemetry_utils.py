"""Shared telemetry palettes, span/segment helpers, and safe CSV export utilities."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .simulation import SimulationResult

ACTIVITY_COLORS: dict[str, str] = {
    "charging": "#22c55e",
    "eclipse standby": "#94a3b8",
    "dead (low battery)": "#991b1b",
    "warmup": "#86efac",
    "slew_slow": "#fdba74",
    "slew_fast": "#fb923c",
    "imaging": "#2563eb",
    "processing": "#9333ea",
    "downlinking": "#dc2626",
}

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

_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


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


def display_activity_label(activity: str, in_eclipse: bool, is_dead: bool = False) -> str:
    """Return user-facing activity label accounting for breach state and eclipse standby."""
    if is_dead or activity == "dead (low battery)":
        return "dead (low battery)"
    if in_eclipse and activity == "charging":
        return "eclipse standby"
    return activity


def display_activity_series(result: SimulationResult) -> list[str]:
    """Return per-timestep user-facing activity labels accounting for eclipse and breach state."""
    dead_mask = dead_mask_for_result(result)
    return [
        display_activity_label(activity, bool(in_eclipse), bool(is_dead))
        for activity, in_eclipse, is_dead in zip(result.activity_series, result.in_eclipse, dead_mask)
    ]


def sanitize_csv_cell(value: object) -> object:
    """Neutralize spreadsheet formula triggers (CWE-1236) on string cells only."""
    if isinstance(value, str) and value.startswith(_CSV_FORMULA_PREFIXES):
        return f"'{value}"
    return value


def result_to_dataframe(
    result: SimulationResult,
    *,
    sanitize_strings: bool = True,
) -> pd.DataFrame:
    """Build the canonical telemetry DataFrame from a SimulationResult."""
    activities = (
        [sanitize_csv_cell(activity) for activity in result.activity_series]
        if sanitize_strings
        else list(result.activity_series)
    )
    columns: dict[str, object] = {
        "time_sec": result.time_sec,
        "time_min": result.time_min,
        "orbit_number": result.orbit_number,
        "activity": activities,
        "in_eclipse": result.in_eclipse.astype(int),
        "shadow_factor": result.shadow_factor,
        "panel_sun_angle_deg": result.panel_sun_angle_deg,
        "cosine_factor": result.cosine_factor,
        "solar_power_w": result.solar_power_w,
        "total_load_w": result.total_load_w,
        "net_power_w": result.net_power_w,
        "battery_energy_wh": result.battery_energy_wh,
        "battery_soc_pct": result.battery_soc_pct,
    }
    for component_name, watts in result.component_power_w.items():
        columns[f"load_{component_name}_w"] = watts
    return pd.DataFrame(columns)


def result_to_csv_bytes(result: SimulationResult) -> bytes:
    """Serialize simulation telemetry to UTF-8 CSV bytes with formula sanitization."""
    df = result_to_dataframe(result, sanitize_strings=True)
    return df.to_csv(index=False).encode("utf-8")


def export_timeseries_csv(result: SimulationResult, csv_path: str | Path) -> Path:
    """Write simulation telemetry to a CSV file with formula sanitization."""
    output_path = Path(csv_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = result_to_dataframe(result, sanitize_strings=True)
    df.to_csv(output_path, index=False, encoding="utf-8")
    return output_path
