"""Public facade for the real-time HTML5 Canvas 3D/2D orbit visualizer."""

from __future__ import annotations

from ._viz_player import build_realtime_visualizer_html
from .telemetry_utils import ACTIVITY_COLORS as VIZ_ACTIVITY_COLORS

__all__ = [
    "VIZ_ACTIVITY_COLORS",
    "build_realtime_visualizer_html",
]
