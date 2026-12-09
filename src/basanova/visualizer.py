"""Public facade for interactive 3D Earth, 2D ground-track, and real-time orbit visualizers."""

from __future__ import annotations

from ._viz_2d import build_2d_ground_track_figure
from ._viz_3d import build_3d_orbit_visualizer
from ._viz_player import build_realtime_visualizer_html, save_3d_visualizer_html
from .telemetry_utils import ACTIVITY_COLORS as VIZ_ACTIVITY_COLORS

__all__ = [
    "VIZ_ACTIVITY_COLORS",
    "build_2d_ground_track_figure",
    "build_3d_orbit_visualizer",
    "build_realtime_visualizer_html",
    "save_3d_visualizer_html",
]
