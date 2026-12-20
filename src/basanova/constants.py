"""Shared physical constants, orbital parameter math, and schedule interval helpers.

Reference frame conventions:
  - Inertial frame ``N`` is Earth-centered with fixed Sun along ``+X`` and ``+Z`` north.
  - Units are explicit in constant suffixes (``_KM``, ``_M``, ``_M3_S2``, ``_W_M2``).
"""

from __future__ import annotations

import math
from typing import Protocol

REQ_EARTH_KM = 6378.1366
REQ_EARTH_M = REQ_EARTH_KM * 1000.0
MU_EARTH_M3_S2 = 3.98600436e14
AU_M = 149597870.693 * 1000.0
SOLAR_FLUX_EARTH_W_M2 = 1361.0
ECLIPSE_SHADOW_THRESHOLD = 0.5


class EventIntervalSpec(Protocol):
    """Minimal scheduled-event interface needed to expand orbit-relative time windows."""

    @property
    def orbit(self) -> str | int | list[int]:
        """Orbit selector ('all', 'absolute', 1-based int, or list of 1-based ints)."""

    @property
    def start_sec(self) -> float:
        """Start offset in seconds within each selected orbit (or absolute mission time)."""

    @property
    def end_sec(self) -> float:
        """End offset in seconds within each selected orbit (or absolute mission time)."""


def compute_orbit_parameters(
    altitude_km: float,
    start_at: str = "dawn",
    initial_true_anomaly_deg: float = 0.0,
    inclination_deg: float = 0.0,
    raan_deg: float = 0.0,
) -> tuple[float, float, float, float, float]:
    """Return ``(mu_m3_s2, req_m, r_orbit_m, orbital_period_sec, f0_rad)`` for a circular orbit."""
    orbit_radius_m = REQ_EARTH_M + altitude_km * 1e3
    period_sec = 2.0 * math.pi * math.sqrt((orbit_radius_m**3) / MU_EARTH_M3_S2)

    # Project the +X Sun direction into the orbit's perifocal (p, q) plane to find subsolar noon
    # (f_noon) and compare against the cylindrical Earth shadow limit sqrt(1 - (R_E / r)^2).
    sun_perifocal_p = math.cos(math.radians(raan_deg))
    sun_perifocal_q = -math.sin(math.radians(raan_deg)) * math.cos(math.radians(inclination_deg))
    cos_beta = math.hypot(sun_perifocal_p, sun_perifocal_q)
    f_noon = math.atan2(sun_perifocal_q, sun_perifocal_p) if cos_beta > 1e-12 else 0.0
    cos_eclipse_limit = math.sqrt(max(0.0, 1.0 - min(1.0, REQ_EARTH_M / orbit_radius_m) ** 2))

    if start_at == "dawn":
        if cos_beta > cos_eclipse_limit + 1e-12:
            # Start exactly at shadow exit so sunlight charging precedes eclipse discharge.
            eclipse_half_angle_rad = math.acos(min(1.0, cos_eclipse_limit / cos_beta))
            f0_rad = f_noon - (math.pi - eclipse_half_angle_rad)
        else:
            # Orbit clears Earth's shadow cylinder completely (e.g. dawn-dusk SSO)
            f0_rad = f_noon - 0.5 * math.pi
    elif start_at == "noon":
        f0_rad = f_noon
    else:
        f0_rad = math.radians(initial_true_anomaly_deg)
    return MU_EARTH_M3_S2, REQ_EARTH_M, orbit_radius_m, period_sec, f0_rad


def iter_event_intervals(
    event: EventIntervalSpec,
    period_sec: float,
    total_duration_sec: float,
    max_orbits: int,
) -> list[tuple[float, float]]:
    """Expand a scheduled event's orbit selector into clamped ``(t_start, t_end)`` windows."""
    if event.orbit == "absolute":
        orbit_indices = [0]
        use_offset = False
    elif event.orbit == "all":
        orbit_indices = list(range(max_orbits))
        use_offset = True
    elif isinstance(event.orbit, int) and not isinstance(event.orbit, bool):
        if event.orbit <= 0:
            raise ValueError(
                f"Invalid orbit selector {event.orbit!r}; orbit numbers must be >= 1"
            )
        orbit_indices = [event.orbit - 1]
        use_offset = True
    elif isinstance(event.orbit, list):
        if not event.orbit:
            raise ValueError("Invalid orbit selector []; orbit list cannot be empty")
        orbit_indices = []
        for orbit_num in event.orbit:
            if isinstance(orbit_num, bool) or not isinstance(orbit_num, int) or orbit_num <= 0:
                raise ValueError(
                    f"Invalid orbit selector {event.orbit!r}; orbit numbers must be positive integers >= 1"
                )
            orbit_indices.append(orbit_num - 1)
        use_offset = True
    else:
        raise ValueError(
            f"Invalid orbit selector {event.orbit!r}; expected 'all', 'absolute', int, or list[int]"
        )

    intervals: list[tuple[float, float]] = []
    for orbit_idx in orbit_indices:
        offset_sec = orbit_idx * period_sec if use_offset else 0.0
        t_start = offset_sec + event.start_sec
        if t_start >= total_duration_sec:
            continue
        t_end = min(offset_sec + event.end_sec, total_duration_sec)
        if t_end > t_start:
            intervals.append((t_start, t_end))
    return intervals
