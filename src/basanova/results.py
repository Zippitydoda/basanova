"""Pure-NumPy simulation configuration overrides, event records, and telemetry results."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import ScenarioConfig, SpacecraftConfig

__all__ = [
    "ResolvedEvent",
    "SimulationOverrides",
    "SimulationResult",
    "SimulationSummary",
]


@dataclass
class ResolvedEvent:  # pylint: disable=too-many-instance-attributes
    """Expanded, time-ordered mission activity window with resolved pointing and power modes."""

    activity: str
    label: str
    start_sec: float
    end_sec: float
    pointing: str
    boresight: str
    off_sun_deg: float
    component_modes: dict[str, str]
    explicit_components: set[str]
    target_pos_N: np.ndarray | None = None
    slew_dcm_from: np.ndarray | None = None
    slew_dcm_to: np.ndarray | None = None
    color: str | None = None


@dataclass(frozen=True)
class SimulationOverrides:
    """Optional runtime overrides applied on top of a loaded ScenarioConfig."""

    altitude_km: float | None = None
    inclination_deg: float | None = None
    raan_deg: float | None = None
    initial_soc_pct: float | None = None
    num_orbits: float | None = None


@dataclass(frozen=True)
class SimulationSummary:  # pylint: disable=too-many-instance-attributes
    """High-level EPS mission KPIs, energy totals, and battery health verdict.

    Crossing below ``min_soc_limit_pct`` latches the mission verdict (``healthy=False``,
    ``limit_broken=True``, ``first_breach_time_min``) and switches visualizer/chart labels to
    ``dead (low battery)``. Basilisk power integration intentionally continues unlatched down
    to the ``0%`` clamp (``depleted_zero``) so energy conservation holds and telemetry reveals
    full post-breach deficit severity (distinguishing a brief dip below the limit from total
    battery exhaustion).
    """

    spacecraft_name: str
    scenario_name: str
    altitude_km: float
    orbital_period_min: float
    num_orbits: float
    sunlight_fraction: float
    eclipse_duration_min_per_orbit: float
    initial_soc_pct: float
    final_soc_pct: float
    net_soc_change_pct: float
    min_soc_pct: float
    min_soc_time_min: float
    max_soc_pct: float
    min_soc_limit_pct: float
    limit_broken: bool
    first_breach_time_min: float | None
    depleted_zero: bool
    total_energy_generated_wh: float
    total_energy_consumed_wh: float
    net_energy_generated_minus_load_wh: float
    peak_solar_power_w: float
    avg_solar_power_w: float
    peak_load_power_w: float
    avg_load_power_w: float
    power_positive: bool
    healthy: bool


@dataclass(frozen=True)
class SimulationResult:  # pylint: disable=too-many-instance-attributes
    """Complete time-series telemetry and mission summary from an orbital EPS run."""

    spacecraft: SpacecraftConfig
    scenario: ScenarioConfig
    orbital_period_sec: float
    altitude_km: float
    time_sec: np.ndarray
    time_min: np.ndarray
    orbit_number: np.ndarray
    r_BN_N_m: np.ndarray
    sigma_BN: np.ndarray
    panel_normal_N: np.ndarray
    boresight_N: np.ndarray
    target_pos_N_m: np.ndarray
    sun_hat_N: np.ndarray
    shadow_factor: np.ndarray
    in_eclipse: np.ndarray
    panel_sun_angle_deg: np.ndarray
    cosine_factor: np.ndarray
    solar_power_w: np.ndarray
    total_load_w: np.ndarray
    net_power_w: np.ndarray
    battery_energy_wh: np.ndarray
    battery_soc_pct: np.ndarray
    component_power_w: dict[str, np.ndarray]
    activity_series: list[str]
    resolved_events: list[ResolvedEvent]
    summary: SimulationSummary
