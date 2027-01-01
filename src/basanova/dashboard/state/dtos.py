"""Immutable configuration DTOs shared across dashboard sections and analysis views."""

from __future__ import annotations

from dataclasses import dataclass

from ...models import OrbitSpec


@dataclass(frozen=True)
class OrbitSettings:
    """Orbit parameters selected in the dashboard."""

    altitude_km: float
    inclination_deg: float
    raan_deg: float
    num_orbits: float

    def to_orbit_spec(
        self,
        *,
        start_at: str = "dawn",
        initial_true_anomaly_deg: float = 0.0,
        time_step_sec: float = 5.0,
    ) -> OrbitSpec:
        """Convert dashboard orbit settings into an immutable OrbitSpec."""
        return OrbitSpec(
            altitude_km=self.altitude_km,
            inclination_deg=self.inclination_deg,
            raan_deg=self.raan_deg,
            num_orbits=self.num_orbits,
            start_at=start_at,
            initial_true_anomaly_deg=initial_true_anomaly_deg,
            time_step_sec=time_step_sec,
        )


@dataclass(frozen=True)
class BusSizingSettings:
    """Solar array and battery sizing parameters selected in the dashboard."""

    max_solar_w: float
    battery_wh: float
    initial_soc: float
    min_soc_limit: float


@dataclass(frozen=True)
class MissionConfig:
    """Grouped dashboard selections for the active simulation."""

    selected_preset: str
    orbit: OrbitSettings
    bus: BusSizingSettings


@dataclass(frozen=True)
class OrbitSummaryInfo:
    """Derived orbital period and sunlight/eclipse durations in minutes."""

    period_min: float
    sun_min: float
    ecl_min: float
