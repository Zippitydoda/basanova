"""Shared pytest fixtures, synthetic telemetry builder, and directory-based test markers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from basanova.models import OrbitSpec, ScenarioConfig, SpacecraftConfig, load_scenario, load_spacecraft
from basanova.simulation import SimulationResult, SimulationSummary

ROOT_DIR = Path(__file__).resolve().parent.parent
SPACECRAFT_YAML = ROOT_DIR / "configs" / "spacecraft.yaml"
SCENARIOS_DIR = ROOT_DIR / "configs" / "scenarios"


@dataclass(frozen=True)
class _StubSummaryMeta:
    spacecraft_name: str
    healthy: bool
    power_positive: bool
    breach_min: float | None
    num_orbits: float


def _build_stub_summary(
    meta: _StubSummaryMeta,
    t_arr: np.ndarray,
    ecl_arr: np.ndarray,
    solar: np.ndarray,
    total_load: np.ndarray,
) -> SimulationSummary:
    n = len(t_arr)
    dt_hr = np.diff(t_arr) / 3600.0 if n > 1 else np.array([])
    consumed_wh = float(np.sum(total_load[1:] * dt_hr)) if n > 1 else 0.0
    generated_wh = float(np.sum(solar[1:] * dt_hr)) if n > 1 else 0.0
    return SimulationSummary(
        spacecraft_name=meta.spacecraft_name,
        scenario_name="Synthetic",
        altitude_km=500.0,
        orbital_period_min=94.6,
        num_orbits=meta.num_orbits,
        solar_mode="cosine_3d",
        sunlight_fraction=float(np.mean(~ecl_arr)) if n else 1.0,
        eclipse_duration_min_per_orbit=35.0,
        initial_soc_pct=80.0,
        final_soc_pct=85.0 if meta.healthy else 22.0,
        net_soc_change_pct=5.0 if meta.healthy else -58.0,
        min_soc_pct=75.0 if meta.healthy else 22.0,
        min_soc_time_min=meta.breach_min or 0.0,
        max_soc_pct=90.0,
        min_soc_limit_pct=30.0,
        limit_broken=not meta.healthy or meta.breach_min is not None,
        first_breach_time_min=meta.breach_min,
        depleted_zero=False,
        total_energy_generated_wh=generated_wh,
        total_energy_consumed_wh=consumed_wh,
        net_energy_generated_minus_load_wh=generated_wh - consumed_wh,
        peak_solar_power_w=float(np.max(solar)) if n else 0.0,
        avg_solar_power_w=float(np.mean(solar)) if n else 0.0,
        peak_load_power_w=float(np.max(total_load)) if n else 0.0,
        avg_load_power_w=float(np.mean(total_load)) if n else 0.0,
        power_positive=meta.power_positive,
        healthy=meta.healthy and meta.breach_min is None,
    )


@pytest.fixture(scope="session")
def project_root() -> Path:
    """Return the repository root path for locating configs and entry points."""
    return ROOT_DIR


@pytest.fixture(scope="session")
def spacecraft_yaml() -> Path:
    """Return the path to the default spacecraft YAML definition."""
    return SPACECRAFT_YAML


@pytest.fixture(scope="session")
def scenarios_dir() -> Path:
    """Return the directory containing starter mission scenario YAML files."""
    return SCENARIOS_DIR


@pytest.fixture(scope="session")
def spacecraft_cfg() -> SpacecraftConfig:
    """Load and cache the baseline spacecraft configuration once per test session."""
    return load_spacecraft(SPACECRAFT_YAML)


@pytest.fixture(scope="session")
def load_preset() -> Callable[[str], ScenarioConfig]:
    """Return a helper function that loads a starter scenario YAML by preset name."""

    def _loader(name: str) -> ScenarioConfig:
        filename = name if name.endswith(".yaml") else f"{name}.yaml"
        return load_scenario(SCENARIOS_DIR / filename)

    return _loader


@pytest.fixture(scope="session")
def make_stub_result() -> Callable[..., SimulationResult]:
    """Return a factory building lightweight synthetic SimulationResult objects without running Basilisk."""
    base_sc = load_spacecraft(SPACECRAFT_YAML)

    def _build(**kwargs: object) -> SimulationResult:
        raw_t = kwargs.get("time_sec")
        t_arr = np.array([0.0, 60.0]) if raw_t is None else np.asarray(raw_t, dtype=float)
        n = len(t_arr)
        raw_acts = kwargs.get("activities")
        act_list = ["charging"] * n if raw_acts is None else [str(a) for a in raw_acts]  # type: ignore[attr-defined]
        raw_ecl = kwargs.get("in_eclipse")
        ecl_arr = np.zeros(n, dtype=bool) if raw_ecl is None else np.asarray(raw_ecl, dtype=bool)
        raw_comps = kwargs.get("component_power_w")
        comp_map: dict[str, np.ndarray] = (
            {"flight_computer": np.full(n, 50.0)}
            if raw_comps is None
            else {str(k): np.asarray(v, dtype=float) for k, v in raw_comps.items()}  # type: ignore[attr-defined]
        )
        total_load = np.sum(list(comp_map.values()), axis=0) if comp_map else np.zeros(n)
        solar = np.where(ecl_arr, 0.0, 200.0)
        raw_breach = kwargs.get("breach_min")
        num_orbits = float(kwargs.get("num_orbits", 1.0))  # type: ignore[arg-type]
        meta = _StubSummaryMeta(
            spacecraft_name=base_sc.name,
            healthy=bool(kwargs.get("healthy", True)),
            power_positive=bool(kwargs.get("power_positive", True)),
            breach_min=float(raw_breach) if raw_breach is not None else None,  # type: ignore[arg-type]
            num_orbits=num_orbits,
        )
        return SimulationResult(
            spacecraft=base_sc,
            scenario=ScenarioConfig(name="Synthetic", description="", orbit=OrbitSpec(num_orbits=num_orbits)),
            orbital_period_sec=5676.0,
            altitude_km=500.0,
            solar_mode="cosine_3d",
            time_sec=t_arr,
            time_min=t_arr / 60.0,
            orbit_number=t_arr / 5676.0,
            r_BN_N_m=np.zeros((n, 3)),
            sigma_BN=np.zeros((n, 3)),
            panel_normal_N=np.zeros((n, 3)),
            boresight_N=np.zeros((n, 3)),
            target_pos_N_m=np.full((n, 3), np.nan),
            sun_hat_N=np.array([1.0, 0.0, 0.0]),
            shadow_factor=np.where(ecl_arr, 0.0, 1.0),
            in_eclipse=ecl_arr,
            panel_sun_angle_deg=np.zeros(n),
            cosine_factor=np.ones(n),
            solar_power_w=solar,
            total_load_w=total_load,
            net_power_w=solar - total_load,
            battery_energy_wh=np.full(n, 400.0),
            battery_soc_pct=np.full(n, 80.0),
            component_power_w=comp_map,
            activity_series=act_list,
            resolved_events=[],
            summary=_build_stub_summary(meta, t_arr, ecl_arr, solar, total_load),
        )

    return _build


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Automatically tag tests with unit / physics / integration markers by directory."""
    for item in items:
        parts = Path(str(item.fspath)).parts
        for tier in ("unit", "physics", "integration"):
            if tier in parts:
                # Enables `pytest -m "not integration"` without manual per-test decorators
                item.add_marker(getattr(pytest.mark, tier))
                break
