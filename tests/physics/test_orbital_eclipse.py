"""Physics tests for orbital mechanics conservation, 3D inclination/RAAN, and Earth eclipse geometry."""

from __future__ import annotations

from collections.abc import Callable
import math

import numpy as np
from Basilisk.architecture import astroConstants

from spacecraft_power.kinematics import circular_position_N
from spacecraft_power.models import ScenarioConfig, SpacecraftConfig
from spacecraft_power.simulation import compute_orbit_parameters, run_simulation


def test_higher_altitude_reduces_eclipse_fraction(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify higher circular altitudes increase sunlit fraction in line with arcsin(R_E / r) / pi."""
    basic_cfg = load_preset("basic")
    altitudes = [350.0, 500.0, 1000.0, 2000.0]
    sun_fractions = []
    req_km = astroConstants.REQ_EARTH

    for alt in altitudes:
        res = run_simulation(spacecraft_cfg, basic_cfg, altitude_km=alt)
        sun_fractions.append(res.summary.sunlight_fraction)
        # Small <0.3% offset accounts for Basilisk's 3D conical penumbra vs idealized cylinder
        expected_cyl_sun = 1.0 - math.asin(req_km / (req_km + alt)) / math.pi
        assert abs(res.summary.sunlight_fraction - expected_cyl_sun) < 0.003

    assert sun_fractions == sorted(sun_fractions)
    assert sun_fractions[-1] - sun_fractions[0] > 0.12


def test_compute_orbit_parameters_3d_inclined_and_raan() -> None:
    """Verify start_at='noon' and 'dawn' true anomalies for 3D inclined and dawn-dusk SSO planes."""
    _, req, r_orb, _, f0_dawn = compute_orbit_parameters(
        500.0, start_at="dawn", inclination_deg=51.6, raan_deg=45.0
    )
    _, _, _, _, f0_noon = compute_orbit_parameters(
        500.0, start_at="noon", inclination_deg=51.6, raan_deg=45.0
    )
    r_noon = circular_position_N(r_orb, math.radians(51.6), f0_noon, raan_rad=math.radians(45.0))
    # Noon must sit on the sunward (+X) side and maximize the X projection over the orbit
    assert r_noon[0] > 0.0
    samples_x = [
        circular_position_N(r_orb, math.radians(51.6), th, raan_rad=math.radians(45.0))[0]
        for th in np.linspace(0.0, 2.0 * math.pi, 360)
    ]
    assert r_noon[0] >= max(samples_x) - 10.0

    # Dawn must lie on the Earth shadow cylinder boundary (x <= 0, sqrt(y^2 + z^2) == R_E)
    r_dawn = circular_position_N(r_orb, math.radians(51.6), f0_dawn, raan_rad=math.radians(45.0))
    assert r_dawn[0] <= 1e-6
    perp_dist = math.hypot(r_dawn[1], r_dawn[2])
    assert abs(perp_dist - req) < 1.0

    # Dawn-dusk SSO (no eclipse) starts on the morning terminator plane x == 0
    _, _, _, _, f0_sso = compute_orbit_parameters(
        500.0, start_at="dawn", inclination_deg=97.4, raan_deg=90.0
    )
    r_sso = circular_position_N(r_orb, math.radians(97.4), f0_sso, raan_rad=math.radians(90.0))
    assert abs(r_sso[0]) < 1.0


def test_dawn_dusk_sso_eliminates_eclipse(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify a dawn-dusk sun-synchronous orbit (i=97.4 deg, RAAN=90 deg) receives 100% sunlight."""
    basic = load_preset("basic")

    res_eq = run_simulation(spacecraft_cfg, basic, altitude_km=500.0, inclination_deg=0.0, raan_deg=0.0)
    res_sso = run_simulation(spacecraft_cfg, basic, altitude_km=500.0, inclination_deg=97.4, raan_deg=90.0)

    assert 0.60 < res_eq.summary.sunlight_fraction < 0.65
    assert res_sso.summary.sunlight_fraction > 0.999
    assert res_sso.summary.eclipse_duration_min_per_orbit < 0.05


def test_circular_orbit_radius_period_and_inclination_conservation(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify Basilisk two-body propagation conserves orbital radius, period, and inclination."""
    basic = load_preset("basic")
    res = run_simulation(spacecraft_cfg, basic, altitude_km=500.0, inclination_deg=51.6, num_orbits=2.0)

    expected_r_m = (astroConstants.REQ_EARTH + 500.0) * 1000.0
    radii_m = np.linalg.norm(res.r_BN_N_m, axis=1)
    assert np.max(np.abs(radii_m - expected_r_m)) < 1.0

    # Inclination excursion stays bounded to +/-51.6 deg
    lat_deg = np.degrees(np.arcsin(res.r_BN_N_m[:, 2] / radii_m))
    assert abs(float(np.max(lat_deg)) - 51.6) < 0.5
    assert abs(float(np.min(lat_deg)) + 51.6) < 0.5

    # Interpolated position after exactly 1 Keplerian period returns to the initial position
    r_after_one_orbit = np.array(
        [np.interp(res.orbital_period_sec, res.time_sec, res.r_BN_N_m[:, k]) for k in range(3)]
    )
    assert float(np.linalg.norm(r_after_one_orbit - res.r_BN_N_m[0])) < 100.0
