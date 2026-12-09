"""Physics tests for orbital mechanics conservation, 3D inclination/RAAN, and Earth eclipse geometry."""

from __future__ import annotations

from collections.abc import Callable
import math

import numpy as np
from Basilisk.architecture import astroConstants

from basanova.kinematics import circular_position_N
from basanova.models import ScenarioConfig, SpacecraftConfig
from basanova.simulation import compute_orbit_parameters, run_simulation


def test_higher_altitude_reduces_eclipse_fraction(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify higher circular altitudes strictly increase sunlit fraction matching 1 - arcsin(R_E / r) / pi."""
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

    # Higher altitudes must strictly increase sunlit fraction (no flat ties)
    assert all(sun_fractions[i] < sun_fractions[i + 1] for i in range(len(sun_fractions) - 1))
    assert sun_fractions[-1] - sun_fractions[0] > 0.12


def test_compute_orbit_parameters_3d_inclined_raan_and_dawn_direction() -> None:
    """Verify start_at='noon' and 'dawn' (exiting shadow, NOT dusk) on a 3D inclined RAAN plane.

    Explicitly checks forward orbital motion (+df) at dawn so a sign flip to dusk (entering eclipse)
    cannot pass undetected.
    """
    inc_rad = math.radians(51.6)
    raan_rad = math.radians(45.0)
    _, req, r_orb, _, f0_dawn = compute_orbit_parameters(
        500.0, start_at="dawn", inclination_deg=51.6, raan_deg=45.0
    )
    _, _, _, _, f0_noon = compute_orbit_parameters(
        500.0, start_at="noon", inclination_deg=51.6, raan_deg=45.0
    )

    # Noon must sit on the sunward (+X) side and maximize the X projection over the full orbit
    r_noon = circular_position_N(r_orb, inc_rad, f0_noon, raan_rad=raan_rad)
    assert r_noon[0] > 0.0
    samples_x = [
        circular_position_N(r_orb, inc_rad, th, raan_rad=raan_rad)[0]
        for th in np.linspace(0.0, 2.0 * math.pi, 360)
    ]
    assert r_noon[0] >= max(samples_x) - 10.0

    # Dawn must lie on the Earth shadow cylinder boundary (x <= 0, sqrt(y^2 + z^2) == R_E)
    r_dawn = circular_position_N(r_orb, inc_rad, f0_dawn, raan_rad=raan_rad)
    assert r_dawn[0] <= 1e-6
    assert abs(math.hypot(r_dawn[1], r_dawn[2]) - req) < 1.0

    # Advancing +df from dawn MUST exit Earth's shadow (moving sunward +X and outside cylinder R_E),
    # distinguishing true dawn from dusk (which lies on the same cylinder boundary but moves into shadow).
    r_dawn_next = circular_position_N(r_orb, inc_rad, f0_dawn + 0.02, raan_rad=raan_rad)
    assert r_dawn_next[0] > r_dawn[0]
    assert math.hypot(r_dawn_next[1], r_dawn_next[2]) > req


def test_compute_orbit_parameters_sso_terminator_angle_and_polar_plane() -> None:
    """Verify dawn-dusk SSO morning terminator direction, start_at='angle', and polar cos_beta==0 plane."""
    # Dawn-dusk SSO (no eclipse) starts on the morning terminator (x == 0) moving sunward (+X)
    sso_inc = math.radians(97.4)
    sso_raan = math.radians(90.0)
    _, _, r_orb, _, f0_sso = compute_orbit_parameters(
        500.0, start_at="dawn", inclination_deg=97.4, raan_deg=90.0
    )
    r_sso = circular_position_N(r_orb, sso_inc, f0_sso, raan_rad=sso_raan)
    r_sso_next = circular_position_N(r_orb, sso_inc, f0_sso + 0.02, raan_rad=sso_raan)
    assert abs(r_sso[0]) < 1.0
    assert r_sso_next[0] > r_sso[0]

    # Explicit true anomaly ('angle') must convert initial_true_anomaly_deg directly to radians
    _, _, _, _, f0_angle = compute_orbit_parameters(
        500.0, start_at="angle", initial_true_anomaly_deg=135.0
    )
    assert abs(f0_angle - math.radians(135.0)) < 1e-12

    # Pure polar dawn-dusk plane (i=90 deg, RAAN=90 deg -> cos_beta == 0) must stay finite without NaN
    _, _, _, _, f0_polar = compute_orbit_parameters(
        500.0, start_at="noon", inclination_deg=90.0, raan_deg=90.0
    )
    assert math.isfinite(f0_polar) and abs(f0_polar) < 1e-12


def test_dawn_dusk_sso_eliminates_eclipse(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify dawn-dusk SSO (i=97.4 deg, RAAN=90 deg) receives 100% sunlight and dawn starts sunlit."""
    basic = load_preset("basic")

    res_eq = run_simulation(spacecraft_cfg, basic, altitude_km=500.0, inclination_deg=0.0, raan_deg=0.0)
    res_sso = run_simulation(spacecraft_cfg, basic, altitude_km=500.0, inclination_deg=97.4, raan_deg=90.0)

    assert 0.60 < res_eq.summary.sunlight_fraction < 0.65
    # Verify equatorial start_at="dawn" actually enters sunlight immediately after t=0 (not eclipse/dusk)
    assert not bool(res_eq.in_eclipse[5])
    # Eclipse duration summary must match (1 - sunlight_fraction) * orbital_period_min
    expected_ecl_min = (1.0 - res_eq.summary.sunlight_fraction) * res_eq.summary.orbital_period_min
    assert abs(res_eq.summary.eclipse_duration_min_per_orbit - expected_ecl_min) < 1e-6

    assert res_sso.summary.sunlight_fraction > 0.999
    assert res_sso.summary.eclipse_duration_min_per_orbit < 0.05


def test_circular_orbit_radius_period_inclination_and_raan_conservation(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify Basilisk two-body propagation conserves orbital radius, period, inclination, and RAAN."""
    basic = load_preset("basic")
    res = run_simulation(
        spacecraft_cfg,
        basic,
        altitude_km=500.0,
        inclination_deg=51.6,
        raan_deg=45.0,
        num_orbits=2.0,
    )

    expected_r_m = (astroConstants.REQ_EARTH + 500.0) * 1000.0
    radii_m = np.linalg.norm(res.r_BN_N_m, axis=1)
    assert np.max(np.abs(radii_m - expected_r_m)) < 1.0

    # Inclination excursion stays bounded to +/-51.6 deg
    lat_deg = np.degrees(np.arcsin(res.r_BN_N_m[:, 2] / radii_m))
    assert abs(float(np.max(lat_deg)) - 51.6) < 0.5
    assert abs(float(np.min(lat_deg)) + 51.6) < 0.5

    # Orbit plane normal (r x v) must match analytical RAAN=45 deg, i=51.6 deg normal
    h_vec = np.cross(res.r_BN_N_m[0], res.r_BN_N_m[1])
    h_hat = h_vec / float(np.linalg.norm(h_vec))
    inc_r = math.radians(51.6)
    raan_r = math.radians(45.0)
    expected_h = np.array([math.sin(raan_r) * math.sin(inc_r), -math.cos(raan_r) * math.sin(inc_r), math.cos(inc_r)])
    assert np.allclose(h_hat, expected_h, atol=1e-4)

    # Interpolated position after exactly 1 Keplerian period returns closely to the initial position
    r_after_one_orbit = np.array(
        [np.interp(res.orbital_period_sec, res.time_sec, res.r_BN_N_m[:, k]) for k in range(3)]
    )
    assert float(np.linalg.norm(r_after_one_orbit - res.r_BN_N_m[0])) < 25.0
