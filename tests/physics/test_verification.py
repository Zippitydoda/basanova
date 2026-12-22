"""Physics verification against closed-form analytical orbital power equations."""

from __future__ import annotations

from collections.abc import Callable
import dataclasses

import pytest

from basanova.models import ScenarioConfig, SpacecraftConfig
from basanova.verification import (
    build_constant_load_benchmark_configs,
    format_verification_report,
    verification_summary_rows,
    verify_constant_load_single_orbit,
)


def test_hand_calculation_benchmark_peak_multi_orbit_and_reporting(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify 1-orbit, multi-orbit, and saturated Basilisk runs agree with closed-form equations.

    Checks peak SoC as well as final SoC so dawn-vs-dusk phase errors cannot hide behind identical
    full-orbit net energy balance.
    """
    basic_cfg = load_preset("basic")
    bench, res = verify_constant_load_single_orbit(spacecraft_cfg, basic_cfg)
    assert bench.passed
    assert bench.final_soc_diff_pct < 0.05
    # Peak SoC check verifies sunlit charging occurs BEFORE eclipse discharge (catches dawn/dusk inversion)
    assert bench.peak_soc_diff_pct < 0.05
    assert abs(bench.bsk_peak_soc_pct - bench.hand_peak_soc_pct) < 0.05
    assert bench.energy_gen_diff_wh < 0.15
    assert bench.energy_load_diff_wh < 0.05
    assert res.summary.healthy is True
    assert res.summary.power_positive is True

    # Summary rows and formatted CLI report must include all 4 benchmark metrics and PASS status
    rows = verification_summary_rows(bench)
    assert len(rows) == 4
    report = format_verification_report(bench)
    assert "[PASS]" in report
    assert "Final Battery SoC (%)" in report

    # Tightening tolerance below the penumbra residual must flip passed to False and report [FAIL]
    strict_bench, _ = verify_constant_load_single_orbit(spacecraft_cfg, basic_cfg, soc_tolerance_pct=1e-9)
    assert strict_bench.passed is False
    assert "[FAIL]" in format_verification_report(strict_bench)

    # Energy tolerance must independently fail even when SoC tolerance is loose (catches cancelling errors)
    strict_energy_bench, _ = verify_constant_load_single_orbit(
        spacecraft_cfg,
        basic_cfg,
        soc_tolerance_pct=1.0,
        energy_tolerance_wh=1e-9,
    )
    assert strict_energy_bench.passed is False

    # Multi-orbit saturated run (initial SoC = 95% over 2 orbits) must also match hand clamping
    sat_2orb = dataclasses.replace(
        basic_cfg,
        orbit=dataclasses.replace(basic_cfg.orbit, num_orbits=2.0),
        initial_soc_pct=95.0,
    )
    bench_sat, _ = verify_constant_load_single_orbit(spacecraft_cfg, sat_2orb)
    assert bench_sat.passed
    assert abs(bench_sat.bsk_peak_soc_pct - 100.0) < 0.05
    assert abs(bench_sat.bsk_peak_soc_pct - bench_sat.hand_peak_soc_pct) < 0.05


def test_verification_rejects_all_invalid_benchmark_assumptions(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify every analytical benchmark guard rejects scenarios violating its closed-form assumptions."""
    easy = load_preset("easy")
    basic = load_preset("basic")

    # 1. Scheduled events violate constant-load assumption
    with pytest.raises(ValueError, match="no scheduled events"):
        verify_constant_load_single_orbit(spacecraft_cfg, easy)

    # 2. Non-equatorial inclination violates equatorial shadow geometry formula
    inclined = dataclasses.replace(basic, orbit=dataclasses.replace(basic.orbit, inclination_deg=51.6))
    with pytest.raises(ValueError, match="equatorial"):
        verify_constant_load_single_orbit(spacecraft_cfg, inclined)

    # 3. Nonzero RAAN shifts node geometry relative to sun vector
    nonzero_raan = dataclasses.replace(basic, orbit=dataclasses.replace(basic.orbit, raan_deg=45.0))
    with pytest.raises(ValueError, match="raan_deg"):
        verify_constant_load_single_orbit(spacecraft_cfg, nonzero_raan)

    # 4. Non-dawn start violates sunlight-first charging phase assumption
    noon_start = dataclasses.replace(basic, orbit=dataclasses.replace(basic.orbit, start_at="noon"))
    with pytest.raises(ValueError, match="start_at"):
        verify_constant_load_single_orbit(spacecraft_cfg, noon_start)

    # 5. Fractional orbits cannot be compared to integer-orbit hand loops
    frac_orbits = dataclasses.replace(basic, orbit=dataclasses.replace(basic.orbit, num_orbits=1.5))
    with pytest.raises(ValueError, match="integer number of orbits"):
        verify_constant_load_single_orbit(spacecraft_cfg, frac_orbits)

    # 6. Auto-eclipse heaters make bus load step-change in shadow
    heaters_on = dataclasses.replace(basic, auto_eclipse_heaters=True)
    with pytest.raises(ValueError, match="auto_eclipse_heaters=False"):
        verify_constant_load_single_orbit(spacecraft_cfg, heaters_on)


def test_build_constant_load_benchmark_configs_produces_exact_constant_load(
    spacecraft_cfg: SpacecraftConfig,
) -> None:
    """Verify the extracted benchmark config builder creates valid constant-load equatorial configs."""
    v_sc, v_scen = build_constant_load_benchmark_configs(
        spacecraft_cfg,
        altitude_km=600.0,
        load_w=75.0,
        initial_soc_pct=55.0,
    )
    assert v_scen.orbit.altitude_km == 600.0
    assert v_scen.orbit.inclination_deg == 0.0
    assert v_scen.initial_soc_pct == 55.0
    assert not v_scen.events
    total_load_w = sum(
        v_sc.components[comp_name].power_for_mode(mode_name)
        for comp_name, mode_name in v_scen.default_component_modes.items()
    )
    assert total_load_w == pytest.approx(75.0)


def test_basic_benchmark_matches_independent_textbook_literals(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Compare basic.yaml against hard-coded WGS-84 textbook literals independent of basanova.constants."""
    bench, _ = verify_constant_load_single_orbit(spacecraft_cfg, load_preset("basic"))
    assert bench.orbital_period_min == pytest.approx(94.6163, abs=0.02)
    assert bench.eclipse_duration_min == pytest.approx(35.7538, abs=0.05)
    assert bench.sunlight_duration_min == pytest.approx(58.8625, abs=0.05)
    assert bench.bsk_energy_generated_wh == pytest.approx(196.21, abs=0.25)
    assert bench.bsk_energy_consumed_wh == pytest.approx(78.85, abs=0.10)
    assert bench.bsk_peak_soc_pct == pytest.approx(89.43, abs=0.05)
    assert bench.bsk_final_soc_pct == pytest.approx(83.47, abs=0.05)
