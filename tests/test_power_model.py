"""Automated verification and unit tests for the Basilisk Spacecraft Power Model."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from Basilisk.architecture import astroConstants

from spacecraft_power.cli import main as cli_main
from spacecraft_power.models import load_scenario, load_spacecraft
from spacecraft_power.simulation import run_simulation
from spacecraft_power.verification import verify_constant_load_single_orbit

ROOT = Path(__file__).resolve().parent.parent
SPACECRAFT_YAML = ROOT / "configs" / "spacecraft.yaml"
SCENARIOS_DIR = ROOT / "configs" / "scenarios"


@pytest.fixture(scope="module")
def spacecraft_cfg():
    return load_spacecraft(SPACECRAFT_YAML)


def test_hand_calculation_benchmark(spacecraft_cfg):
    basic_cfg = load_scenario(SCENARIOS_DIR / "basic.yaml")
    bench, res = verify_constant_load_single_orbit(spacecraft_cfg, basic_cfg)
    assert bench.passed
    assert bench.final_soc_diff_pct < 0.05
    assert bench.energy_gen_diff_wh < 0.15
    assert bench.energy_load_diff_wh < 0.05
    assert res.summary.healthy is True
    assert res.summary.power_positive is True


def test_higher_altitude_reduces_eclipse_fraction(spacecraft_cfg):
    basic_cfg = load_scenario(SCENARIOS_DIR / "basic.yaml")
    altitudes = [350.0, 500.0, 1000.0, 2000.0]
    sun_fractions = []
    req_km = astroConstants.REQ_EARTH

    for alt in altitudes:
        res = run_simulation(spacecraft_cfg, basic_cfg, altitude_km=alt)
        sun_fractions.append(res.summary.sunlight_fraction)
        expected_cyl_sun = 1.0 - math.asin(req_km / (req_km + alt)) / math.pi
        assert abs(res.summary.sunlight_fraction - expected_cyl_sun) < 0.003

    # Higher altitude strictly means less of the orbit in shadow (more in sunlight)
    assert sun_fractions == sorted(sun_fractions)
    assert sun_fractions[-1] - sun_fractions[0] > 0.12


def test_solar_modeling_modes_hierarchy(spacecraft_cfg):
    easy_cfg = load_scenario(SCENARIOS_DIR / "easy.yaml")
    res_3d = run_simulation(spacecraft_cfg, easy_cfg, solar_mode="cosine_3d", num_orbits=1.0)
    res_frac = run_simulation(spacecraft_cfg, easy_cfg, solar_mode="fixed_fraction", num_orbits=1.0)
    res_zero = run_simulation(spacecraft_cfg, easy_cfg, solar_mode="zero_off_sun", num_orbits=1.0)

    # Zero off-sun must produce 0 W whenever pointing off-sun (e.g., imaging & downlinking)
    imaging_mask = np.array([act == "imaging" for act in res_zero.activity_series])
    assert np.any(imaging_mask)
    assert np.allclose(res_zero.solar_power_w[imaging_mask], 0.0, atol=1e-6)

    # Fixed fraction during sunlit imaging uses exact template solar_fraction (0.45 * 200 W = 90 W)
    sunlit_imaging = imaging_mask & (~res_frac.in_eclipse)
    assert np.allclose(res_frac.solar_power_w[sunlit_imaging], 90.0, atol=1e-3)

    # Worst-case zero_off_sun generates strictly less energy than partial-power modes
    assert res_zero.summary.total_energy_generated_wh < res_frac.summary.total_energy_generated_wh
    assert res_zero.summary.total_energy_generated_wh < res_3d.summary.total_energy_generated_wh


def test_four_starter_scenarios_outcomes(spacecraft_cfg):
    easy = run_simulation(spacecraft_cfg, load_scenario(SCENARIOS_DIR / "easy.yaml"))
    assert easy.summary.healthy is True
    assert easy.summary.power_positive is True
    assert easy.summary.max_soc_pct >= 99.9
    assert easy.summary.min_soc_pct >= 79.9

    edge = run_simulation(spacecraft_cfg, load_scenario(SCENARIOS_DIR / "on_the_edge.yaml"))
    assert edge.summary.healthy is True
    assert edge.summary.power_positive is True
    assert 30.0 <= edge.summary.min_soc_pct <= 34.0
    net_per_orbit = edge.summary.net_energy_generated_minus_load_wh / edge.summary.num_orbits
    assert 0.0 < net_per_orbit < 4.0

    too_much = run_simulation(spacecraft_cfg, load_scenario(SCENARIOS_DIR / "too_much.yaml"))
    assert too_much.summary.healthy is False
    assert too_much.summary.limit_broken is True
    assert too_much.summary.power_positive is False
    assert too_much.summary.min_soc_pct < 30.0
    assert too_much.summary.first_breach_time_min is not None


def test_cli_generates_plots_and_csv(tmp_path: Path):
    plot_out = tmp_path / "easy_plot.png"
    csv_out = tmp_path / "easy_telemetry.csv"
    rc = cli_main(
        [
            "--spacecraft",
            str(SPACECRAFT_YAML),
            "--scenario",
            str(SCENARIOS_DIR / "easy.yaml"),
            "--orbits",
            "1",
            "--output",
            str(plot_out),
            "--csv",
            str(csv_out),
        ]
    )
    assert rc == 0
    assert plot_out.exists() and plot_out.stat().st_size > 10_000
    assert csv_out.exists() and csv_out.stat().st_size > 1_000

    rc_verify = cli_main(["--spacecraft", str(SPACECRAFT_YAML), "--verify", "--no-plot"])
    assert rc_verify == 0
