"""Physics tests for solar array cosine loss, component sinks, battery integration, and scenarios."""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
import math

import numpy as np

from spacecraft_power.models import (
    ComponentSpec,
    OrbitSpec,
    ScenarioConfig,
    ScheduledEvent,
    SpacecraftConfig,
)
from spacecraft_power.simulation import find_missing_slew_warnings, run_simulation


def test_solar_modeling_modes_hierarchy(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify zero_off_sun < fixed_fraction and cosine_3d, and exact off-sun power per mode."""
    easy_cfg = load_preset("easy")
    res_3d = run_simulation(spacecraft_cfg, easy_cfg, solar_mode="cosine_3d", num_orbits=1.0)
    res_frac = run_simulation(spacecraft_cfg, easy_cfg, solar_mode="fixed_fraction", num_orbits=1.0)
    res_zero = run_simulation(spacecraft_cfg, easy_cfg, solar_mode="zero_off_sun", num_orbits=1.0)

    # Worst-case zero_off_sun produces strictly 0 W whenever pointing off-sun
    imaging_mask = np.array([act == "imaging" for act in res_zero.activity_series])
    assert np.any(imaging_mask)
    assert np.allclose(res_zero.solar_power_w[imaging_mask], 0.0, atol=1e-6)

    # Fixed fraction during sunlit imaging uses template solar_fraction (0.45 * 200 W = 90 W)
    sunlit_imaging = imaging_mask & (~res_frac.in_eclipse)
    assert np.allclose(res_frac.solar_power_w[sunlit_imaging], 90.0, atol=1e-3)

    assert res_zero.summary.total_energy_generated_wh < res_frac.summary.total_energy_generated_wh
    assert res_zero.summary.total_energy_generated_wh < res_3d.summary.total_energy_generated_wh


def test_cosine_3d_solar_law_at_fixed_angles(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify Basilisk SimpleSolarPanel obeys P = P_max * max(0, cos(theta)) at 0, 60, 90, 120 deg."""
    basic = load_preset("basic")
    angles_deg = (0.0, 60.0, 90.0, 120.0)
    events = [
        ScheduledEvent(
            activity="charging",
            start_sec=idx * 60.0,
            duration_sec=60.0,
            orbit=1,
            pointing="off_sun",
            off_sun_deg=ang,
            label=f"tilt_{int(ang)}",
        )
        for idx, ang in enumerate(angles_deg)
    ]
    # Start at subsolar noon so all 4 minutes are in 100% direct sunlight (shadowFactor > 0.999)
    scen = dataclasses.replace(
        basic,
        orbit=dataclasses.replace(basic.orbit, start_at="noon", num_orbits=0.2, time_step_sec=2.0),
        events=events,
    )
    res = run_simulation(spacecraft_cfg, scen)
    max_w = spacecraft_cfg.solar_array.max_power_w

    for idx, ang in enumerate(angles_deg):
        mid_t = idx * 60.0 + 30.0
        sample_idx = int(np.argmin(np.abs(res.time_sec - mid_t)))
        assert res.shadow_factor[sample_idx] > 0.999
        expected_w = max_w * max(0.0, math.cos(math.radians(ang)))
        assert abs(float(res.solar_power_w[sample_idx]) - expected_w) < 0.5


def test_many_components_above_30_no_priority_inversion(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Guard against Basilisk ModelPriority inversion when >30 component sinks are attached."""
    basic_scen = load_preset("basic")
    # 35 x 2 W sinks would push priorities into negative values if decremented per sink
    many_comps = {
        f"sensor_{i:02d}": ComponentSpec(name=f"sensor_{i:02d}", modes={"on": 2.0}, default_mode="on")
        for i in range(35)
    }
    sc_35 = dataclasses.replace(
        spacecraft_cfg,
        components=many_comps,
        activities={"charging": spacecraft_cfg.activities["charging"]},
    )
    scen_35 = dataclasses.replace(basic_scen, default_component_modes={}, events=[])
    res = run_simulation(sc_35, scen_35)
    assert np.allclose(res.total_load_w, 70.0, atol=1e-6)
    expected_load_wh = 70.0 * (res.time_sec[-1] / 3600.0)
    assert abs(res.summary.total_energy_consumed_wh - expected_load_wh) < 0.05


def test_auto_eclipse_heaters_switch_in_shadow(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify eclipse heaters draw 0 W in sunlight and 10 W in shadow only when auto_eclipse_heaters=True."""
    easy = load_preset("easy")
    quiet_auto = dataclasses.replace(
        easy,
        orbit=dataclasses.replace(easy.orbit, num_orbits=1.0),
        auto_eclipse_heaters=True,
        events=[],
    )
    res_auto = run_simulation(spacecraft_cfg, quiet_auto)

    full_sun = res_auto.shadow_factor > 0.999
    full_ecl = res_auto.shadow_factor < 0.001
    assert np.any(full_sun) and np.any(full_ecl)
    assert np.allclose(res_auto.component_power_w["heaters"][full_sun], 0.0, atol=1e-6)
    assert np.allclose(res_auto.component_power_w["heaters"][full_ecl], 10.0, atol=1e-6)

    quiet_off = dataclasses.replace(quiet_auto, auto_eclipse_heaters=False)
    res_off = run_simulation(spacecraft_cfg, quiet_off)
    assert np.allclose(res_off.component_power_w["heaters"], 0.0, atol=1e-6)


def test_battery_clamping_and_stepwise_energy_conservation(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify stepwise energy conservation and strict [0%, 100%] SoC clamping in SimpleBattery."""
    basic = load_preset("basic")
    res_unclamped = run_simulation(spacecraft_cfg, basic)
    dt_hr = np.diff(res_unclamped.time_sec) / 3600.0
    step_d_wh = np.diff(res_unclamped.battery_energy_wh)
    # Compare each timestep's stored energy delta against trapezoidal net-power integration
    expected_step_wh = 0.5 * (res_unclamped.net_power_w[:-1] + res_unclamped.net_power_w[1:]) * dt_hr
    assert np.max(np.abs(step_d_wh - expected_step_wh)) < 0.05

    # Upper clamping at 100% under net surplus
    res_full = run_simulation(spacecraft_cfg, basic, initial_soc_pct=99.0)
    assert float(np.max(res_full.battery_soc_pct)) <= 100.0 + 1e-6
    assert res_full.summary.max_soc_pct >= 99.95

    # Lower clamping at 0% under sustained deficit
    drain_scen = ScenarioConfig(
        name="Drain Clamp Check",
        description="",
        orbit=OrbitSpec(altitude_km=500.0, num_orbits=1.0, time_step_sec=5.0),
        initial_soc_pct=5.0,
        auto_eclipse_heaters=False,
        events=[
            ScheduledEvent(
                activity="downlinking",
                start_sec=0.0,
                duration_sec=5000.0,
                orbit=1,
                label="Continuous drain",
            )
        ],
    )
    res_empty = run_simulation(spacecraft_cfg, drain_scen, solar_mode="zero_off_sun")
    assert float(np.min(res_empty.battery_soc_pct)) >= 0.0 - 1e-6
    assert res_empty.summary.depleted_zero is True


def test_four_starter_scenarios_outcomes(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify the expected health, margin, and breach outcomes for easy, on_the_edge, and too_much."""
    easy = run_simulation(spacecraft_cfg, load_preset("easy"))
    assert easy.summary.healthy is True
    assert easy.summary.power_positive is True
    assert easy.summary.max_soc_pct >= 99.9
    assert easy.summary.min_soc_pct >= 79.9

    edge = run_simulation(spacecraft_cfg, load_preset("on_the_edge"))
    assert edge.summary.healthy is True
    assert edge.summary.power_positive is True
    assert 30.0 <= edge.summary.min_soc_pct <= 34.0
    net_per_orbit = edge.summary.net_energy_generated_minus_load_wh / edge.summary.num_orbits
    assert 0.0 < net_per_orbit < 4.0

    too_much = run_simulation(spacecraft_cfg, load_preset("too_much"))
    assert too_much.summary.healthy is False
    assert too_much.summary.limit_broken is True
    assert too_much.summary.power_positive is False
    assert too_much.summary.min_soc_pct < 30.0
    assert too_much.summary.first_breach_time_min is not None


def test_power_positive_starting_at_100_pct_soc(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Ensure full-battery clamping at 100% SoC does not trigger a false-negative power_positive flag."""
    easy = load_preset("easy")

    res_1orb = run_simulation(spacecraft_cfg, easy, initial_soc_pct=100.0, num_orbits=1.0)
    assert res_1orb.summary.healthy is True
    assert res_1orb.summary.power_positive is True

    res_5orb = run_simulation(spacecraft_cfg, easy, initial_soc_pct=100.0, num_orbits=5.0)
    assert res_5orb.summary.healthy is True
    assert res_5orb.summary.power_positive is True

    # Genuine deficit scenarios must still report power_positive=False even from 100% SoC
    res_deficit = run_simulation(spacecraft_cfg, load_preset("too_much"), initial_soc_pct=100.0, num_orbits=3.0)
    assert res_deficit.summary.power_positive is False


def test_halt_on_breach_shuts_down_bus(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify halt_on_breach=True zeros all component loads and solar power after crossing <30% SoC."""
    res_halt = run_simulation(spacecraft_cfg, load_preset("too_much"), halt_on_breach=True)
    assert res_halt.summary.limit_broken is True
    assert res_halt.summary.first_breach_time_min is not None

    # Allow 1 min past breach timestamp so latched shutdown is active across all remaining steps
    post_halt_mask = res_halt.time_min > res_halt.summary.first_breach_time_min + 1.0
    assert np.any(post_halt_mask)
    assert np.allclose(res_halt.total_load_w[post_halt_mask], 0.0, atol=1e-6)
    assert np.allclose(res_halt.solar_power_w[post_halt_mask], 0.0, atol=1e-6)
    post_socs = res_halt.battery_soc_pct[post_halt_mask]
    assert float(np.max(post_socs) - np.min(post_socs)) < 0.25


def test_auto_slew_insertion_and_missing_slew_warnings(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify missing-slew detection on manual schedules and automatic entry/exit slew insertion."""
    for preset_name in ("easy", "on_the_edge", "too_much"):
        assert not find_missing_slew_warnings(spacecraft_cfg, load_preset(preset_name))

    basic = load_preset("basic")
    no_slew_scen = dataclasses.replace(
        basic,
        events=[
            ScheduledEvent(
                activity="imaging", start_sec=600.0, duration_sec=300.0,
                orbit=1, label="Unslewed Imaging",
            )
        ],
    )
    # Should warn on both entry (sun -> imaging) and exit (imaging -> sun)
    warnings = find_missing_slew_warnings(spacecraft_cfg, no_slew_scen)
    assert len(warnings) == 2

    auto_scen = dataclasses.replace(no_slew_scen, auto_slew=True, auto_slew_duration_sec=60.0)
    assert not find_missing_slew_warnings(spacecraft_cfg, auto_scen)

    res_auto = run_simulation(spacecraft_cfg, auto_scen)
    slew_events = [ev for ev in res_auto.resolved_events if ev.pointing == "slew"]
    assert len(slew_events) == 2
    assert "slew_slow" in res_auto.activity_series
