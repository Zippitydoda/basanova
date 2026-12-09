"""Physics tests for solar array cosine loss, ground tracking, component sinks, battery, and scenarios."""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest

from basanova.kinematics import ground_point_N, normalize
from basanova.models import (
    ComponentSpec,
    OrbitSpec,
    ScenarioConfig,
    ScheduledEvent,
    SpacecraftConfig,
)
from basanova.simulation import find_missing_slew_warnings, run_simulation


def test_solar_modeling_modes_hierarchy(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify zero_off_sun, fixed_fraction, and cosine_3d power laws and energy hierarchy across modes."""
    easy_cfg = load_preset("easy")
    res_3d = run_simulation(spacecraft_cfg, easy_cfg, solar_mode="cosine_3d", num_orbits=1.0)
    res_frac = run_simulation(spacecraft_cfg, easy_cfg, solar_mode="fixed_fraction", num_orbits=1.0)
    res_zero = run_simulation(spacecraft_cfg, easy_cfg, solar_mode="zero_off_sun", num_orbits=1.0)

    # Worst-case zero_off_sun produces strictly 0 W whenever pointing off-sun
    imaging_mask = np.array([act == "imaging" for act in res_zero.activity_series])
    assert np.any(imaging_mask)
    assert np.allclose(res_zero.solar_power_w[imaging_mask], 0.0, atol=1e-6)

    # Guard against empty-slice vacuous truth before checking fixed_fraction (0.45 * 200 W = 90 W)
    sunlit_imaging = imaging_mask & (~res_frac.in_eclipse)
    assert np.any(sunlit_imaging)
    assert np.allclose(res_frac.solar_power_w[sunlit_imaging], 90.0, atol=1e-3)

    # True cosine_3d must obey P_max * shadow_factor * cosine_factor across the full orbit and vary
    # dynamically across sunlit imaging as target geometry changes (not a constant fixed tilt angle).
    max_w = spacecraft_cfg.solar_array.max_power_w
    expected_3d_w = max_w * res_3d.shadow_factor * res_3d.cosine_factor
    assert np.max(np.abs(res_3d.solar_power_w - expected_3d_w)) < 0.5
    img_solar_3d = res_3d.solar_power_w[sunlit_imaging]
    assert float(np.max(img_solar_3d) - np.min(img_solar_3d)) > 50.0

    assert res_zero.summary.total_energy_generated_wh < res_frac.summary.total_energy_generated_wh
    assert res_zero.summary.total_energy_generated_wh < res_3d.summary.total_energy_generated_wh


def test_cosine_3d_solar_law_at_fixed_angles(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify Basilisk SimpleSolarPanel and controller telemetry obey P = P_max * max(0, cos(theta))."""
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
        expected_cos = max(0.0, math.cos(math.radians(ang)))
        expected_w = max_w * expected_cos
        assert abs(float(res.panel_sun_angle_deg[sample_idx]) - ang) < 0.2
        assert abs(float(res.cosine_factor[sample_idx]) - expected_cos) < 0.005
        assert abs(float(res.solar_power_w[sample_idx]) - expected_w) < 0.5


def test_ground_target_tracking_aligns_boresight_in_basilisk(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify ground_target events point camera boresight at the target coordinates rather than straight nadir."""
    basic = load_preset("basic")
    target_lon_deg = 35.0
    target_lat_deg = 20.0
    scen = dataclasses.replace(
        basic,
        orbit=dataclasses.replace(basic.orbit, start_at="noon", num_orbits=0.15, time_step_sec=5.0),
        events=[
            ScheduledEvent(
                activity="imaging",
                start_sec=60.0,
                duration_sec=180.0,
                orbit=1,
                pointing="ground_target",
                boresight="camera",
                target_lon_deg=target_lon_deg,
                target_lat_deg=target_lat_deg,
                label="Off-Nadir Target",
            )
        ],
    )
    res = run_simulation(spacecraft_cfg, scen)
    img_indices = [i for i, act in enumerate(res.activity_series) if act == "imaging"]
    assert len(img_indices) > 10

    expected_tgt_N = ground_point_N(6_378_136.6, math.radians(target_lon_deg), math.radians(target_lat_deg))
    nadir_diffs: list[float] = []
    for idx in img_indices:
        # Recorded target position must match the explicit spherical Earth ground point
        assert np.allclose(res.target_pos_N_m[idx], expected_tgt_N, atol=1.0)
        # Camera boresight in N must align with line-of-sight (target - r_sc), distinct from nadir (-r_hat)
        los_hat = normalize(expected_tgt_N - res.r_BN_N_m[idx])
        nadir_hat = -normalize(res.r_BN_N_m[idx])
        assert float(np.dot(res.boresight_N[idx], los_hat)) > 0.9999
        nadir_diffs.append(1.0 - float(np.dot(res.boresight_N[idx], nadir_hat)))

    # Confirm the target is genuinely off-nadir so a nadir fallback could never pass this check
    assert max(nadir_diffs) > 0.05


def test_many_components_above_30_no_priority_inversion(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Guard against Basilisk ModelPriority inversion when >30 component sinks are attached."""
    basic_scen = load_preset("basic")
    # 35 x 2 W sinks would push priorities below battery (40) or negative if decremented per sink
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


def test_auto_eclipse_heaters_switch_in_shadow_and_respect_explicit_override(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify eclipse heaters draw 10 W in shadow when enabled, 0 W when off, and yield to explicit overrides."""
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

    # Disabling auto_eclipse_heaters keeps heaters at 0 W throughout eclipse
    quiet_off = dataclasses.replace(quiet_auto, auto_eclipse_heaters=False)
    res_off = run_simulation(spacecraft_cfg, quiet_off)
    assert np.allclose(res_off.component_power_w["heaters"], 0.0, atol=1e-6)

    # Explicitly setting heaters="off" must take precedence over auto_eclipse_heaters=True
    explicit_off = dataclasses.replace(quiet_auto, default_component_modes={"heaters": "off"})
    res_explicit = run_simulation(spacecraft_cfg, explicit_off)
    assert np.allclose(res_explicit.component_power_w["heaters"], 0.0, atol=1e-6)


def test_battery_clamping_and_stepwise_energy_conservation(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify machine-precision stepwise energy conservation and strict [0%, 100%] SoC clamping in SimpleBattery."""
    basic = load_preset("basic")
    res_unclamped = run_simulation(spacecraft_cfg, basic)
    dt_hr = np.diff(res_unclamped.time_sec) / 3600.0
    step_d_wh = np.diff(res_unclamped.battery_energy_wh)

    # Basilisk SimpleBattery integrates each step using current-step net power (right-rectangular rule),
    # which must match recorded battery energy deltas and cumulative total to numerical precision.
    expected_step_wh = res_unclamped.net_power_w[1:] * dt_hr
    assert np.max(np.abs(step_d_wh - expected_step_wh)) < 1e-9
    cumulative_d_wh = float(res_unclamped.battery_energy_wh[-1] - res_unclamped.battery_energy_wh[0])
    assert abs(cumulative_d_wh - float(np.sum(expected_step_wh))) < 1e-9

    # Upper clamping at 100% under sustained net surplus must remain pinned at 100% (no overshoot)
    res_full = run_simulation(spacecraft_cfg, basic, initial_soc_pct=99.0)
    assert float(np.max(res_full.battery_soc_pct)) <= 100.0 + 1e-6
    clamped_surplus = (res_full.battery_soc_pct >= 99.99) & (res_full.net_power_w > 10.0)
    assert int(np.sum(clamped_surplus)) > 100

    # Lower clamping at 0% under sustained deficit must remain >= 0% and flag depleted_zero=True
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
    """Verify the expected health, margin, and breach outcomes for all four starter scenarios."""
    basic = run_simulation(spacecraft_cfg, load_preset("basic"))
    assert basic.summary.healthy is True
    assert basic.summary.limit_broken is False
    assert basic.summary.first_breach_time_min is None
    assert basic.summary.power_positive is True

    easy = run_simulation(spacecraft_cfg, load_preset("easy"))
    assert easy.summary.healthy is True
    assert easy.summary.limit_broken is False
    assert easy.summary.first_breach_time_min is None
    assert easy.summary.power_positive is True
    assert easy.summary.max_soc_pct >= 99.9
    assert easy.summary.min_soc_pct >= 79.9

    edge = run_simulation(spacecraft_cfg, load_preset("on_the_edge"))
    assert edge.summary.healthy is True
    assert edge.summary.limit_broken is False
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
    """Ensure full-battery clamping at 100% SoC handles both surplus and multi-orbit late-deficit cases."""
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

    # Saturated on orbit 1 (100% SoC) followed by heavy drain on orbit 2 must fail steady-state check
    late_drain = dataclasses.replace(
        load_preset("basic"),
        orbit=OrbitSpec(altitude_km=500.0, num_orbits=2.0, time_step_sec=10.0),
        initial_soc_pct=100.0,
        solar_mode="zero_off_sun",
        events=[
            ScheduledEvent(activity="downlinking", start_sec=0.0, duration_sec=4500.0, orbit=2, label="Orbit 2 drain")
        ],
    )
    res_late_drain = run_simulation(spacecraft_cfg, late_drain)
    assert res_late_drain.summary.max_soc_pct >= 99.95
    assert res_late_drain.summary.power_positive is False


def test_halt_on_breach_shuts_down_bus(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify halt_on_breach=True latches on the immediate next step and disconnects solar across sunlight.

    Uses initial_soc_pct=50% over 4 orbits so the breach occurs early enough for the dead spacecraft to
    pass through a full sunlit arc—proving solar power is actively disconnected rather than eclipsed.
    """
    res_halt = run_simulation(
        spacecraft_cfg,
        load_preset("too_much"),
        initial_soc_pct=50.0,
        num_orbits=4.0,
        halt_on_breach=True,
    )
    assert res_halt.summary.limit_broken is True
    assert res_halt.summary.first_breach_time_min is not None

    # Shutdown must latch on the very next simulation timestep (index breach_idx + 1, no multi-step lag)
    breach_idx = int(np.where(res_halt.time_min >= res_halt.summary.first_breach_time_min - 1e-9)[0][0])
    post_halt_slice = slice(breach_idx + 1, None)
    post_sunlit = ~res_halt.in_eclipse[post_halt_slice]
    assert int(np.sum(post_sunlit)) > 100  # Guarantee substantial post-breach direct sunlight

    # Both component loads and sunlit solar generation must be strictly zero with zero battery SoC drift
    assert np.allclose(res_halt.total_load_w[post_halt_slice], 0.0, atol=1e-6)
    assert np.allclose(res_halt.solar_power_w[post_halt_slice], 0.0, atol=1e-6)
    assert all(act == "dead (low battery)" for act in res_halt.activity_series[post_halt_slice])
    post_socs = res_halt.battery_soc_pct[post_halt_slice]
    assert float(np.max(post_socs) - np.min(post_socs)) < 1e-6


def test_auto_slew_insertion_and_missing_slew_warnings(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify missing-slew detection, auto-slew insertion, wheel draw, and correct SLERP direction in Basilisk."""
    for preset_name in ("easy", "on_the_edge", "too_much"):
        assert not find_missing_slew_warnings(spacecraft_cfg, load_preset(preset_name))

    basic = load_preset("basic")
    no_slew_scen = dataclasses.replace(
        basic,
        events=[
            ScheduledEvent(
                activity="imaging",
                start_sec=600.0,
                duration_sec=300.0,
                orbit=1,
                label="Unslewed Imaging",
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

    # Entry slew [540, 600] must draw medium reaction-wheel power (20 W) and tilt away from 0 deg sun-pointing
    entry_mask = (res_auto.time_sec >= 540.0) & (res_auto.time_sec < 600.0)
    assert np.allclose(res_auto.component_power_w["reaction_wheels"][entry_mask], 20.0, atol=1e-6)
    entry_tilts = res_auto.panel_sun_angle_deg[entry_mask]
    assert float(entry_tilts[0]) < 1.0  # Starts near 0 deg (sun-pointing)
    assert float(entry_tilts[-1]) > float(entry_tilts[0]) + 5.0  # Slews away toward imaging attitude

    # Exit slew [900, 960] must return back toward 0 deg sun-pointing
    exit_mask = (res_auto.time_sec >= 900.0) & (res_auto.time_sec < 960.0)
    exit_tilts = res_auto.panel_sun_angle_deg[exit_mask]
    assert float(exit_tilts[-1]) < float(exit_tilts[0]) - 5.0
    assert float(exit_tilts[-1]) < 5.0


def test_vizard_requires_bin_extension(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
    tmp_path: Path,
) -> None:
    """Verify run_simulation rejects non-'.bin' Vizard save paths before instantiating Basilisk."""
    basic = load_preset("basic")
    with pytest.raises(ValueError, match=r"\.bin"):
        run_simulation(spacecraft_cfg, basic, vizard_save_path=tmp_path / "not_a_bin.txt")
