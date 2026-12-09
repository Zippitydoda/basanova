"""Physics and unit tests for per-orbit pass-capacity sweep analysis and cycle event generation."""

from __future__ import annotations

import dataclasses

from basanova.capacity import (
    CapacitySweepConfig,
    PassTimingSpec,
    build_pass_cycle_events,
    format_capacity_sweep_report,
    run_pass_capacity_sweep,
)
from basanova.models import OrbitSpec, ScenarioConfig, SpacecraftConfig


def test_pass_capacity_sweep(spacecraft_cfg: SpacecraftConfig) -> None:
    """Verify quiet-orbit recovery, monotonic margin drop, sustainable limit, fatal limit, and report text."""
    sweep = run_pass_capacity_sweep(
        spacecraft_cfg,
        CapacitySweepConfig(
            orbit=OrbitSpec(altitude_km=500.0, num_orbits=2.0, time_step_sec=10.0),
            max_passes=5,
        ),
    )
    assert [pt.passes_per_orbit for pt in sweep.points] == [0, 1, 2, 3, 4, 5]
    assert sweep.quiet_orbit_recovers is True
    assert sweep.max_sustainable_passes == 4
    assert sweep.max_healthy_passes >= sweep.max_sustainable_passes
    assert any(not pt.power_positive for pt in sweep.points)

    # Net Wh/orbit margin must decline monotonically as additional workload passes are scheduled
    margins = [pt.margin_wh_per_orbit for pt in sweep.points]
    assert all(margins[i] > margins[i + 1] for i in range(len(margins) - 1))

    # Worst-case solar mode from 45% initial SoC should cross the 30% breach limit within 2 orbits
    sweep_edge = run_pass_capacity_sweep(
        spacecraft_cfg,
        CapacitySweepConfig(
            orbit=OrbitSpec(altitude_km=500.0, num_orbits=2.0, time_step_sec=10.0),
            solar_mode="zero_off_sun",
            initial_soc_pct=45.0,
            max_passes=5,
        ),
    )
    assert sweep_edge.quiet_orbit_recovers is True
    assert sweep_edge.first_failing_passes is not None
    assert sweep_edge.first_failing_passes > sweep_edge.max_sustainable_passes

    # Formatted CLI report must include header, fatal workload summary, and DEAD verdict row
    report = format_capacity_sweep_report(sweep_edge)
    assert "PASS CAPACITY SWEEP" in report
    assert f"{sweep_edge.first_failing_passes} passes/orbit" in report
    assert "DEAD" in report


def test_build_pass_cycle_events_and_unrecoverable_quiet_orbit(spacecraft_cfg: SpacecraftConfig) -> None:
    """Verify pass-cycle schedule validity, zero-duration skipping, period overflow, and unrecoverable bus."""
    # Zero passes produces an empty event list
    assert build_pass_cycle_events(0, period_min=94.6) == []

    # Valid schedule with zero slew_min skips slew entries and passes ScenarioConfig non-overlap validation
    no_slew_events = build_pass_cycle_events(
        2,
        period_min=94.6,
        timing=PassTimingSpec(imaging_min=4.0, processing_min=5.0, downlink_min=5.0, slew_min=0.0),
    )
    assert no_slew_events is not None
    assert len(no_slew_events) == 6  # 2 passes * 3 activities (slew_min == 0 omitted)
    assert all(ev.activity != "slew_slow" for ev in no_slew_events)
    ScenarioConfig(name="Cycle Check", description="", orbit=OrbitSpec(), events=no_slew_events).validate_against(
        spacecraft_cfg
    )

    # Requesting more cycles than physically fit in (period_min - 1.0) must return None cleanly
    assert build_pass_cycle_events(10, period_min=94.6) is None

    # Oversized max_passes in sweep stops gracefully once cycles overflow the orbit period
    tiny_solar = dataclasses.replace(
        spacecraft_cfg,
        solar_array=dataclasses.replace(spacecraft_cfg.solar_array, max_power_w=30.0),
    )
    sweep_underpowered = run_pass_capacity_sweep(
        tiny_solar,
        CapacitySweepConfig(
            orbit=OrbitSpec(altitude_km=500.0, num_orbits=1.0, time_step_sec=20.0),
            max_passes=8,
            timing=PassTimingSpec(imaging_min=10.0, processing_min=10.0, downlink_min=10.0, slew_min=5.0),
        ),
    )
    # 50-min cycle fits at most 1 pass in a 94.6-min orbit -> points are [0, 1]
    assert [pt.passes_per_orbit for pt in sweep_underpowered.points] == [0, 1]
    # 30 W solar array cannot even sustain the quiet baseline bus -> quiet_orbit_recovers must be False
    assert sweep_underpowered.quiet_orbit_recovers is False
