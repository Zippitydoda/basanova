"""Physics tests for per-orbit pass capacity sweep analysis."""

from __future__ import annotations

from spacecraft_power.capacity import CapacitySweepConfig, run_pass_capacity_sweep
from spacecraft_power.models import OrbitSpec, SpacecraftConfig


def test_pass_capacity_sweep(spacecraft_cfg: SpacecraftConfig) -> None:
    """Verify quiet-orbit recovery, sustainable pass limit under cosine_3d, and fatal limit under zero_off_sun."""
    sweep = run_pass_capacity_sweep(
        spacecraft_cfg,
        CapacitySweepConfig(
            orbit=OrbitSpec(altitude_km=500.0, num_orbits=2.0, time_step_sec=10.0),
            max_passes=5,
        ),
    )
    assert sweep.quiet_orbit_recovers is True
    assert sweep.max_sustainable_passes == 4
    assert any(not pt.power_positive for pt in sweep.points)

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
