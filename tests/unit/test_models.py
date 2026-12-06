"""Unit tests for spacecraft/scenario configuration schemas and validation guards."""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
from pathlib import Path

import pytest

from spacecraft_power.models import ScenarioConfig, ScheduledEvent, SpacecraftConfig
from spacecraft_power.simulation import run_simulation


def test_overlapping_events_rejected_while_adjacent_allowed(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Ensure adjacent (end == start) events pass validation while overlapping ones raise ValueError."""
    easy = load_preset("easy")
    easy.validate_against(spacecraft_cfg)

    # 600+300=900 s overlaps with the next event starting at 720 s
    overlapping = dataclasses.replace(
        easy,
        events=[
            ScheduledEvent(activity="imaging", start_sec=600.0, duration_sec=300.0, orbit=1, label="A"),
            ScheduledEvent(activity="downlinking", start_sec=720.0, duration_sec=240.0, orbit=1, label="B"),
        ],
    )
    with pytest.raises(ValueError, match="Overlapping"):
        overlapping.validate_against(spacecraft_cfg)


def test_max_steps_dos_guard(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Reject simulations whose step count exceeds MAX_SIMULATION_STEPS to prevent memory exhaustion."""
    basic = load_preset("basic")
    huge_orbit = dataclasses.replace(basic.orbit, num_orbits=10000.0, time_step_sec=0.01)
    huge_scen = dataclasses.replace(basic, orbit=huge_orbit)
    with pytest.raises(ValueError, match="exceeds safety limit"):
        huge_scen.validate_against(spacecraft_cfg)


def test_vizard_requires_bin_extension(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
    tmp_path: Path,
) -> None:
    """Verify Vizard binary export rejects non-'.bin' paths before running Basilisk."""
    basic = load_preset("basic")
    with pytest.raises(ValueError, match=r"\.bin"):
        run_simulation(spacecraft_cfg, basic, vizard_save_path=tmp_path / "not_a_bin.txt")
