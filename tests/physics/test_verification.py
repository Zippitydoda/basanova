"""Physics verification against closed-form analytical orbital power equations."""

from __future__ import annotations

from collections.abc import Callable
import dataclasses

import pytest

from spacecraft_power.models import ScenarioConfig, SpacecraftConfig
from spacecraft_power.verification import verify_constant_load_single_orbit


def test_hand_calculation_benchmark(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify Basilisk 1-orbit constant-load simulation agrees with closed-form equations (<0.05% SoC)."""
    basic_cfg = load_preset("basic")
    bench, res = verify_constant_load_single_orbit(spacecraft_cfg, basic_cfg)
    assert bench.passed
    assert bench.final_soc_diff_pct < 0.05
    assert bench.energy_gen_diff_wh < 0.15
    assert bench.energy_load_diff_wh < 0.05
    assert res.summary.healthy is True
    assert res.summary.power_positive is True


def test_verification_rejects_non_constant_and_inclined_scenarios(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Ensure the analytical benchmark rejects scheduled events or non-equatorial orbits."""
    easy = load_preset("easy")
    basic = load_preset("basic")

    with pytest.raises(ValueError, match="no scheduled events"):
        verify_constant_load_single_orbit(spacecraft_cfg, easy)

    inclined = dataclasses.replace(
        basic,
        orbit=dataclasses.replace(basic.orbit, inclination_deg=51.6),
    )
    with pytest.raises(ValueError, match="equatorial"):
        verify_constant_load_single_orbit(spacecraft_cfg, inclined)
