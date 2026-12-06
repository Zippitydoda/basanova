"""Unit tests for pure-Python constants, interval expansion, auto-slew insertion, and slew warnings."""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
import math

import numpy as np
import pytest
from Basilisk.architecture import astroConstants

from spacecraft_power.constants import AU_M, MU_EARTH_M3_S2, REQ_EARTH_KM, SOLAR_FLUX_EARTH_W_M2, iter_event_intervals
from spacecraft_power.models import ScenarioConfig, ScheduledEvent, SpacecraftConfig
from spacecraft_power.schedule import (
    OrbitFrameParams,
    expand_events,
    find_missing_slew_warnings,
)


def test_constants_match_basilisk_astroconstants() -> None:
    """Verify pure-Python physical constants match Basilisk astroConstants to numerical precision."""
    assert abs(REQ_EARTH_KM - astroConstants.REQ_EARTH) < 1e-4
    assert abs(MU_EARTH_M3_S2 - astroConstants.MU_EARTH * 1e9) < 1e6
    assert abs(AU_M - astroConstants.AU * 1000.0) < 1.0
    assert abs(SOLAR_FLUX_EARTH_W_M2 - astroConstants.SOLAR_FLUX_EARTH) < 1e-6


def test_iter_event_intervals_selectors_and_clamping() -> None:
    """Verify orbit selectors ('all', 'absolute', int, list[int]) and duration clamping."""
    period = 6000.0
    total = 13000.0  # 2.167 orbits -> max_orbits = 3

    ev_all = ScheduledEvent(activity="imaging", start_sec=1000.0, duration_sec=600.0, orbit="all")
    # Third orbit starts at t = 13000 == total_duration_sec, so it is skipped
    assert iter_event_intervals(ev_all, period, total, 3) == [(1000.0, 1600.0), (7000.0, 7600.0)]

    ev_abs = ScheduledEvent(activity="imaging", start_sec=12800.0, duration_sec=500.0, orbit="absolute")
    assert iter_event_intervals(ev_abs, period, total, 3) == [(12800.0, 13000.0)]

    ev_single = ScheduledEvent(activity="imaging", start_sec=500.0, duration_sec=100.0, orbit=2)
    assert iter_event_intervals(ev_single, period, total, 3) == [(6500.0, 6600.0)]

    ev_list = ScheduledEvent(activity="imaging", start_sec=200.0, duration_sec=100.0, orbit=[1, 3])
    assert iter_event_intervals(ev_list, period, total, 3) == [(200.0, 300.0), (12200.0, 12300.0)]

    ev_bad = ScheduledEvent(
        activity="imaging",
        start_sec=0.0,
        duration_sec=60.0,
        orbit={"bad": 1},  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError, match="Invalid orbit selector"):
        iter_event_intervals(ev_bad, period, total, 3)


def test_expand_events_auto_slew_and_warnings_pure_python(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify expand_events inserts bracket slews cleanly and find_missing_slew_warnings clears."""
    basic = load_preset("basic")
    unslewed = dataclasses.replace(
        basic,
        auto_slew=False,
        events=[ScheduledEvent(activity="imaging", start_sec=600.0, duration_sec=300.0, orbit=1, label="Pass 1")],
    )
    assert len(find_missing_slew_warnings(spacecraft_cfg, unslewed)) == 2

    auto_scen = dataclasses.replace(unslewed, auto_slew=True, auto_slew_duration_sec=60.0)
    assert not find_missing_slew_warnings(spacecraft_cfg, auto_scen)

    params = OrbitFrameParams(
        period_sec=5676.98,
        total_duration_sec=5676.98,
        req_m=6378136.6,
        r_orb_m=6878136.6,
        inc_rad=0.0,
        raan_rad=0.0,
        f0_rad=-math.pi * 0.62,
        sun_hat_N=np.array([1.0, 0.0, 0.0]),
        solar_mode="cosine_3d",
    )
    resolved = expand_events(spacecraft_cfg, auto_scen, params)
    assert [ev.activity for ev in resolved] == ["slew_slow", "imaging", "slew_slow"]
    assert resolved[0].slew_dcm_from is not None and resolved[0].slew_dcm_to is not None
