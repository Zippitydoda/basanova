"""Unit tests for physical constants, interval expansion, pointing DCMs, auto-slews, and warnings."""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
import math

import numpy as np
import pytest
from Basilisk.architecture import astroConstants

from basanova.constants import AU_M, MU_EARTH_M3_S2, REQ_EARTH_KM, SOLAR_FLUX_EARTH_W_M2, iter_event_intervals
from basanova.kinematics import circular_position_N, ground_point_N, normalize
from basanova.models import ScenarioConfig, ScheduledEvent, SpacecraftConfig
from basanova.schedule import (
    OrbitFrameParams,
    PointingRequest,
    compute_pointing_dcm,
    expand_events,
    find_missing_slew_warnings,
)


def _sample_orbit_params(solar_mode: str = "cosine_3d") -> OrbitFrameParams:
    """Build a deterministic 500 km circular equatorial OrbitFrameParams fixture for schedule unit tests."""
    return OrbitFrameParams(
        period_sec=5676.98,
        total_duration_sec=5676.98,
        req_m=6378136.6,
        r_orb_m=6878136.6,
        inc_rad=0.0,
        raan_rad=0.0,
        f0_rad=-math.pi * 0.62,
        sun_hat_N=np.array([1.0, 0.0, 0.0]),
        solar_mode=solar_mode,
    )


def test_constants_match_basilisk_astroconstants() -> None:
    """Verify pure-Python physical constants match Basilisk astroConstants to numerical precision."""
    assert abs(REQ_EARTH_KM - astroConstants.REQ_EARTH) < 1e-4
    assert abs(MU_EARTH_M3_S2 - astroConstants.MU_EARTH * 1e9) < 1e6
    assert abs(AU_M - astroConstants.AU * 1000.0) < 1.0
    assert abs(SOLAR_FLUX_EARTH_W_M2 - astroConstants.SOLAR_FLUX_EARTH) < 1e-6


def test_iter_event_intervals_selectors_and_clamping() -> None:
    """Verify orbit selectors ('all', 'absolute', int, list[int]), end clamping, and invalid rejection."""
    period = 6000.0
    total = 13000.0  # 2.167 orbits -> max_orbits = 3

    ev_all = ScheduledEvent(activity="imaging", start_sec=1000.0, duration_sec=600.0, orbit="all")
    # Third orbit starts at t = 13000 == total_duration_sec, so it is skipped cleanly
    assert iter_event_intervals(ev_all, period, total, 3) == [(1000.0, 1600.0), (7000.0, 7600.0)]

    ev_abs = ScheduledEvent(activity="imaging", start_sec=12800.0, duration_sec=500.0, orbit="absolute")
    # Clamped at total_duration_sec = 13000.0
    assert iter_event_intervals(ev_abs, period, total, 3) == [(12800.0, 13000.0)]

    ev_single = ScheduledEvent(activity="imaging", start_sec=500.0, duration_sec=100.0, orbit=2)
    assert iter_event_intervals(ev_single, period, total, 3) == [(6500.0, 6600.0)]

    ev_list = ScheduledEvent(activity="imaging", start_sec=200.0, duration_sec=100.0, orbit=[1, 3])
    assert iter_event_intervals(ev_list, period, total, 3) == [(200.0, 300.0), (12200.0, 12300.0)]

    # Non-positive ints, empty lists, booleans, and invalid types must fail loudly instead of silently dropping
    for bad_orbit in ({"bad": 1}, 0, -2, [], [1, 0], [1, -3], True, [True]):
        ev_bad = ScheduledEvent(
            activity="imaging",
            start_sec=0.0,
            duration_sec=60.0,
            orbit=bad_orbit,  # type: ignore[arg-type]
        )
        with pytest.raises(ValueError, match="Invalid orbit selector"):
            iter_event_intervals(ev_bad, period, total, 3)


def test_expand_events_auto_slew_boundaries_and_direction(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify auto-slew timestamps and exact boundary DCM direction (sun -> target on entry, target -> sun on exit).

    Prevents regressions where slew_dcm_from and slew_dcm_to are swapped or left as identity matrices.
    """
    basic = load_preset("basic")
    unslewed = dataclasses.replace(
        basic,
        auto_slew=False,
        events=[ScheduledEvent(activity="imaging", start_sec=600.0, duration_sec=300.0, orbit=1, label="Pass 1")],
    )
    assert len(find_missing_slew_warnings(spacecraft_cfg, unslewed)) == 2

    auto_scen = dataclasses.replace(unslewed, auto_slew=True, auto_slew_duration_sec=60.0)
    assert not find_missing_slew_warnings(spacecraft_cfg, auto_scen)

    params = _sample_orbit_params()
    resolved = expand_events(spacecraft_cfg, auto_scen, params)
    assert [ev.activity for ev in resolved] == ["slew_slow", "imaging", "slew_slow"]

    entry_slew, imaging_ev, exit_slew = resolved
    # Entry slew fills [540, 600] immediately before imaging; exit slew fills [900, 960] immediately after
    assert (entry_slew.start_sec, entry_slew.end_sec) == (540.0, 600.0)
    assert (exit_slew.start_sec, exit_slew.end_sec) == (900.0, 960.0)
    assert entry_slew.slew_dcm_from is not None and entry_slew.slew_dcm_to is not None
    assert exit_slew.slew_dcm_from is not None and exit_slew.slew_dcm_to is not None
    assert imaging_ev.target_pos_N is not None

    # Entry slew MUST start sun-pointing (+Z panel normal aligned with +X sun) and end camera-aligned with target
    panel_B = np.asarray(spacecraft_cfg.solar_array.panel_normal_B, dtype=float)
    camera_B = np.asarray(spacecraft_cfg.geometry.camera_boresight_B, dtype=float)
    mean_motion = 2.0 * math.pi / params.period_sec

    assert float(np.dot(entry_slew.slew_dcm_from.T @ panel_B, params.sun_hat_N)) > 0.9999
    r_img_start = circular_position_N(params.r_orb_m, 0.0, params.f0_rad + mean_motion * 600.0)
    assert np.allclose(entry_slew.slew_dcm_to.T @ camera_B, normalize(imaging_ev.target_pos_N - r_img_start), atol=1e-6)

    # Exit slew MUST start camera-aligned with target at t=900 s and finish sun-pointing at t=960 s
    r_img_end = circular_position_N(params.r_orb_m, 0.0, params.f0_rad + mean_motion * 900.0)
    assert np.allclose(exit_slew.slew_dcm_from.T @ camera_B, normalize(imaging_ev.target_pos_N - r_img_end), atol=1e-6)
    assert float(np.dot(exit_slew.slew_dcm_to.T @ panel_B, params.sun_hat_N)) > 0.9999


def test_auto_slew_gap_branches_short_long_same_target_and_zero_gap(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Exercise all _gap_slews branches: short gap (1 direct slew), long gap (2 slews), identical target, zero gap."""
    basic = load_preset("basic")
    params = _sample_orbit_params()

    # 1. Short gap (90 s <= 2 * 60 s) between distinct attitudes -> single direct slew [900, 960]
    short_gap_scen = dataclasses.replace(
        basic,
        auto_slew=True,
        auto_slew_duration_sec=60.0,
        events=[
            ScheduledEvent(activity="imaging", start_sec=600.0, duration_sec=300.0, orbit=1, label="Img"),
            ScheduledEvent(activity="downlinking", start_sec=990.0, duration_sec=200.0, orbit=1, label="DL"),
        ],
    )
    resolved_short = expand_events(spacecraft_cfg, short_gap_scen, params)
    assert [ev.activity for ev in resolved_short] == ["slew_slow", "imaging", "slew_slow", "downlinking", "slew_slow"]
    assert (resolved_short[2].start_sec, resolved_short[2].end_sec) == (900.0, 960.0)

    # 2. Long gap (300 s > 2 * 60 s) between distinct attitudes -> return-to-sun + slew-to-next (2 slews in gap)
    long_gap_scen = dataclasses.replace(
        basic,
        auto_slew=True,
        auto_slew_duration_sec=60.0,
        events=[
            ScheduledEvent(activity="imaging", start_sec=600.0, duration_sec=300.0, orbit=1, label="Img"),
            ScheduledEvent(activity="downlinking", start_sec=1200.0, duration_sec=200.0, orbit=1, label="DL"),
        ],
    )
    resolved_long = expand_events(spacecraft_cfg, long_gap_scen, params)
    assert [ev.activity for ev in resolved_long] == [
        "slew_slow",
        "imaging",
        "slew_slow",
        "slew_slow",
        "downlinking",
        "slew_slow",
    ]
    assert (resolved_long[2].start_sec, resolved_long[2].end_sec) == (900.0, 960.0)
    assert (resolved_long[3].start_sec, resolved_long[3].end_sec) == (1140.0, 1200.0)

    # 3. Short gap between two events sharing the exact same ground target -> 0 intervening slews
    same_target_scen = dataclasses.replace(
        basic,
        auto_slew=True,
        auto_slew_duration_sec=60.0,
        events=[
            ScheduledEvent(
                activity="imaging", start_sec=600.0, duration_sec=100.0, orbit=1, target_lon_deg=10.0, label="Img A"
            ),
            ScheduledEvent(
                activity="imaging", start_sec=760.0, duration_sec=100.0, orbit=1, target_lon_deg=10.0, label="Img B"
            ),
        ],
    )
    resolved_same = expand_events(spacecraft_cfg, same_target_scen, params)
    assert [ev.activity for ev in resolved_same] == ["slew_slow", "imaging", "imaging", "slew_slow"]

    # 4. Zero-length gap (adjacent off-default events) and start_sec < slew_duration clamping at t=0
    clamped_scen = dataclasses.replace(
        basic,
        auto_slew=True,
        auto_slew_duration_sec=60.0,
        events=[
            ScheduledEvent(activity="imaging", start_sec=20.0, duration_sec=100.0, orbit=1, label="Early Img"),
            ScheduledEvent(activity="downlinking", start_sec=120.0, duration_sec=100.0, orbit=1, label="Adj DL"),
        ],
    )
    resolved_clamped = expand_events(spacecraft_cfg, clamped_scen, params)
    assert [ev.activity for ev in resolved_clamped] == ["slew_slow", "imaging", "downlinking", "slew_slow"]
    assert (resolved_clamped[0].start_sec, resolved_clamped[0].end_sec) == (0.0, 20.0)


def test_compute_pointing_dcm_modes_and_explicit_ground_target(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify compute_pointing_dcm for sun, off_sun, nadir, ground_target, fixed_fraction, and zero_off_sun."""
    panel_B = np.asarray(spacecraft_cfg.solar_array.panel_normal_B, dtype=float)
    camera_B = np.asarray(spacecraft_cfg.geometry.camera_boresight_B, dtype=float)
    antenna_B = np.asarray(spacecraft_cfg.geometry.antenna_boresight_B, dtype=float)
    sun_N = np.array([1.0, 0.0, 0.0])
    r_sc = np.array([0.0, 6_878_136.6, 0.0])
    tgt_N = ground_point_N(6_378_136.6, math.radians(80.0), math.radians(15.0))

    # zero_off_sun forces 90 deg off-sun for any non-sun pointing and 0 deg for sun pointing
    dcm_zero = compute_pointing_dcm(
        spacecraft_cfg,
        "zero_off_sun",
        PointingRequest("ground_target", "camera", 0.45, 0.0, r_sc, sun_N, tgt_N),
    )
    assert abs(float(np.dot(dcm_zero.T @ panel_B, sun_N))) < 1e-6

    # fixed_fraction sets panel cosine equal to solar_fraction
    dcm_frac = compute_pointing_dcm(
        spacecraft_cfg,
        "fixed_fraction",
        PointingRequest("ground_target", "camera", 0.45, 0.0, r_sc, sun_N, tgt_N),
    )
    assert abs(float(np.dot(dcm_frac.T @ panel_B, sun_N)) - 0.45) < 1e-6

    # cosine_3d nadir aligns camera boresight to -r_hat
    dcm_nadir = compute_pointing_dcm(
        spacecraft_cfg,
        "cosine_3d",
        PointingRequest("nadir", "camera", 0.5, 0.0, r_sc, sun_N, None),
    )
    assert np.allclose(dcm_nadir.T @ camera_B, -normalize(r_sc), atol=1e-9)

    # cosine_3d ground_target with antenna boresight aligns antenna to (tgt_N - r_sc)
    dcm_gt = compute_pointing_dcm(
        spacecraft_cfg,
        "cosine_3d",
        PointingRequest("ground_target", "antenna", 0.4, 0.0, r_sc, sun_N, tgt_N),
    )
    assert np.allclose(dcm_gt.T @ antenna_B, normalize(tgt_N - r_sc), atol=1e-9)

    # Explicit target_lon_deg/target_lat_deg in expand_events must resolve to ground_point_N
    params = _sample_orbit_params()
    scen = dataclasses.replace(
        load_preset("basic"),
        events=[
            ScheduledEvent(
                activity="imaging",
                start_sec=600.0,
                duration_sec=120.0,
                orbit=1,
                target_lon_deg=80.0,
                target_lat_deg=15.0,
            )
        ],
    )
    expanded = expand_events(spacecraft_cfg, scen, params)
    assert expanded[0].target_pos_N is not None
    assert np.allclose(expanded[0].target_pos_N, tgt_N, atol=1e-3)


def test_missing_slew_warnings_direct_transition_and_cap(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify direct-transition warnings between adjacent off-default events and max_warnings capping."""
    basic = load_preset("basic")
    # Adjacent imaging -> downlinking with no slew triggers enter, direct transition, and exit warnings
    direct_scen = dataclasses.replace(
        basic,
        auto_slew=False,
        events=[
            ScheduledEvent(activity="imaging", start_sec=600.0, duration_sec=200.0, orbit=1, label="Img"),
            ScheduledEvent(activity="downlinking", start_sec=800.0, duration_sec=200.0, orbit=1, label="DL"),
        ],
    )
    warnings = find_missing_slew_warnings(spacecraft_cfg, direct_scen)
    assert any("transitions directly" in w for w in warnings)
    assert len(warnings) == 3

    # max_warnings must cap the returned list cleanly
    capped = find_missing_slew_warnings(spacecraft_cfg, direct_scen, max_warnings=2)
    assert len(capped) == 2
