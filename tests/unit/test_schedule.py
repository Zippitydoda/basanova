"""Unit tests for physical constants, interval expansion, pointing DCMs, and explicit slews."""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
import math

import numpy as np
import pytest
from Basilisk.architecture import astroConstants

from basanova.constants import AU_M, MU_EARTH_M3_S2, REQ_EARTH_KM, SOLAR_FLUX_EARTH_W_M2, iter_event_intervals
from basanova.kinematics import circular_position_N, ground_point_N, normalize
from basanova.models import ActivityTemplate, ScenarioConfig, ScheduledEvent, SpacecraftConfig
from basanova.schedule import (
    OrbitFrameParams,
    PointingRequest,
    compute_pointing_dcm,
    expand_events,
)


def _sample_orbit_params() -> OrbitFrameParams:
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


def test_expand_events_explicit_slew_boundaries_and_direction(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify explicit slew timestamps and exact boundary DCM direction (sun -> target on entry, target -> sun on exit).

    Prevents regressions where slew_dcm_from and slew_dcm_to are swapped or left as identity matrices.
    """
    basic = load_preset("basic")
    slew_scen = dataclasses.replace(
        basic,
        events=[
            ScheduledEvent(activity="slew_slow", start_sec=540.0, duration_sec=60.0, orbit=1, label="Slew In"),
            ScheduledEvent(activity="imaging", start_sec=600.0, duration_sec=300.0, orbit=1, label="Pass 1"),
            ScheduledEvent(activity="slew_slow", start_sec=900.0, duration_sec=60.0, orbit=1, label="Slew Out"),
        ],
    )

    params = _sample_orbit_params()
    resolved = expand_events(spacecraft_cfg, slew_scen, params)
    assert [ev.activity for ev in resolved] == ["slew_slow", "imaging", "slew_slow"]

    entry_slew, imaging_ev, exit_slew = resolved[0], resolved[1], resolved[2]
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


def test_compute_pointing_dcm_and_explicit_ground_target(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify compute_pointing_dcm for sun, off_sun, nadir, and ground_target with cosine 3D geometry."""
    panel_B = np.asarray(spacecraft_cfg.solar_array.panel_normal_B, dtype=float)
    sun_N = np.array([1.0, 0.0, 0.0])
    r_sc = np.array([0.0, 6_878_136.6, 0.0])
    tgt_N = ground_point_N(6_378_136.6, math.radians(80.0), math.radians(15.0))

    # Sun pointing aligns panel normal with sun vector
    dcm_sun = compute_pointing_dcm(
        spacecraft_cfg,
        PointingRequest("sun", "panel", 0.0, r_sc, sun_N, None),
    )
    assert float(np.dot(dcm_sun.T @ panel_B, sun_N)) > 0.9999

    # Off-sun tilts panel normal by the requested off_sun_deg angle
    dcm_off = compute_pointing_dcm(
        spacecraft_cfg,
        PointingRequest("off_sun", "camera", 60.0, r_sc, sun_N, None),
    )
    assert abs(float(np.dot(dcm_off.T @ panel_B, sun_N)) - math.cos(math.radians(60.0))) < 1e-6

    # Nadir aligns camera boresight to -r_hat
    dcm_nadir = compute_pointing_dcm(
        spacecraft_cfg,
        PointingRequest("nadir", "camera", 0.0, r_sc, sun_N, None),
    )
    assert np.allclose(
        dcm_nadir.T @ np.asarray(spacecraft_cfg.geometry.camera_boresight_B, dtype=float),
        -normalize(r_sc),
        atol=1e-9,
    )

    # ground_target with antenna boresight aligns antenna to (tgt_N - r_sc)
    dcm_gt = compute_pointing_dcm(
        spacecraft_cfg,
        PointingRequest("ground_target", "antenna", 0.0, r_sc, sun_N, tgt_N),
    )
    assert np.allclose(
        dcm_gt.T @ np.asarray(spacecraft_cfg.geometry.antenna_boresight_B, dtype=float),
        normalize(tgt_N - r_sc),
        atol=1e-9,
    )

    # Explicit target_lon_deg/target_lat_deg in expand_events must resolve to ground_point_N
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
    expanded = expand_events(spacecraft_cfg, scen, _sample_orbit_params())
    assert expanded[0].target_pos_N is not None
    assert np.allclose(expanded[0].target_pos_N, tgt_N, atol=1e-3)


def test_expand_events_propagates_event_and_template_colors(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify ResolvedEvent.color prefers event.color, falls back to template.color, and stays None when unset."""
    basic = load_preset("basic")
    scen = dataclasses.replace(
        basic,
        activities={
            **basic.activities,
            "colored_act": ActivityTemplate(name="colored_act", pointing="nadir", color="#14b8a6"),
        },
        events=[
            ScheduledEvent(activity="colored_act", start_sec=100.0, duration_sec=60.0, orbit=1, color="#ec4899"),
            ScheduledEvent(activity="colored_act", start_sec=200.0, duration_sec=60.0, orbit=1),
            ScheduledEvent(activity="imaging", start_sec=300.0, duration_sec=60.0, orbit=1),
        ],
    )
    resolved = expand_events(spacecraft_cfg, scen, _sample_orbit_params())
    assert [ev.color for ev in resolved] == ["#ec4899", "#14b8a6", None]
