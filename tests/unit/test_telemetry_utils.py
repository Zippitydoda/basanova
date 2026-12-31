"""Pure-Python unit tests for telemetry span/segment helpers and activity display labels."""

from __future__ import annotations

from collections.abc import Callable
import dataclasses

import numpy as np

import pytest

from basanova._viz_player import _build_realtime_frame_entry
from basanova.capacity import PassActivityNames, build_pass_cycle_events
from basanova.models import ActivityTemplate
from basanova.results import ResolvedEvent, SimulationResult
from basanova.telemetry_utils import (
    ACTIVITY_COLORS,
    AUTO_COLOR_LABEL,
    EVENT_COLOR_PALETTE,
    collect_surface_target_points_km,
    color_hex_to_label,
    dead_mask_for_result,
    default_activity_color,
    display_activity_label,
    display_activity_series,
    display_color_series,
    find_true_spans,
    iter_activity_segments,
    normalize_color_value,
    pick_contrasting_activity_color,
)


def test_display_activity_label_and_series_states(
    make_stub_result: Callable[..., SimulationResult],
) -> None:
    """Verify user-facing label overrides for standby, dead string passthrough, and breach timestamps."""
    assert display_activity_label("charging", in_eclipse=False) == "charging"
    assert display_activity_label("charging", in_eclipse=True) == "standby"
    assert display_activity_label("downlinking", in_eclipse=True) == "downlinking"
    assert display_activity_label("charging", in_eclipse=False, is_dead=True) == "dead (low battery)"
    assert display_activity_label("imaging", in_eclipse=True, is_dead=True) == "dead (low battery)"
    assert display_activity_label("dead (low battery)", in_eclipse=False, is_dead=False) == "dead (low battery)"

    # Healthy series: no timesteps marked dead
    res_healthy = make_stub_result(
        time_sec=np.array([0.0, 60.0, 120.0]),
        activities=["charging", "charging", "downlinking"],
        in_eclipse=[False, True, True],
        breach_min=None,
    )
    assert not np.any(dead_mask_for_result(res_healthy))
    assert display_activity_series(res_healthy) == ["charging", "standby", "downlinking"]

    # Breached at t = 2.0 min: timesteps at or after 2.0 min become "dead (low battery)"
    res_breached = make_stub_result(
        time_sec=np.array([0.0, 60.0, 120.0, 180.0]),
        activities=["charging", "charging", "imaging", "charging"],
        in_eclipse=[False, True, False, False],
        breach_min=2.0,
    )
    assert list(dead_mask_for_result(res_breached)) == [False, False, True, True]
    assert display_activity_series(res_breached) == [
        "charging",
        "standby",
        "dead (low battery)",
        "dead (low battery)",
    ]


def test_find_true_spans_and_iter_activity_segments_edge_cases() -> None:
    """Verify span extraction and contiguous activity run-length encoding across empty and boundary cases."""
    # Empty and single-element arrays return no spans
    assert not find_true_spans(np.array([]), np.array([], dtype=bool))
    assert not find_true_spans(np.array([0.0]), np.array([True]))

    # Multiple spans including one extending to the final sample
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    assert not find_true_spans(x, np.array([False, False, False, False, False, False]))
    assert find_true_spans(x, np.array([True, True, True, True, True, True])) == [(0.0, 5.0)]
    assert find_true_spans(x, np.array([False, True, True, False, True, True])) == [(1.0, 3.0), (4.0, 5.0)]

    # Activity segment run-length encoding handles empty, single, and alternating sequences
    assert not iter_activity_segments([])
    assert iter_activity_segments(["charging"]) == [(0, 1, "charging")]
    assert iter_activity_segments(["a", "a", "b", "c", "c"]) == [(0, 2, "a"), (2, 3, "b"), (3, 5, "c")]


def test_custom_activity_and_boresight_semantics(
    make_stub_result: Callable[..., SimulationResult],
) -> None:
    """Verify pins, beam colors, standby, and capacity cycles use config semantics not fixed names."""
    assert display_activity_label("sun_idle", in_eclipse=True, default_activity="sun_idle") == "standby"
    assert display_activity_label("charging", in_eclipse=True, default_activity="sun_idle") == "charging"

    base_res = make_stub_result(
        time_sec=np.array([0.0, 60.0, 120.0]),
        activities=["sun_idle", "eo_capture", "xband_tx"],
        in_eclipse=[True, False, True],
        breach_min=None,
    )
    cam_ev = ResolvedEvent(
        activity="eo_capture",
        label="EO",
        start_sec=50.0,
        end_sec=90.0,
        pointing="ground_target",
        boresight="camera",
        off_sun_deg=0.0,
        component_modes={},
        explicit_components=set(),
        target_pos_N=np.array([6_378_137.0, 0.0, 0.0]),
    )
    ant_ev = ResolvedEvent(
        activity="xband_tx",
        label="X-Band",
        start_sec=110.0,
        end_sec=150.0,
        pointing="ground_target",
        boresight="antenna",
        off_sun_deg=0.0,
        component_modes={},
        explicit_components=set(),
        target_pos_N=np.array([0.0, 6_378_137.0, 0.0]),
    )
    tgt_arr = np.full((3, 3), np.nan)
    tgt_arr[1] = cam_ev.target_pos_N
    tgt_arr[2] = ant_ev.target_pos_N
    custom_res = dataclasses.replace(
        base_res,
        scenario=dataclasses.replace(base_res.scenario, default_activity="sun_idle"),
        r_BN_N_m=np.full((3, 3), [6_878_137.0, 0.0, 0.0]),
        target_pos_N_m=tgt_arr,
        resolved_events=[cam_ev, ant_ev],
    )

    assert display_activity_series(custom_res) == ["standby", "eo_capture", "xband_tx"]
    imaging_pts, station_pts = collect_surface_target_points_km(custom_res)
    assert len(imaging_pts) == 1 and len(station_pts) == 1
    assert np.allclose(imaging_pts[0], [6378.137, 0.0, 0.0])
    assert np.allclose(station_pts[0], [0.0, 6378.137, 0.0])

    colors = display_color_series(custom_res)
    cam_frame = _build_realtime_frame_entry(custom_res, 1, False, colors[1], 2000.0)
    ant_frame = _build_realtime_frame_entry(custom_res, 2, False, colors[2], 2000.0)
    assert cam_frame["bc"] == "#38bdf8"
    assert ant_frame["bc"] == "#f87171"


def test_pass_cycle_events_honor_custom_activity_names() -> None:
    """Verify build_pass_cycle_events emits user-configured PassActivityNames instead of hardcoded defaults."""
    custom_names = PassActivityNames(
        default="sun_idle",
        slew="retarget",
        imaging="eo_capture",
        processing="onboard_proc",
        downlink="xband_tx",
    )
    events = build_pass_cycle_events(1, 95.0, activities=custom_names)
    assert events is not None
    assert [ev.activity for ev in events] == [
        "retarget",
        "eo_capture",
        "retarget",
        "onboard_proc",
        "retarget",
        "xband_tx",
        "retarget",
    ]


def test_color_normalization_and_label_conversion() -> None:
    """Verify normalize_color_value and color_hex_to_label handle Auto, palette names, hex, and invalid inputs."""
    assert AUTO_COLOR_LABEL == "Auto"
    assert EVENT_COLOR_PALETTE["Cyan"] == "#06b6d4"
    assert normalize_color_value(None) is None
    assert normalize_color_value("") is None
    assert normalize_color_value("   ") is None
    assert normalize_color_value("Auto") is None
    assert normalize_color_value("  auto ") is None
    assert normalize_color_value("cyan") == "#06b6d4"
    assert normalize_color_value("MAGENTA") == "#ec4899"
    assert normalize_color_value(" #1A2B3C ") == "#1a2b3c"

    for bad in ("#fff", "123456", "#12345g", "notacolor"):
        with pytest.raises(ValueError, match="Invalid color"):
            normalize_color_value(bad)

    assert color_hex_to_label(None) == "Auto"
    assert color_hex_to_label("") == "Auto"
    assert color_hex_to_label("Auto") == "Auto"
    assert color_hex_to_label("#06B6D4") == "Cyan"
    assert color_hex_to_label("#1A2B3C") == "#1a2b3c"


def test_pick_contrasting_activity_color_and_default_activity_color(
    make_stub_result: Callable[..., SimulationResult],
) -> None:
    """Verify contrasting color picker avoids existing/dull/sun colors and default_activity_color precedence."""
    first = pick_contrasting_activity_color()
    assert first.startswith("#") and len(first) == 7
    assert first not in {"#94a3b8", "#64748b", "#0f172a", "#fde047", "#facc15", "#f59e0b"}

    second = pick_contrasting_activity_color([first])
    assert second != first

    # Repeatedly picking colors avoids duplicates until candidates are exhausted, then still returns a valid hex
    picked: list[str] = [first, second]
    for _ in range(10):
        picked.append(pick_contrasting_activity_color(picked))
    assert len(set(picked[:10])) == 10
    assert picked[-1].startswith("#") and len(picked[-1]) == 7

    stub = make_stub_result(time_sec=np.array([0.0]), activities=["charging"], in_eclipse=[False])
    sc_with_color = dataclasses.replace(
        stub.spacecraft,
        activities={
            **stub.spacecraft.activities,
            "imaging": ActivityTemplate(name="imaging", color="#06b6d4"),
        },
    )
    scen_with_color = dataclasses.replace(
        stub.scenario,
        activities={
            **stub.scenario.activities,
            "imaging": ActivityTemplate(name="imaging", color="#ec4899"),
        },
    )
    assert default_activity_color("imaging", sc_with_color, scen_with_color) == "#ec4899"
    assert default_activity_color("imaging", sc_with_color, stub.scenario) == "#06b6d4"
    assert default_activity_color("imaging", stub.spacecraft, stub.scenario) == ACTIVITY_COLORS["imaging"]

    custom_a = default_activity_color("brand_new_custom_activity")
    custom_b = default_activity_color("brand_new_custom_activity")
    assert custom_a == custom_b
    assert custom_a not in {"#94a3b8", "#64748b", "#0f172a"}


def test_display_color_series_precedence(
    make_stub_result: Callable[..., SimulationResult],
) -> None:
    """Verify dead > event color > standby > default_activity_color precedence and half-open event bounds."""
    base = make_stub_result(
        time_sec=np.array([0.0, 60.0, 120.0, 180.0, 240.0]),
        activities=["charging", "charging", "imaging", "imaging", "imaging"],
        in_eclipse=[False, True, True, False, False],
        breach_min=4.0,
    )
    ev1 = ResolvedEvent(
        activity="imaging",
        label="Pass 1",
        start_sec=120.0,
        end_sec=180.0,
        pointing="nadir",
        boresight="camera",
        off_sun_deg=0.0,
        component_modes={},
        explicit_components=set(),
        color="#ec4899",
    )
    ev2 = ResolvedEvent(
        activity="imaging",
        label="Pass 2",
        start_sec=180.0,
        end_sec=300.0,
        pointing="nadir",
        boresight="camera",
        off_sun_deg=0.0,
        component_modes={},
        explicit_components=set(),
        color=None,
    )
    res = dataclasses.replace(base, resolved_events=[ev1, ev2])
    colors = display_color_series(res)
    assert colors == [
        ACTIVITY_COLORS["charging"],            # t=0: sunlit charging
        ACTIVITY_COLORS["standby"],             # t=60: eclipsed default -> standby
        "#ec4899",                              # t=120: active ev1 with custom color
        ACTIVITY_COLORS["imaging"],             # t=180: ev2 starts (half-open ev1 ended), color=None -> activity color
        ACTIVITY_COLORS["dead (low battery)"],  # t=240: breached at 4.0 min -> ALWAYS dead color
    ]
