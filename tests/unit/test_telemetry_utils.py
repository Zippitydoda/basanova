"""Pure-Python unit tests for telemetry span/segment helpers and activity display labels."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from basanova.simulation import SimulationResult
from basanova.telemetry_utils import (
    dead_mask_for_result,
    display_activity_label,
    display_activity_series,
    find_true_spans,
    iter_activity_segments,
)


def test_display_activity_label_and_series_states(
    make_stub_result: Callable[..., SimulationResult],
) -> None:
    """Verify user-facing label overrides for eclipse standby, dead string passthrough, and breach timestamps."""
    assert display_activity_label("charging", in_eclipse=False) == "charging"
    assert display_activity_label("charging", in_eclipse=True) == "eclipse standby"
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
    assert display_activity_series(res_healthy) == ["charging", "eclipse standby", "downlinking"]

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
        "eclipse standby",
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
