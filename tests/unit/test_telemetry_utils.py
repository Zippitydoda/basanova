"""Pure-Python unit tests for telemetry span/segment helpers, labels, and CWE-1236 CSV sanitization."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from basanova.simulation import SimulationResult
from basanova.telemetry_utils import (
    dead_mask_for_result,
    display_activity_label,
    display_activity_series,
    export_timeseries_csv,
    find_true_spans,
    iter_activity_segments,
    result_to_csv_bytes,
    result_to_dataframe,
    sanitize_csv_cell,
)


def test_csv_formula_sanitization_all_prefixes_and_exports(
    make_stub_result: Callable[..., SimulationResult],
    tmp_path: Path,
) -> None:
    """Verify all CWE-1236 formula triggers (=, +, -, @, tab, CR) are neutralized while numbers stay numeric."""
    # Every spreadsheet formula trigger prefix must receive a leading single quote
    assert sanitize_csv_cell("=CMD|'/C calc'!A0") == "'=CMD|'/C calc'!A0"
    assert sanitize_csv_cell("+1+1") == "'+1+1"
    assert sanitize_csv_cell("-1+1") == "'-1+1"
    assert sanitize_csv_cell("@SUM(A1)") == "'@SUM(A1)"
    assert sanitize_csv_cell("\t=1+1") == "'\t=1+1"
    assert sanitize_csv_cell("\r=1+1") == "'\r=1+1"

    # Benign strings, None, and numeric values must pass through untouched
    assert sanitize_csv_cell("charging") == "charging"
    assert sanitize_csv_cell(None) is None
    assert sanitize_csv_cell(-50.0) == -50.0
    assert sanitize_csv_cell(42) == 42

    # End-to-end DataFrame, bytes, and file CSV export without running Basilisk
    res = make_stub_result(
        time_sec=np.array([0.0, 60.0]),
        activities=["=1+1", "charging"],
        in_eclipse=[False, True],
    )
    raw_df = result_to_dataframe(res, sanitize_strings=False)
    safe_df = result_to_dataframe(res, sanitize_strings=True)
    assert raw_df.loc[0, "activity"] == "=1+1"
    assert safe_df.loc[0, "activity"] == "'=1+1"

    csv_bytes = result_to_csv_bytes(res)
    assert b"'=1+1" in csv_bytes
    assert b",-50.0," in csv_bytes  # Negative numeric net_power_w during eclipse stays unquoted

    csv_path = export_timeseries_csv(res, tmp_path / "safe.csv")
    csv_text = csv_path.read_text(encoding="utf-8")
    assert csv_text.splitlines() == csv_bytes.decode("utf-8").splitlines()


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
