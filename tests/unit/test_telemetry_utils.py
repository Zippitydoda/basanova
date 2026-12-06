"""Unit tests for CSV formula sanitization and activity display labels."""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
from pathlib import Path

from spacecraft_power.models import ScenarioConfig, SpacecraftConfig
from spacecraft_power.simulation import run_simulation
from spacecraft_power.telemetry_utils import (
    display_activity_label,
    export_timeseries_csv,
    sanitize_csv_cell,
)


def test_csv_formula_sanitization(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
    tmp_path: Path,
) -> None:
    """Verify formula-triggering strings are neutralized in CSV exports while numbers stay numeric."""
    assert sanitize_csv_cell("=CMD|'/C calc'!A0") == "'=CMD|'/C calc'!A0"
    assert sanitize_csv_cell("+1+1") == "'+1+1"
    assert sanitize_csv_cell("-1+1") == "'-1+1"
    assert sanitize_csv_cell("@SUM(A1)") == "'@SUM(A1)"
    assert sanitize_csv_cell(-50.0) == -50.0

    # Inject a formula-prefixed activity name to verify end-to-end CSV export protection (CWE-1236)
    basic = load_preset("basic")
    evil_act = dataclasses.replace(spacecraft_cfg.activities["charging"], name="=1+1")
    sc_evil = dataclasses.replace(spacecraft_cfg, activities={**spacecraft_cfg.activities, "=1+1": evil_act})
    scen_evil = dataclasses.replace(basic, default_activity="=1+1")
    res = run_simulation(sc_evil, scen_evil)

    csv_path = export_timeseries_csv(res, tmp_path / "safe.csv")
    csv_text = csv_path.read_text(encoding="utf-8")
    assert "'=1+1" in csv_text
    assert ",-50.0," in csv_text  # Negative numeric net power must remain unquoted


def test_display_activity_label_states() -> None:
    """Verify user-facing label overrides for eclipse standby and low-battery dead states."""
    assert display_activity_label("charging", in_eclipse=False) == "charging"
    assert display_activity_label("charging", in_eclipse=True) == "eclipse standby"
    assert display_activity_label("downlinking", in_eclipse=True) == "downlinking"
    assert display_activity_label("charging", in_eclipse=False, is_dead=True) == "dead (low battery)"
    assert display_activity_label("imaging", in_eclipse=True, is_dead=True) == "dead (low battery)"
