"""Integration tests for the basanova CLI entry points, stdout reports, and file exports."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from basanova.cli import build_parser, main as cli_main

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_cli_generates_plots_csv_and_verify_outputs(
    spacecraft_yaml: Path,
    scenarios_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify single-scenario CLI creates valid PNG/CSV artifacts, prints summary, and runs --verify."""
    plot_out = tmp_path / "easy_plot.png"
    csv_out = tmp_path / "easy_telemetry.csv"
    rc = cli_main(
        [
            "--spacecraft",
            str(spacecraft_yaml),
            "--scenario",
            str(scenarios_dir / "easy.yaml"),
            "--orbits",
            "1",
            "--output",
            str(plot_out),
            "--csv",
            str(csv_out),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr().out
    assert "B.A.S.A. NOVA SIMULATION SUMMARY" in captured
    assert "HEALTHY (PASS)" in captured

    # Verify genuine PNG signature (not just non-empty bytes) and parsed CSV schema/rows
    assert plot_out.exists() and plot_out.stat().st_size > 10_000
    assert plot_out.read_bytes()[:8] == PNG_MAGIC
    assert csv_out.exists() and csv_out.stat().st_size > 1_000
    csv_df = pd.read_csv(csv_out)
    assert len(csv_df) > 500
    assert {"time_sec", "battery_soc_pct", "solar_power_w", "total_load_w"}.issubset(csv_df.columns)

    # Verify --verify prints PASS report and saves a valid PNG when --output is provided
    verify_plot = tmp_path / "basic_verified.png"
    rc_verify = cli_main(["--spacecraft", str(spacecraft_yaml), "--verify", "--output", str(verify_plot)])
    assert rc_verify == 0
    verify_out = capsys.readouterr().out
    assert "HAND-CALCULATION VERIFICATION BENCHMARK [PASS]" in verify_out
    assert verify_plot.exists() and verify_plot.read_bytes()[:8] == PNG_MAGIC


def test_cli_multi_scenario_comparison_and_dead_verdict(
    spacecraft_yaml: Path,
    scenarios_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify multi-scenario CLI generates individual PNGs, scenario_comparison.png, and DEAD report lines."""
    rc = cli_main(
        [
            "--spacecraft",
            str(spacecraft_yaml),
            "--scenario",
            str(scenarios_dir / "easy.yaml"),
            str(scenarios_dir / "too_much.yaml"),
            "--orbits",
            "2",
            "--initial-soc",
            "45",
            "--output",
            str(tmp_path),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "HEALTHY (PASS)" in out
    assert "DEAD - LIMIT BROKEN (FAIL)" in out
    assert "first crossed <" in out

    # Individual scenario plots and the multi-scenario comparison overlay must all be valid PNGs
    for filename in ("easy.png", "too_much.png", "scenario_comparison.png"):
        png_path = tmp_path / filename
        assert png_path.exists() and png_path.stat().st_size > 10_000
        assert png_path.read_bytes()[:8] == PNG_MAGIC


def test_cli_exports_viz_html_and_vizard_bin(spacecraft_yaml: Path, scenarios_dir: Path, tmp_path: Path) -> None:
    """Verify CLI exports standalone 3D HTML visualizer content and native Basilisk Vizard .bin files."""
    html_out = tmp_path / "viz3d.html"
    bin_out = tmp_path / "vizard_sim.bin"
    rc = cli_main(
        [
            "--spacecraft",
            str(spacecraft_yaml),
            "--scenario",
            str(scenarios_dir / "easy.yaml"),
            "--orbits",
            "1",
            "--inclination-deg",
            "51.6",
            "--no-plot",
            "--viz-html",
            str(html_out),
            "--vizard-bin",
            str(bin_out),
        ]
    )
    assert rc == 0
    assert html_out.exists() and html_out.stat().st_size > 20_000
    html_text = html_out.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_text
    assert "canvas3d" in html_text
    assert "requestAnimationFrame" in html_text
    assert bin_out.exists() and bin_out.stat().st_size > 10_000


def test_cli_capacity_sweep(
    spacecraft_yaml: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify CLI --capacity-sweep executes cleanly and prints the formatted sweep summary table."""
    rc = cli_main(
        [
            "--spacecraft",
            str(spacecraft_yaml),
            "--capacity-sweep",
            "--max-passes",
            "4",
            "--orbits",
            "2",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "PASS CAPACITY SWEEP" in out
    assert "Max sustainable passes/orbit" in out


def test_cli_boolean_negation_multi_scenario_guards_and_error_exits(
    spacecraft_yaml: Path,
    scenarios_dir: Path,
    tmp_path: Path,
) -> None:
    """Verify BooleanOptionalAction flags, missing-scenario error, single-export guards, and missing file exit."""
    parser = build_parser()
    parsed = parser.parse_args(["--no-halt-on-breach", "--no-auto-slew"])
    assert parsed.halt_on_breach is False
    assert parsed.auto_slew is False

    # Omitting --scenario without --verify or --capacity-sweep must exit with parser error code 2
    with pytest.raises(SystemExit) as missing_arg_exc:
        cli_main(["--spacecraft", str(spacecraft_yaml), "--no-plot"])
    assert missing_arg_exc.value.code == 2

    # Single-scenario-only export flags must be rejected when multiple scenarios are passed
    for flag, out_file in (
        ("--csv", tmp_path / "multi.csv"),
        ("--viz-html", tmp_path / "multi.html"),
        ("--vizard-bin", tmp_path / "multi.bin"),
    ):
        with pytest.raises(SystemExit) as exc_info:
            cli_main(
                [
                    "--spacecraft",
                    str(spacecraft_yaml),
                    "--scenario",
                    str(scenarios_dir / "basic.yaml"),
                    str(scenarios_dir / "easy.yaml"),
                    "--no-plot",
                    flag,
                    str(out_file),
                ]
            )
        assert exc_info.value.code == 2

    # Missing scenario file returns clean exit code 2 without an unhandled traceback
    rc_missing = cli_main(
        [
            "--spacecraft",
            str(spacecraft_yaml),
            "--scenario",
            str(tmp_path / "does_not_exist.yaml"),
            "--no-plot",
        ]
    )
    assert rc_missing == 2
