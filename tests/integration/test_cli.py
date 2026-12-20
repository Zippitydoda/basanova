"""Integration tests for the basanova CLI entry points, stdout reports, and PNG plots."""

from __future__ import annotations

from pathlib import Path

import pytest

from basanova.cli import build_parser, main as cli_main

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_cli_generates_plots_and_verify_outputs(
    spacecraft_yaml: Path,
    scenarios_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify single-scenario CLI creates valid PNG plots, prints summary, and runs --verify."""
    plot_out = tmp_path / "easy_plot.png"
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
        ]
    )
    assert rc == 0
    captured = capsys.readouterr().out
    assert "B.A.S.A. NOVA SIMULATION SUMMARY" in captured
    assert "HEALTHY (PASS)" in captured

    # Verify genuine PNG signature (not just non-empty bytes)
    assert plot_out.exists() and plot_out.stat().st_size > 10_000
    assert plot_out.read_bytes()[:8] == PNG_MAGIC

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


def test_cli_argument_parsing_and_error_exits(
    spacecraft_yaml: Path,
    tmp_path: Path,
) -> None:
    """Verify parser defaults, missing-scenario error, and missing file exit code."""
    parser = build_parser()
    parsed = parser.parse_args(["--inclination-deg", "51.6", "--raan-deg", "90"])
    assert parsed.inclination_deg == 51.6
    assert parsed.raan_deg == 90.0

    # Omitting --scenario without --verify or --capacity-sweep must exit with parser error code 2
    with pytest.raises(SystemExit) as missing_arg_exc:
        cli_main(["--spacecraft", str(spacecraft_yaml), "--no-plot"])
    assert missing_arg_exc.value.code == 2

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


def test_cli_rejects_non_finite_numeric_overrides(
    spacecraft_yaml: Path,
    scenarios_dir: Path,
) -> None:
    """Verify CLI cleanly rejects nan/inf numeric flags with exit code 2."""
    for flag, val in (("--altitude-km", "nan"), ("--orbits", "inf")):
        rc = cli_main(
            [
                "--spacecraft",
                str(spacecraft_yaml),
                "--scenario",
                str(scenarios_dir / "basic.yaml"),
                flag,
                val,
                "--no-plot",
            ]
        )
        assert rc == 2
