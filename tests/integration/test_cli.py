"""Integration tests for the spacecraft-power CLI entry points and file exports."""

from __future__ import annotations

from pathlib import Path

import pytest

from spacecraft_power.cli import build_parser, main as cli_main


def test_cli_generates_plots_and_csv(spacecraft_yaml: Path, scenarios_dir: Path, tmp_path: Path) -> None:
    """Verify CLI runs a single scenario, saves PNG/CSV outputs, and executes --verify cleanly."""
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
    assert plot_out.exists() and plot_out.stat().st_size > 10_000
    assert csv_out.exists() and csv_out.stat().st_size > 1_000

    rc_verify = cli_main(["--spacecraft", str(spacecraft_yaml), "--verify", "--no-plot"])
    assert rc_verify == 0


def test_cli_exports_viz_html_and_vizard_bin(spacecraft_yaml: Path, scenarios_dir: Path, tmp_path: Path) -> None:
    """Verify CLI exports standalone Stage 3 3D HTML and native Basilisk Vizard .bin files."""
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
    assert bin_out.exists() and bin_out.stat().st_size > 10_000


def test_cli_capacity_sweep(spacecraft_yaml: Path) -> None:
    """Verify CLI --capacity-sweep completes cleanly and returns exit code 0."""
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


def test_cli_boolean_negation_multi_scenario_guard_and_missing_file(
    spacecraft_yaml: Path,
    scenarios_dir: Path,
    tmp_path: Path,
) -> None:
    """Verify BooleanOptionalAction flags, multi-scenario single-export rejection, and clean error exit."""
    parser = build_parser()
    parsed = parser.parse_args(["--no-halt-on-breach", "--no-auto-slew"])
    assert parsed.halt_on_breach is False
    assert parsed.auto_slew is False

    with pytest.raises(SystemExit) as exc_info:
        cli_main(
            [
                "--spacecraft",
                str(spacecraft_yaml),
                "--scenario",
                str(scenarios_dir / "basic.yaml"),
                str(scenarios_dir / "easy.yaml"),
                "--no-plot",
                "--csv",
                str(tmp_path / "multi.csv"),
            ]
        )
    assert exc_info.value.code == 2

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
