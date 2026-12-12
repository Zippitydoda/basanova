"""Command-line interface for running and verifying B.A.S.A. Nova spacecraft power simulations."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .capacity import CapacitySweepConfig, format_capacity_sweep_report, run_pass_capacity_sweep
from .models import OrbitSpec, SpacecraftConfig, load_scenario, load_spacecraft
from .paths import default_spacecraft_path, scenarios_dir
from .results import SimulationOverrides, SimulationResult
from .verification import format_verification_report, verify_constant_load_single_orbit


def _load_plotting():
    """Import Matplotlib plotting helpers lazily so headless core installs work without [ui]."""
    try:
        from . import plotting  # pylint: disable=import-outside-toplevel
    except ImportError as exc:
        raise RuntimeError(
            'Plotting requires UI extras. Install them with: pip install -e ".[ui]"'
        ) from exc
    return plotting


def format_summary_report(result: SimulationResult) -> str:
    """Format a multi-line CLI telemetry and health verdict report for one simulation run."""
    summary = result.summary
    capacity_wh = result.spacecraft.battery.capacity_wh
    initial_energy_wh = capacity_wh * summary.initial_soc_pct / 100.0
    final_energy_wh = capacity_wh * summary.final_soc_pct / 100.0
    margin_per_orbit = summary.net_energy_generated_minus_load_wh / summary.num_orbits
    health_label = "HEALTHY (PASS)" if summary.healthy else "DEAD - LIMIT BROKEN (FAIL)"
    power_positive_label = "YES (Power Positive)" if summary.power_positive else "NO (Net Energy Deficit)"
    breach_label = (
        f"Yes, first crossed <{summary.min_soc_limit_pct:.1f}% at t = {summary.first_breach_time_min:.2f} min"
        if summary.limit_broken and summary.first_breach_time_min is not None
        else f"No (stayed >= {summary.min_soc_limit_pct:.1f}% entire mission)"
    )

    lines = [
        "=" * 72,
        f"B.A.S.A. NOVA SIMULATION SUMMARY — {summary.scenario_name}",
        "=" * 72,
        f"Spacecraft              : {summary.spacecraft_name} ({result.spacecraft.mass_kg:.0f} kg)",
        (
            f"Orbit                   : {summary.altitude_km:.1f} km circular | "
            f"Period: {summary.orbital_period_min:.2f} min | Orbits: {summary.num_orbits:g}"
        ),
        (
            f"Sunlight / Eclipse      : {summary.sunlight_fraction * 100:.1f}% sunlight | "
            f"{summary.eclipse_duration_min_per_orbit:.2f} min eclipse/orbit"
        ),
        f"Solar Array             : Max {result.spacecraft.solar_array.max_power_w:.0f} W (3D cosine loss)",
        "-" * 72,
        f"Initial Battery SoC     : {summary.initial_soc_pct:.2f}% ({initial_energy_wh:.1f} Wh)",
        (
            f"Final Battery SoC       : {summary.final_soc_pct:.2f}% "
            f"({final_energy_wh:.1f} Wh, {summary.net_soc_change_pct:+.2f}%)"
        ),
        f"Lowest Battery SoC      : {summary.min_soc_pct:.2f}% (reached at t = {summary.min_soc_time_min:.2f} min)",
        f"Highest Battery SoC     : {summary.max_soc_pct:.2f}%",
        f"Limit Broken (<{summary.min_soc_limit_pct:.0f}%)     : {breach_label}",
        "-" * 72,
        (
            f"Total Solar Generated   : {summary.total_energy_generated_wh:.2f} Wh "
            f"(avg {summary.avg_solar_power_w:.1f} W, peak {summary.peak_solar_power_w:.1f} W)"
        ),
        (
            f"Total Load Consumed     : {summary.total_energy_consumed_wh:.2f} Wh "
            f"(avg {summary.avg_load_power_w:.1f} W, peak {summary.peak_load_power_w:.1f} W)"
        ),
        (
            f"Unclamped Energy Margin : {summary.net_energy_generated_minus_load_wh:+.2f} Wh "
            f"({margin_per_orbit:+.2f} Wh/orbit)"
        ),
        f"Power Positive?         : {power_positive_label}",
        f"Overall Verdict         : {health_label}",
        "=" * 72,
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build and return the argument parser for ``basanova`` CLI invocations."""
    parser = argparse.ArgumentParser(
        prog="basanova",
        description=(
            "B.A.S.A. Nova — Simulate a satellite electrical power system in orbit using Basilisk (BSK) "
            "and evaluate whether the battery stays healthy."
        ),
    )
    parser.add_argument(
        "-s",
        "--spacecraft",
        default=None,
        help="Path to spacecraft YAML/JSON definition file (default: configs/spacecraft.yaml)",
    )
    parser.add_argument(
        "-c",
        "--scenario",
        nargs="+",
        help="One or more scenario YAML/JSON files to simulate (supply multiple to compare)",
    )
    parser.add_argument(
        "--altitude-km",
        type=float,
        default=None,
        help="Override orbital altitude in km (e.g., 500, 800)",
    )
    parser.add_argument(
        "--inclination-deg",
        type=float,
        default=None,
        help="Override orbital inclination in degrees (e.g., 0 equatorial, 51.6 ISS, 97.4 SSO)",
    )
    parser.add_argument(
        "--raan-deg",
        type=float,
        default=None,
        help="Override right ascension of ascending node (RAAN) in degrees (90 = dawn-dusk plane)",
    )
    parser.add_argument(
        "--initial-soc",
        type=float,
        default=None,
        help="Override initial battery state of charge in percent (0-100)",
    )
    parser.add_argument(
        "--orbits",
        type=float,
        default=None,
        help="Override number of orbits to simulate",
    )
    parser.add_argument(
        "--capacity-sweep",
        action="store_true",
        help="Sweep 0..N imaging+processing+downlink cycles/orbit to find max sustainable capacity",
    )
    parser.add_argument(
        "--max-passes",
        type=int,
        default=6,
        help="Maximum passes/orbit to test with --capacity-sweep (default: 6)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output PNG path (or output directory when running multiple scenarios). Default: outputs/<scenario>.png",
    )
    parser.add_argument("--no-plot", action="store_true", help="Skip saving plot files")
    parser.add_argument("--show", action="store_true", help="Display interactive Matplotlib plot window")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run closed-form hand-calculation benchmark against configs/scenarios/basic.yaml",
    )
    return parser


def _run_scenarios(spacecraft_cfg: SpacecraftConfig, args: argparse.Namespace) -> None:
    from .simulation import run_simulation  # pylint: disable=import-outside-toplevel

    single = len(args.scenario) == 1
    results: list[SimulationResult] = []
    for scenario_file in args.scenario:
        result = run_simulation(
            spacecraft_cfg,
            load_scenario(scenario_file),
            overrides=SimulationOverrides(
                altitude_km=args.altitude_km,
                inclination_deg=args.inclination_deg,
                raan_deg=args.raan_deg,
                initial_soc_pct=args.initial_soc,
                num_orbits=args.orbits,
            ),
        )
        results.append(result)
        print(format_summary_report(result))
        print()

        if not args.no_plot:
            plot_path = (
                Path(args.output)
                if single and args.output
                else (Path(args.output) if args.output else Path("outputs")) / f"{Path(scenario_file).stem}.png"
            )
            _load_plotting().plot_simulation_result(result, output_path=plot_path, show=args.show and single)
            print(f"Saved telemetry plot: {plot_path}")

    if not single and not args.no_plot:
        comparison_path = (Path(args.output) if args.output else Path("outputs")) / "scenario_comparison.png"
        _load_plotting().plot_scenario_comparison(results, output_path=comparison_path, show=args.show)
        print(f"Saved multi-scenario comparison plot: {comparison_path}")


def _execute_cli(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    spacecraft_path = args.spacecraft if args.spacecraft is not None else default_spacecraft_path()
    spacecraft_cfg = load_spacecraft(spacecraft_path)

    if args.verify:
        scenario_path = args.scenario[0] if args.scenario else scenarios_dir() / "basic.yaml"
        benchmark, result = verify_constant_load_single_orbit(spacecraft_cfg, load_scenario(scenario_path))
        print(format_verification_report(benchmark))
        if not args.no_plot:
            output_file = (
                Path(args.output) if args.output else Path("outputs") / f"{Path(scenario_path).stem}_verified.png"
            )
            _load_plotting().plot_simulation_result(result, output_path=output_file, show=args.show)
            print(f"Saved verification plot to: {output_file}")
        return 0 if benchmark.passed else 1

    if args.capacity_sweep:
        sweep = run_pass_capacity_sweep(
            spacecraft_cfg,
            CapacitySweepConfig(
                orbit=OrbitSpec(
                    altitude_km=args.altitude_km if args.altitude_km is not None else 500.0,
                    inclination_deg=args.inclination_deg if args.inclination_deg is not None else 0.0,
                    raan_deg=args.raan_deg if args.raan_deg is not None else 0.0,
                    num_orbits=args.orbits if args.orbits is not None else 3.0,
                    time_step_sec=10.0,
                ),
                initial_soc_pct=args.initial_soc,
                max_passes=args.max_passes,
            ),
        )
        print(format_capacity_sweep_report(sweep))
        return 0

    if not args.scenario:
        parser.error("Please provide --scenario <file.yaml> (or --verify / --capacity-sweep).")

    _run_scenarios(spacecraft_cfg, args)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Execute the basanova CLI command and return process exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _execute_cli(parser, args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
