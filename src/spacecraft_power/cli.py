"""Command-line interface for running and verifying Basilisk spacecraft power simulations."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .capacity import format_capacity_sweep_report, run_pass_capacity_sweep
from .models import VALID_SOLAR_MODES, load_scenario, load_spacecraft
from .plotting import plot_scenario_comparison, plot_simulation_result
from .simulation import SimulationResult, run_simulation
from .telemetry_utils import export_timeseries_csv
from .verification import format_verification_report, verify_constant_load_single_orbit
from .visualizer import save_3d_visualizer_html


def format_summary_report(res: SimulationResult) -> str:
    s = res.summary
    health_str = "HEALTHY (PASS)" if s.healthy else "DEAD - LIMIT BROKEN (FAIL)"
    ppos_str = "YES (Power Positive)" if s.power_positive else "NO (Net Energy Deficit)"
    breach_str = (
        f"Yes, first crossed <{s.min_soc_limit_pct:.1f}% at t = {s.first_breach_time_min:.2f} min"
        if s.limit_broken and s.first_breach_time_min is not None
        else f"No (stayed >= {s.min_soc_limit_pct:.1f}% entire mission)"
    )

    lines = [
        "=" * 72,
        f"SPACECRAFT POWER SIMULATION SUMMARY — {s.scenario_name}",
        "=" * 72,
        f"Spacecraft              : {s.spacecraft_name} ({res.spacecraft.mass_kg:.0f} kg)",
        f"Orbit                   : {s.altitude_km:.1f} km circular | Period: {s.orbital_period_min:.2f} min | Orbits: {s.num_orbits:g}",
        f"Sunlight / Eclipse      : {s.sunlight_fraction*100:.1f}% sunlight | {s.eclipse_duration_min_per_orbit:.2f} min eclipse/orbit",
        f"Solar Array Model       : {s.solar_mode} (Max {res.spacecraft.solar_array.max_power_w:.0f} W)",
        "-" * 72,
        f"Initial Battery SoC     : {s.initial_soc_pct:.2f}% ({res.spacecraft.battery.capacity_wh * s.initial_soc_pct / 100.0:.1f} Wh)",
        f"Final Battery SoC       : {s.final_soc_pct:.2f}% ({res.spacecraft.battery.capacity_wh * s.final_soc_pct / 100.0:.1f} Wh, {s.net_soc_change_pct:+.2f}%)",
        f"Lowest Battery SoC      : {s.min_soc_pct:.2f}% (reached at t = {s.min_soc_time_min:.2f} min)",
        f"Highest Battery SoC     : {s.max_soc_pct:.2f}%",
        f"Limit Broken (<{s.min_soc_limit_pct:.0f}%)     : {breach_str}",
        "-" * 72,
        f"Total Solar Generated   : {s.total_energy_generated_wh:.2f} Wh (avg {s.avg_solar_power_w:.1f} W, peak {s.peak_solar_power_w:.1f} W)",
        f"Total Load Consumed     : {s.total_energy_consumed_wh:.2f} Wh (avg {s.avg_load_power_w:.1f} W, peak {s.peak_load_power_w:.1f} W)",
        f"Unclamped Energy Margin : {s.net_energy_generated_minus_load_wh:+.2f} Wh ({s.net_energy_generated_minus_load_wh / s.num_orbits:+.2f} Wh/orbit)",
        f"Power Positive?         : {ppos_str}",
        f"Overall Verdict         : {health_str}",
        "=" * 72,
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spacecraft-power",
        description=(
            "Simulate a satellite electrical power system in orbit using Basilisk (BSK) "
            "and evaluate whether the battery stays healthy."
        ),
    )
    parser.add_argument(
        "-s",
        "--spacecraft",
        default="configs/spacecraft.yaml",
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
        "--solar-mode",
        choices=sorted(VALID_SOLAR_MODES),
        default=None,
        help="Override off-sun solar array model: cosine_3d, fixed_fraction, or zero_off_sun",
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
        "--halt-on-breach",
        action="store_true",
        help="Shut down all bus loads and disconnect solar array once battery drops below survival limit",
    )
    parser.add_argument(
        "--auto-slew",
        action="store_true",
        help="Automatically insert transition slews between pointing changes in free schedule gaps",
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
    parser.add_argument(
        "--csv",
        default=None,
        help="Optional path to export full simulation telemetry as CSV",
    )
    parser.add_argument(
        "--viz-html",
        default=None,
        help="Optional path to export Stage 3 interactive 3D orbit visualizer as standalone HTML",
    )
    parser.add_argument(
        "--vizard-bin",
        default=None,
        help="Optional path (.bin) to export native Basilisk Vizard 3D playback binary",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip saving plot files",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display interactive Matplotlib plot window",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run closed-form hand-calculation benchmark against configs/scenarios/basic.yaml",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    sc_cfg = load_spacecraft(args.spacecraft)

    if args.verify:
        scen_path = args.scenario[0] if args.scenario else "configs/scenarios/basic.yaml"
        scen_cfg = load_scenario(scen_path)
        bench, sim_res = verify_constant_load_single_orbit(sc_cfg, scen_cfg)
        print(format_verification_report(bench))
        if not args.no_plot:
            out_file = Path(args.output) if args.output else Path("outputs") / f"{Path(scen_path).stem}_verified.png"
            plot_simulation_result(sim_res, output_path=out_file, show=args.show)
            print(f"Saved verification plot to: {out_file}")
        return 0 if bench.passed else 1

    if args.capacity_sweep:
        sweep = run_pass_capacity_sweep(
            sc_cfg,
            altitude_km=args.altitude_km if args.altitude_km is not None else 500.0,
            inclination_deg=args.inclination_deg if args.inclination_deg is not None else 0.0,
            raan_deg=args.raan_deg if args.raan_deg is not None else 0.0,
            solar_mode=args.solar_mode if args.solar_mode is not None else "cosine_3d",
            initial_soc_pct=args.initial_soc,
            num_orbits=args.orbits if args.orbits is not None else 3.0,
            max_passes=args.max_passes,
        )
        print(format_capacity_sweep_report(sweep))
        return 0

    if not args.scenario:
        parser.error("Please provide --scenario <file.yaml> (or --verify / --capacity-sweep).")

    results: list[SimulationResult] = []
    for scen_file in args.scenario:
        scen_cfg = load_scenario(scen_file)
        res = run_simulation(
            sc_cfg,
            scen_cfg,
            altitude_km=args.altitude_km,
            inclination_deg=args.inclination_deg,
            raan_deg=args.raan_deg,
            solar_mode=args.solar_mode,
            initial_soc_pct=args.initial_soc,
            num_orbits=args.orbits,
            halt_on_breach=True if args.halt_on_breach else None,
            auto_slew=True if args.auto_slew else None,
            vizard_save_path=args.vizard_bin if len(args.scenario) == 1 else None,
        )
        results.append(res)
        print(format_summary_report(res))
        print()

        if not args.no_plot:
            if len(args.scenario) == 1 and args.output:
                plot_path = Path(args.output)
            else:
                out_dir = Path(args.output) if args.output else Path("outputs")
                plot_path = out_dir / f"{Path(scen_file).stem}.png"
            plot_simulation_result(res, output_path=plot_path, show=args.show and len(args.scenario) == 1)
            print(f"Saved telemetry plot: {plot_path}")

        if args.csv and len(args.scenario) == 1:
            csv_out = export_timeseries_csv(res, args.csv)
            print(f"Exported CSV telemetry: {csv_out}")

        if args.viz_html and len(args.scenario) == 1:
            html_out = save_3d_visualizer_html(res, args.viz_html, animate=True)
            print(f"Saved 3D interactive HTML visualizer: {html_out}")

        if args.vizard_bin and len(args.scenario) == 1:
            print(f"Saved Basilisk Vizard binary: {args.vizard_bin}")

    if len(results) > 1 and not args.no_plot:
        out_dir = Path(args.output) if args.output else Path("outputs")
        comp_path = out_dir / "scenario_comparison.png"
        plot_scenario_comparison(results, output_path=comp_path, show=args.show)
        print(f"Saved multi-scenario comparison plot: {comp_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
