"""Pass-capacity and duty-cycle sweep analysis for spacecraft mission sizing."""

from __future__ import annotations

from dataclasses import dataclass, field

from .models import OrbitSpec, ScenarioConfig, ScheduledEvent, SpacecraftConfig
from .simulation import compute_orbit_parameters, run_simulation


@dataclass(frozen=True)
class PassTimingSpec:
    """Duration (in minutes) for each phase of an imaging+processing+downlink cycle."""

    imaging_min: float = 4.0
    processing_min: float = 5.0
    downlink_min: float = 5.0
    slew_min: float = 1.0


@dataclass(frozen=True)
class CapacitySweepConfig:
    """Configuration options controlling a per-orbit pass-capacity sweep."""

    orbit: OrbitSpec = field(default_factory=lambda: OrbitSpec(num_orbits=3.0, time_step_sec=10.0))
    solar_mode: str = "cosine_3d"
    initial_soc_pct: float | None = None
    max_passes: int = 6
    auto_eclipse_heaters: bool = True
    timing: PassTimingSpec = field(default_factory=PassTimingSpec)


@dataclass(frozen=True)
class PassSweepPoint:
    """Summary metrics from simulating one candidate passes-per-orbit workload."""

    passes_per_orbit: int
    healthy: bool
    power_positive: bool
    min_soc_pct: float
    final_soc_pct: float
    margin_wh_per_orbit: float
    first_breach_time_min: float | None


@dataclass(frozen=True)
class CapacitySweepResult:  # pylint: disable=too-many-instance-attributes
    """Aggregated capacity-sweep findings across 0..max_passes cycles per orbit."""

    altitude_km: float
    inclination_deg: float
    raan_deg: float
    solar_mode: str
    orbital_period_min: float
    sunlight_min_per_orbit: float
    eclipse_min_per_orbit: float
    num_orbits: float
    points: list[PassSweepPoint]
    quiet_orbit_recovers: bool
    max_healthy_passes: int
    max_sustainable_passes: int
    first_failing_passes: int | None


def build_pass_cycle_events(
    num_passes: int,
    period_min: float,
    *,
    timing: PassTimingSpec | None = None,
) -> list[ScheduledEvent] | None:
    """Build ``num_passes`` evenly spaced imaging+processing+downlink cycles per orbit.

    Returns ``None`` if ``num_passes`` cycles cannot fit within one orbital period.
    """
    if num_passes <= 0:
        return []

    eff_timing = timing or PassTimingSpec()
    cycle_min = (
        4.0 * eff_timing.slew_min
        + eff_timing.imaging_min
        + eff_timing.processing_min
        + eff_timing.downlink_min
    )
    usable_min = period_min - 1.0
    if cycle_min <= 0.0 or num_passes * cycle_min > usable_min:
        return None

    spacing_min = (usable_min - num_passes * cycle_min) / num_passes
    events: list[ScheduledEvent] = []
    t_cur = 0.5

    for idx in range(num_passes):
        pass_num = idx + 1
        sequence = [
            ("slew_slow", eff_timing.slew_min, f"Slew to target {pass_num}"),
            ("imaging", eff_timing.imaging_min, f"Imaging {pass_num}"),
            ("slew_slow", eff_timing.slew_min, f"Slew to sun {pass_num}a"),
            ("processing", eff_timing.processing_min, f"Processing {pass_num}"),
            ("slew_slow", eff_timing.slew_min, f"Slew to GS {pass_num}"),
            ("downlinking", eff_timing.downlink_min, f"Downlink {pass_num}"),
            ("slew_slow", eff_timing.slew_min, f"Slew to sun {pass_num}b"),
        ]
        for act, dur_min, label in sequence:
            if dur_min <= 0.0:
                continue
            events.append(
                ScheduledEvent(
                    activity=act,
                    start_sec=round(t_cur * 60.0, 3),
                    duration_sec=round(dur_min * 60.0, 3),
                    orbit="all",
                    label=label,
                )
            )
            t_cur += dur_min
        t_cur += spacing_min

    return events


def _evaluate_sweep_point(
    spacecraft_cfg: SpacecraftConfig,
    cfg: CapacitySweepConfig,
    n_passes: int,
    period_min: float,
    eff_init_soc: float,
) -> tuple[PassSweepPoint, float, float] | None:
    events = build_pass_cycle_events(n_passes, period_min, timing=cfg.timing)
    if events is None:
        return None

    scen = ScenarioConfig(
        name=f"Capacity Sweep ({n_passes} passes/orbit)",
        description="Automated per-orbit pass capacity sweep.",
        orbit=cfg.orbit,
        default_activity="charging",
        initial_soc_pct=eff_init_soc,
        solar_mode=cfg.solar_mode,
        auto_eclipse_heaters=cfg.auto_eclipse_heaters,
        events=events,
    )
    summary = run_simulation(spacecraft_cfg, scen).summary
    point = PassSweepPoint(
        passes_per_orbit=n_passes,
        healthy=summary.healthy,
        power_positive=summary.power_positive,
        min_soc_pct=summary.min_soc_pct,
        final_soc_pct=summary.final_soc_pct,
        margin_wh_per_orbit=summary.net_energy_generated_minus_load_wh / summary.num_orbits,
        first_breach_time_min=summary.first_breach_time_min,
    )
    return point, summary.sunlight_fraction * period_min, summary.eclipse_duration_min_per_orbit


def _aggregate_sweep_results(
    cfg: CapacitySweepConfig,
    points: list[PassSweepPoint],
    period_min: float,
    sun_ecl_min: tuple[float, float],
) -> CapacitySweepResult:
    sunlight_min, eclipse_min = sun_ecl_min
    healthy_counts = [pt.passes_per_orbit for pt in points if pt.healthy]
    sustainable_counts = [pt.passes_per_orbit for pt in points if pt.healthy and pt.power_positive]
    failing_counts = [pt.passes_per_orbit for pt in points if not pt.healthy]

    return CapacitySweepResult(
        altitude_km=float(cfg.orbit.altitude_km),
        inclination_deg=float(cfg.orbit.inclination_deg),
        raan_deg=float(cfg.orbit.raan_deg),
        solar_mode=cfg.solar_mode,
        orbital_period_min=period_min,
        sunlight_min_per_orbit=sunlight_min,
        eclipse_min_per_orbit=eclipse_min,
        num_orbits=float(cfg.orbit.num_orbits),
        points=points,
        quiet_orbit_recovers=bool(points and points[0].healthy and points[0].power_positive),
        max_healthy_passes=max(healthy_counts) if healthy_counts else 0,
        max_sustainable_passes=max(sustainable_counts) if sustainable_counts else 0,
        first_failing_passes=failing_counts[0] if failing_counts else None,
    )


def run_pass_capacity_sweep(
    spacecraft_cfg: SpacecraftConfig,
    config: CapacitySweepConfig | None = None,
) -> CapacitySweepResult:
    """Sweep 0..max_passes imaging+processing+downlink cycles per orbit and summarize feasibility."""
    cfg = config or CapacitySweepConfig()
    _, _, _, period_sec, _ = compute_orbit_parameters(
        altitude_km=cfg.orbit.altitude_km,
        inclination_deg=cfg.orbit.inclination_deg,
        raan_deg=cfg.orbit.raan_deg,
    )
    period_min = period_sec / 60.0
    eff_init_soc = (
        float(cfg.initial_soc_pct)
        if cfg.initial_soc_pct is not None
        else float(spacecraft_cfg.battery.default_initial_soc_pct)
    )

    points: list[PassSweepPoint] = []
    sun_ecl_min = (period_min, 0.0)
    for n_passes in range(0, max(0, int(cfg.max_passes)) + 1):
        evaluated = _evaluate_sweep_point(spacecraft_cfg, cfg, n_passes, period_min, eff_init_soc)
        if evaluated is None:
            break
        point, point_sun_min, point_ecl_min = evaluated
        if n_passes == 0:
            sun_ecl_min = (point_sun_min, point_ecl_min)
        points.append(point)

    return _aggregate_sweep_results(cfg, points, period_min, sun_ecl_min)


def format_capacity_sweep_report(sweep: CapacitySweepResult) -> str:
    """Format a human-readable CLI summary of the pass-capacity sweep."""
    header = (
        f"{'Passes/Orb':>10}  {'Verdict':<8}  {'Power +':<8}  "
        f"{'Min SoC':>9}  {'Final SoC':>10}  {'Margin/Orb':>11}  {'Breach'}"
    )
    lines = [
        "=" * 78,
        "PASS CAPACITY SWEEP (IMAGING + PROCESSING + DOWNLINK CYCLES / ORBIT)",
        "=" * 78,
        (
            f"Orbit: {sweep.altitude_km:.0f} km, inc={sweep.inclination_deg:.1f}°, "
            f"RAAN={sweep.raan_deg:.1f}° | Period: {sweep.orbital_period_min:.2f} min "
            f"({sweep.sunlight_min_per_orbit:.1f} min sun / {sweep.eclipse_min_per_orbit:.1f} min ecl)"
        ),
        f"Solar Model: {sweep.solar_mode} | Window: {sweep.num_orbits:g} orbits",
        "-" * 78,
        header,
        "-" * 78,
    ]
    for pt in sweep.points:
        verdict = "HEALTHY" if pt.healthy else "DEAD"
        ppos = "YES" if pt.power_positive else "NO"
        breach = f"{pt.first_breach_time_min:.1f} min" if pt.first_breach_time_min is not None else "-"
        lines.append(
            f"{pt.passes_per_orbit:>10}  {verdict:<8}  {ppos:<8}  "
            f"{pt.min_soc_pct:>8.2f}%  {pt.final_soc_pct:>9.2f}%  "
            f"{pt.margin_wh_per_orbit:>+9.2f} Wh  {breach}"
        )
    lines.append("-" * 78)
    lines.append(
        f"1. Quiet orbit (0 passes) fully recovers? : {'YES' if sweep.quiet_orbit_recovers else 'NO'}"
    )
    lines.append(
        f"2. Max sustainable passes/orbit (healthy + power+): {sweep.max_sustainable_passes}"
        f" (healthy in window: {sweep.max_healthy_passes})"
    )
    fail_str = (
        f"{sweep.first_failing_passes} passes/orbit"
        if sweep.first_failing_passes is not None
        else "None in tested range"
    )
    lines.append(f"3. First scenario that kills battery (<limit)     : {fail_str}")
    lines.append("=" * 78)
    return "\n".join(lines)
