"""Pass-capacity and duty-cycle sweep analysis for spacecraft mission sizing."""

from __future__ import annotations

from dataclasses import dataclass, field

from .constants import compute_orbit_parameters
from .models import OrbitSpec, ScenarioConfig, ScheduledEvent, SpacecraftConfig


ORBIT_CYCLE_MARGIN_MIN = 1.0


def usable_orbit_min(period_min: float) -> float:
    """Return usable per-orbit schedule window (minutes) after reserving buffer margin."""
    return period_min - ORBIT_CYCLE_MARGIN_MIN


@dataclass(frozen=True)
class PassActivityNames:
    """Activity template names used to construct per-orbit pass-capacity cycles."""

    default: str = "charging"
    slew: str = "slew_slow"
    imaging: str = "imaging"
    processing: str = "processing"
    downlink: str = "downlinking"


@dataclass(frozen=True)
class PassTimingSpec:
    """Duration (in minutes) for each phase of an imaging+processing+downlink cycle."""

    imaging_min: float = 4.0
    processing_min: float = 5.0
    downlink_min: float = 5.0
    slew_min: float = 1.0

    @property
    def cycle_duration_min(self) -> float:
        """Total duration (minutes) of one full slew+imaging+processing+downlink pass cycle."""
        return 4.0 * self.slew_min + self.imaging_min + self.processing_min + self.downlink_min


@dataclass(frozen=True)
class CapacitySweepConfig:
    """Configuration options controlling a per-orbit pass-capacity sweep."""

    orbit: OrbitSpec = field(default_factory=lambda: OrbitSpec(num_orbits=3.0, time_step_sec=10.0))
    initial_soc_pct: float | None = None
    max_passes: int = 6
    auto_eclipse_heaters: bool = True
    timing: PassTimingSpec = field(default_factory=PassTimingSpec)
    activities: PassActivityNames = field(default_factory=PassActivityNames)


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
    orbital_period_min: float
    sunlight_min_per_orbit: float
    eclipse_min_per_orbit: float
    num_orbits: float
    points: list[PassSweepPoint]
    quiet_orbit_recovers: bool
    max_healthy_passes: int
    max_sustainable_passes: int
    first_failing_passes: int | None


def _build_single_cycle_sequence(
    pass_num: int,
    timing: PassTimingSpec,
    names: PassActivityNames,
) -> list[tuple[str, float, str]]:
    return [
        (names.slew, timing.slew_min, f"Slew to target {pass_num}"),
        (names.imaging, timing.imaging_min, f"Imaging {pass_num}"),
        (names.slew, timing.slew_min, f"Slew to sun {pass_num}a"),
        (names.processing, timing.processing_min, f"Processing {pass_num}"),
        (names.slew, timing.slew_min, f"Slew to GS {pass_num}"),
        (names.downlink, timing.downlink_min, f"Downlink {pass_num}"),
        (names.slew, timing.slew_min, f"Slew to sun {pass_num}b"),
    ]


def build_pass_cycle_events(
    num_passes: int,
    period_min: float,
    *,
    timing: PassTimingSpec | None = None,
    activities: PassActivityNames | None = None,
) -> list[ScheduledEvent] | None:
    """Build ``num_passes`` evenly spaced imaging+processing+downlink cycles per orbit.

    Returns ``None`` if ``num_passes`` cycles cannot fit within one orbital period.
    """
    if num_passes <= 0:
        return []

    effective_timing = timing or PassTimingSpec()
    names = activities or PassActivityNames()
    cycle_min = effective_timing.cycle_duration_min
    usable_min = usable_orbit_min(period_min)
    if cycle_min <= 0.0 or num_passes * cycle_min > usable_min:
        return None

    spacing_min = (usable_min - num_passes * cycle_min) / num_passes
    events: list[ScheduledEvent] = []
    cursor_min = 0.5

    for idx in range(num_passes):
        for activity_name, duration_min, label in _build_single_cycle_sequence(
            idx + 1, effective_timing, names
        ):
            if duration_min <= 0.0:
                continue
            events.append(
                ScheduledEvent(
                    activity=activity_name,
                    start_sec=round(cursor_min * 60.0, 3),
                    duration_sec=round(duration_min * 60.0, 3),
                    orbit="all",
                    label=label,
                )
            )
            cursor_min += duration_min
        cursor_min += spacing_min

    return events


def _evaluate_sweep_point(
    spacecraft_cfg: SpacecraftConfig,
    sweep_cfg: CapacitySweepConfig,
    num_passes: int,
    period_min: float,
    initial_soc_pct: float,
) -> tuple[PassSweepPoint, float, float] | None:
    from .simulation import run_simulation  # pylint: disable=import-outside-toplevel

    events = build_pass_cycle_events(
        num_passes,
        period_min,
        timing=sweep_cfg.timing,
        activities=sweep_cfg.activities,
    )
    if events is None:
        return None

    scenario = ScenarioConfig(
        name=f"Capacity Sweep ({num_passes} passes/orbit)",
        description="Automated per-orbit pass capacity sweep.",
        orbit=sweep_cfg.orbit,
        default_activity=sweep_cfg.activities.default,
        initial_soc_pct=initial_soc_pct,
        auto_eclipse_heaters=sweep_cfg.auto_eclipse_heaters,
        events=events,
    )
    summary = run_simulation(spacecraft_cfg, scenario).summary
    point = PassSweepPoint(
        passes_per_orbit=num_passes,
        healthy=summary.healthy,
        power_positive=summary.power_positive,
        min_soc_pct=summary.min_soc_pct,
        final_soc_pct=summary.final_soc_pct,
        margin_wh_per_orbit=summary.net_energy_generated_minus_load_wh / summary.num_orbits,
        first_breach_time_min=summary.first_breach_time_min,
    )
    return point, summary.sunlight_fraction * period_min, summary.eclipse_duration_min_per_orbit


def _aggregate_sweep_results(
    sweep_cfg: CapacitySweepConfig,
    points: list[PassSweepPoint],
    period_min: float,
    orbit_lighting_min: tuple[float, float],
) -> CapacitySweepResult:
    sunlight_min, eclipse_min = orbit_lighting_min
    healthy_counts = [point.passes_per_orbit for point in points if point.healthy]
    sustainable_counts = [point.passes_per_orbit for point in points if point.healthy and point.power_positive]
    failing_counts = [point.passes_per_orbit for point in points if not point.healthy]

    return CapacitySweepResult(
        altitude_km=float(sweep_cfg.orbit.altitude_km),
        inclination_deg=float(sweep_cfg.orbit.inclination_deg),
        raan_deg=float(sweep_cfg.orbit.raan_deg),
        orbital_period_min=period_min,
        sunlight_min_per_orbit=sunlight_min,
        eclipse_min_per_orbit=eclipse_min,
        num_orbits=float(sweep_cfg.orbit.num_orbits),
        points=points,
        quiet_orbit_recovers=bool(points and points[0].healthy and points[0].power_positive),
        max_healthy_passes=max(healthy_counts) if healthy_counts else 0,
        max_sustainable_passes=max(sustainable_counts) if sustainable_counts else 0,
        first_failing_passes=failing_counts[0] if failing_counts else None,
    )


def _validate_sweep_activities(
    spacecraft_cfg: SpacecraftConfig,
    sweep_cfg: CapacitySweepConfig,
) -> None:
    names = sweep_cfg.activities
    required_acts = [names.default, names.imaging, names.processing, names.downlink]
    if sweep_cfg.timing.slew_min > 0.0:
        required_acts.append(names.slew)
    missing_acts = [act for act in required_acts if act not in spacecraft_cfg.activities]
    if missing_acts:
        raise ValueError(
            "Capacity sweep requires spacecraft activity templates that are missing: "
            + ", ".join(missing_acts)
        )


def run_pass_capacity_sweep(
    spacecraft_cfg: SpacecraftConfig,
    config: CapacitySweepConfig | None = None,
) -> CapacitySweepResult:
    """Sweep 0..max_passes imaging+processing+downlink cycles per orbit and summarize feasibility."""
    sweep_cfg = config or CapacitySweepConfig()
    _validate_sweep_activities(spacecraft_cfg, sweep_cfg)

    _, _, _, period_sec, _ = compute_orbit_parameters(
        altitude_km=sweep_cfg.orbit.altitude_km,
        inclination_deg=sweep_cfg.orbit.inclination_deg,
        raan_deg=sweep_cfg.orbit.raan_deg,
    )
    period_min = period_sec / 60.0
    initial_soc_pct = (
        float(sweep_cfg.initial_soc_pct)
        if sweep_cfg.initial_soc_pct is not None
        else float(spacecraft_cfg.battery.default_initial_soc_pct)
    )

    points: list[PassSweepPoint] = []
    orbit_lighting_min = (period_min, 0.0)
    for num_passes in range(0, max(0, int(sweep_cfg.max_passes)) + 1):
        evaluated = _evaluate_sweep_point(spacecraft_cfg, sweep_cfg, num_passes, period_min, initial_soc_pct)
        if evaluated is None:
            break
        point, point_sun_min, point_eclipse_min = evaluated
        if num_passes == 0:
            orbit_lighting_min = (point_sun_min, point_eclipse_min)
        points.append(point)

    return _aggregate_sweep_results(sweep_cfg, points, period_min, orbit_lighting_min)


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
        f"Window: {sweep.num_orbits:g} orbits | 3D cosine loss",
        "-" * 78,
        header,
        "-" * 78,
    ]
    for point in sweep.points:
        verdict = "HEALTHY" if point.healthy else "DEAD"
        power_positive_label = "YES" if point.power_positive else "NO"
        breach = f"{point.first_breach_time_min:.1f} min" if point.first_breach_time_min is not None else "-"
        lines.append(
            f"{point.passes_per_orbit:>10}  {verdict:<8}  {power_positive_label:<8}  "
            f"{point.min_soc_pct:>8.2f}%  {point.final_soc_pct:>9.2f}%  "
            f"{point.margin_wh_per_orbit:>+9.2f} Wh  {breach}"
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
