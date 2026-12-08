"""Pure-Python timeline expansion, 3D attitude target resolution, and auto-slew planning."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .constants import compute_orbit_parameters, iter_event_intervals
from .kinematics import circular_position_N, ground_point_N, normalize, off_sun_dcm_BN, triad_dcm_BN
from .models import ActivityTemplate, ScenarioConfig, ScheduledEvent, SpacecraftConfig


@dataclass
class ResolvedEvent:  # pylint: disable=too-many-instance-attributes
    """Expanded, time-ordered mission activity window with resolved pointing and power modes."""

    activity: str
    label: str
    start_sec: float
    end_sec: float
    pointing: str
    boresight: str
    solar_fraction: float
    off_sun_deg: float
    component_modes: dict[str, str]
    explicit_components: set[str]
    target_pos_N: np.ndarray | None = None
    slew_dcm_from: np.ndarray | None = None
    slew_dcm_to: np.ndarray | None = None


@dataclass(frozen=True)
class OrbitFrameParams:  # pylint: disable=too-many-instance-attributes
    """Orbital geometry and illumination parameters needed to resolve mission events."""

    period_sec: float
    total_duration_sec: float
    req_m: float
    r_orb_m: float
    inc_rad: float
    raan_rad: float
    f0_rad: float
    sun_hat_N: np.ndarray
    solar_mode: str


@dataclass(frozen=True)
class PointingRequest:
    """Instantaneous spacecraft pointing target and inertial geometry inputs."""

    pointing: str
    boresight: str
    solar_fraction: float
    off_sun_deg: float
    r_BN_N: np.ndarray
    sun_hat_N: np.ndarray
    target_pos_N: np.ndarray | None = None


def resolve_boresight_B(spacecraft_cfg: SpacecraftConfig, boresight_name: str) -> np.ndarray:
    """Return the unit body-frame boresight vector corresponding to ``boresight_name``."""
    if boresight_name == "camera":
        return np.asarray(spacecraft_cfg.geometry.camera_boresight_B, dtype=float)
    if boresight_name == "antenna":
        return np.asarray(spacecraft_cfg.geometry.antenna_boresight_B, dtype=float)
    return np.asarray(spacecraft_cfg.solar_array.panel_normal_B, dtype=float)


def compute_pointing_dcm(
    spacecraft_cfg: SpacecraftConfig,
    solar_mode: str,
    pointing_request: PointingRequest,
) -> np.ndarray:
    """Compute desired inertial-to-body DCM [BN] for a pointing state and solar mode."""
    panel_B = np.asarray(spacecraft_cfg.solar_array.panel_normal_B, dtype=float)

    if solar_mode == "zero_off_sun":
        tilt = 0.0 if pointing_request.pointing == "sun" else 0.5 * math.pi
        return off_sun_dcm_BN(panel_B, pointing_request.sun_hat_N, tilt)

    if solar_mode == "fixed_fraction":
        fraction = max(0.0, min(1.0, pointing_request.solar_fraction if pointing_request.pointing != "sun" else 1.0))
        return off_sun_dcm_BN(panel_B, pointing_request.sun_hat_N, math.acos(fraction))

    if pointing_request.pointing == "sun":
        return off_sun_dcm_BN(panel_B, pointing_request.sun_hat_N, 0.0)

    if pointing_request.pointing == "off_sun":
        return off_sun_dcm_BN(panel_B, pointing_request.sun_hat_N, math.radians(pointing_request.off_sun_deg))

    boresight_B = resolve_boresight_B(spacecraft_cfg, pointing_request.boresight)
    if pointing_request.pointing == "ground_target" and pointing_request.target_pos_N is not None:
        los = pointing_request.target_pos_N - pointing_request.r_BN_N
        target_dir_N = -normalize(pointing_request.r_BN_N) if np.linalg.norm(los) < 1.0 else normalize(los)
    else:
        target_dir_N = -normalize(pointing_request.r_BN_N)

    # Align active boresight with target_dir_N, rolling optimally around boresight toward Sun
    return triad_dcm_BN(
        primary_B=boresight_B,
        primary_N=target_dir_N,
        secondary_B=panel_B,
        secondary_N=pointing_request.sun_hat_N,
    )


def _resolve_slew_template(activities: dict[str, ActivityTemplate]) -> ActivityTemplate:
    for preferred in ("slew_slow", "slew_fast"):
        if preferred in activities:
            return activities[preferred]
    for template in activities.values():
        if template.pointing == "slew":
            return template
    return ActivityTemplate(name="slew_slow", pointing="slew", boresight="panel", solar_fraction=0.65)


def _pointing_signature(
    pointing: str,
    boresight: str,
    target_pos_N: np.ndarray | None,
) -> tuple[Any, ...]:
    tgt_key = None if target_pos_N is None else tuple(np.round(target_pos_N / 1000.0, 1))
    return (pointing, boresight, tgt_key)


@dataclass(frozen=True)
class SlewContext:
    """Activity templates and default modes required to synthesize transition slews."""

    activities: dict[str, ActivityTemplate]
    default_act: ActivityTemplate
    base_modes: dict[str, str]
    base_explicit: set[str]


@dataclass(frozen=True)
class _SlewTemplateContext:
    slew_tmpl: ActivityTemplate
    base_modes: dict[str, str]
    base_explicit: set[str]
    default_sig: tuple[Any, ...]


def _make_slew_event(
    ctx: _SlewTemplateContext,
    start_sec: float,
    end_sec: float,
    label: str = "Auto slew",
) -> ResolvedEvent:
    comp_modes = dict(ctx.base_modes)
    comp_modes.update(ctx.slew_tmpl.component_modes)
    explicit_set = set(ctx.base_explicit) | set(ctx.slew_tmpl.component_modes.keys())
    return ResolvedEvent(
        activity=ctx.slew_tmpl.name,
        label=label,
        start_sec=start_sec,
        end_sec=end_sec,
        pointing="slew",
        boresight=ctx.slew_tmpl.boresight,
        solar_fraction=ctx.slew_tmpl.solar_fraction,
        off_sun_deg=ctx.slew_tmpl.off_sun_deg,
        component_modes=comp_modes,
        explicit_components=explicit_set,
        target_pos_N=None,
    )


def _event_pointing_sig(event: ResolvedEvent | None, default_sig: tuple[Any, ...]) -> tuple[Any, ...]:
    if event is None:
        return default_sig
    return _pointing_signature(event.pointing, event.boresight, event.target_pos_N)


def _gap_slews(
    ctx: _SlewTemplateContext,
    neighbors: tuple[ResolvedEvent | None, ResolvedEvent | None],
    bounds: tuple[float, float],
    slew_duration_sec: float,
) -> list[ResolvedEvent]:
    """Generate 0, 1, or 2 transition slew events inside the gap between adjacent events."""
    prev_event, next_event = neighbors
    gap_start, gap_end = bounds
    if gap_end - gap_start <= 1e-6:
        return []

    prev_sig = _event_pointing_sig(prev_event, ctx.default_sig)
    next_sig = _event_pointing_sig(next_event, ctx.default_sig)
    prev_is_off_default = prev_event is not None and prev_event.pointing != "slew" and prev_sig != ctx.default_sig
    next_is_off_default = next_event is not None and next_event.pointing != "slew" and next_sig != ctx.default_sig

    slews: list[ResolvedEvent] = []
    if prev_is_off_default and next_is_off_default and next_event is not None:
        if (gap_end - gap_start) <= 2.0 * slew_duration_sec:
            if prev_sig != next_sig:
                slews.append(
                    _make_slew_event(
                        ctx,
                        gap_start,
                        min(gap_end, gap_start + slew_duration_sec),
                        label=f"Auto slew to {next_event.label}",
                    )
                )
        else:
            slews.extend(
                [
                    _make_slew_event(ctx, gap_start, gap_start + slew_duration_sec, label="Auto slew to sun"),
                    _make_slew_event(
                        ctx, gap_end - slew_duration_sec, gap_end, label=f"Auto slew to {next_event.label}"
                    ),
                ]
            )
    elif prev_is_off_default and not (next_event is not None and next_event.pointing == "slew"):
        slews.append(
            _make_slew_event(ctx, gap_start, min(gap_end, gap_start + slew_duration_sec), label="Auto slew to sun")
        )
    elif (
        next_is_off_default
        and next_event is not None
        and not (prev_event is not None and prev_event.pointing == "slew")
    ):
        slews.append(
            _make_slew_event(
                ctx,
                max(gap_start, gap_end - slew_duration_sec),
                gap_end,
                label=f"Auto slew to {next_event.label}",
            )
        )
    return slews


def insert_auto_slews(
    resolved: list[ResolvedEvent],
    context: SlewContext,
    total_duration_sec: float,
    slew_duration_sec: float,
) -> list[ResolvedEvent]:
    """Insert transition slew events into free gaps whenever attitude pointing changes."""
    if not resolved:
        return resolved

    ctx = _SlewTemplateContext(
        slew_tmpl=_resolve_slew_template(context.activities),
        base_modes=context.base_modes,
        base_explicit=context.base_explicit,
        default_sig=_pointing_signature(context.default_act.pointing, context.default_act.boresight, None),
    )
    auto_slews: list[ResolvedEvent] = []
    for idx in range(len(resolved) + 1):
        prev_event = resolved[idx - 1] if idx > 0 else None
        next_event = resolved[idx] if idx < len(resolved) else None
        bounds = (
            prev_event.end_sec if prev_event is not None else 0.0,
            next_event.start_sec if next_event is not None else total_duration_sec,
        )
        auto_slews.extend(_gap_slews(ctx, (prev_event, next_event), bounds, slew_duration_sec))

    if auto_slews:
        combined = list(resolved) + auto_slews
        combined.sort(key=lambda item: (item.start_sec, item.end_sec))
        return combined
    return resolved


def _resolve_target_pos(
    event: ScheduledEvent,
    pointing: str,
    window: tuple[float, float],
    params: OrbitFrameParams,
    mean_motion: float,
) -> np.ndarray | None:
    if pointing != "ground_target":
        return None
    if event.target_lon_deg is not None:
        return ground_point_N(
            params.req_m,
            math.radians(event.target_lon_deg),
            math.radians(event.target_lat_deg),
        )
    # Place ground target / ground station at sub-satellite point at pass midpoint
    t_mid = 0.5 * (window[0] + window[1])
    midpoint_pos_N = circular_position_N(
        params.r_orb_m, params.inc_rad, params.f0_rad + mean_motion * t_mid, raan_rad=params.raan_rad
    )
    return params.req_m * normalize(midpoint_pos_N)


def _expand_single_event(
    event: ScheduledEvent,
    activities: dict[str, ActivityTemplate],
    defaults: tuple[dict[str, str], set[str]],
    params: OrbitFrameParams,
    max_orbits: int,
) -> list[ResolvedEvent]:
    template = activities[event.activity]
    component_modes = {**defaults[0], **template.component_modes, **event.component_modes}
    explicit_components = defaults[1] | set(template.component_modes) | set(event.component_modes)
    pointing = event.pointing if event.pointing is not None else template.pointing
    mean_motion = 2.0 * math.pi / params.period_sec

    expanded_events: list[ResolvedEvent] = []
    for t_start, t_end in iter_event_intervals(event, params.period_sec, params.total_duration_sec, max_orbits):
        expanded_events.append(
            ResolvedEvent(
                activity=event.activity,
                label=event.label or event.activity,
                start_sec=t_start,
                end_sec=t_end,
                pointing=pointing,
                boresight=event.boresight if event.boresight is not None else template.boresight,
                solar_fraction=event.solar_fraction if event.solar_fraction is not None else template.solar_fraction,
                off_sun_deg=event.off_sun_deg if event.off_sun_deg is not None else template.off_sun_deg,
                component_modes=component_modes,
                explicit_components=explicit_components,
                target_pos_N=_resolve_target_pos(event, pointing, (t_start, t_end), params, mean_motion),
            )
        )
    return expanded_events


def _attach_slew_boundaries(
    resolved: list[ResolvedEvent],
    spacecraft_cfg: SpacecraftConfig,
    default_activity: ActivityTemplate,
    params: OrbitFrameParams,
) -> None:
    mean_motion = 2.0 * math.pi / params.period_sec

    def non_slew_dcm_at(query_time_sec: float, prefer_before: bool) -> np.ndarray:
        query_pos_N = circular_position_N(
            params.r_orb_m, params.inc_rad, params.f0_rad + mean_motion * query_time_sec, raan_rad=params.raan_rad
        )
        chosen_event: ResolvedEvent | None = None
        probe_offset_sec = 1e-3
        probe_time_sec = (
            max(0.0, query_time_sec - probe_offset_sec)
            if prefer_before
            else min(params.total_duration_sec, query_time_sec + probe_offset_sec)
        )
        for candidate in resolved:
            if candidate.pointing == "slew":
                continue
            if candidate.start_sec - 1e-6 <= probe_time_sec <= candidate.end_sec + 1e-6:
                chosen_event = candidate
                if not prefer_before:
                    break
        attitude_source = chosen_event if chosen_event is not None else default_activity
        return compute_pointing_dcm(
            spacecraft_cfg,
            params.solar_mode,
            PointingRequest(
                pointing=attitude_source.pointing,
                boresight=attitude_source.boresight,
                solar_fraction=attitude_source.solar_fraction,
                off_sun_deg=attitude_source.off_sun_deg,
                r_BN_N=query_pos_N,
                sun_hat_N=params.sun_hat_N,
                target_pos_N=chosen_event.target_pos_N if chosen_event is not None else None,
            ),
        )

    for event in resolved:
        if event.pointing == "slew":
            event.slew_dcm_from = non_slew_dcm_at(event.start_sec, prefer_before=True)
            event.slew_dcm_to = non_slew_dcm_at(event.end_sec, prefer_before=False)


def expand_events(
    spacecraft_cfg: SpacecraftConfig,
    scenario_cfg: ScenarioConfig,
    params: OrbitFrameParams,
) -> list[ResolvedEvent]:
    """Expand scheduled scenario events across orbits, insert auto-slews, and resolve SLERP endpoints."""
    activities = {**spacecraft_cfg.activities, **scenario_cfg.activities}
    max_orbits = max(1, math.ceil(scenario_cfg.orbit.num_orbits - 1e-9))

    base_modes = {name: component.default_mode for name, component in spacecraft_cfg.components.items()}
    base_modes.update(scenario_cfg.default_component_modes)
    base_explicit = set(scenario_cfg.default_component_modes.keys())

    resolved: list[ResolvedEvent] = []
    for event in scenario_cfg.events:
        resolved.extend(
            _expand_single_event(event, activities, (base_modes, base_explicit), params, max_orbits)
        )

    resolved.sort(key=lambda item: (item.start_sec, item.end_sec))
    default_activity = activities[scenario_cfg.default_activity]

    if scenario_cfg.auto_slew:
        resolved = insert_auto_slews(
            resolved,
            SlewContext(
                activities=activities,
                default_act=default_activity,
                base_modes=base_modes,
                base_explicit=base_explicit,
            ),
            params.total_duration_sec,
            scenario_cfg.auto_slew_duration_sec,
        )

    _attach_slew_boundaries(resolved, spacecraft_cfg, default_activity, params)
    return resolved


def _check_transition_warning(
    idx: int,
    expanded: list[ResolvedEvent],
    default_sig: tuple[Any, ...],
    default_name: str,
    add_warning: Any,
) -> None:
    event = expanded[idx]
    if event.pointing == "slew":
        return
    event_sig = _pointing_signature(event.pointing, event.boresight, event.target_pos_N)
    if event_sig == default_sig:
        return

    prev_event = expanded[idx - 1] if idx > 0 else None
    next_event = expanded[idx + 1] if idx + 1 < len(expanded) else None
    if prev_event is None or (event.start_sec - prev_event.end_sec) > 1e-3:
        if prev_event is None or prev_event.pointing != "slew":
            add_warning(
                ("enter", event.label),
                f"'{event.label}' ({event.start_sec / 60.0:.1f} min) "
                f"enters '{event.pointing}' without a preceding slew.",
            )
    elif prev_event.pointing != "slew" and _event_pointing_sig(prev_event, default_sig) != event_sig:
        add_warning(
            (prev_event.label, event.label),
            f"'{prev_event.label}' transitions directly to '{event.label}' "
            f"({event.start_sec / 60.0:.1f} min) with no slew.",
        )

    if next_event is None or (next_event.start_sec - event.end_sec) > 1e-3:
        if next_event is None or next_event.pointing != "slew":
            add_warning(
                ("exit", event.label),
                f"'{event.label}' ({event.end_sec / 60.0:.1f} min) "
                f"returns to '{default_name}' without a following slew.",
            )


def _orbit_params_for_scenario(scenario_cfg: ScenarioConfig) -> OrbitFrameParams:
    _, earth_radius_m, orbit_radius_m, period_sec, f0_rad = compute_orbit_parameters(
        altitude_km=scenario_cfg.orbit.altitude_km,
        start_at=scenario_cfg.orbit.start_at,
        initial_true_anomaly_deg=scenario_cfg.orbit.initial_true_anomaly_deg,
        inclination_deg=scenario_cfg.orbit.inclination_deg,
        raan_deg=scenario_cfg.orbit.raan_deg,
    )
    return OrbitFrameParams(
        period_sec=period_sec,
        total_duration_sec=scenario_cfg.orbit.num_orbits * period_sec,
        req_m=earth_radius_m,
        r_orb_m=orbit_radius_m,
        inc_rad=math.radians(scenario_cfg.orbit.inclination_deg),
        raan_rad=math.radians(scenario_cfg.orbit.raan_deg),
        f0_rad=f0_rad,
        sun_hat_N=np.array([1.0, 0.0, 0.0], dtype=float),
        solar_mode=scenario_cfg.solar_mode,
    )


def find_missing_slew_warnings(
    spacecraft_cfg: SpacecraftConfig,
    scenario_cfg: ScenarioConfig,
    *,
    max_warnings: int = 6,
) -> list[str]:
    """Detect transitions between distinct attitudes without an intervening slew event."""
    if scenario_cfg.auto_slew or not scenario_cfg.events:
        return []

    expanded = expand_events(spacecraft_cfg, scenario_cfg, _orbit_params_for_scenario(scenario_cfg))
    if not expanded:
        return []

    default_activity = {**spacecraft_cfg.activities, **scenario_cfg.activities}[scenario_cfg.default_activity]
    default_sig = _pointing_signature(default_activity.pointing, default_activity.boresight, None)

    warnings: list[str] = []
    seen_pairs: set[tuple[str, str]] = set()

    def add_warning(key: tuple[str, str], message: str) -> None:
        if key not in seen_pairs and len(warnings) < max_warnings:
            seen_pairs.add(key)
            warnings.append(message)

    for idx in range(len(expanded)):
        _check_transition_warning(idx, expanded, default_sig, default_activity.name, add_warning)
    return warnings
