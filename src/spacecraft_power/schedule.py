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
    req: PointingRequest,
) -> np.ndarray:
    """Compute desired inertial-to-body DCM [BN] for a pointing state and solar mode."""
    panel_B = np.asarray(spacecraft_cfg.solar_array.panel_normal_B, dtype=float)

    if solar_mode == "zero_off_sun":
        tilt = 0.0 if req.pointing == "sun" else 0.5 * math.pi
        return off_sun_dcm_BN(panel_B, req.sun_hat_N, tilt)

    if solar_mode == "fixed_fraction":
        frac = max(0.0, min(1.0, req.solar_fraction if req.pointing != "sun" else 1.0))
        return off_sun_dcm_BN(panel_B, req.sun_hat_N, math.acos(frac))

    if req.pointing == "sun":
        return off_sun_dcm_BN(panel_B, req.sun_hat_N, 0.0)

    if req.pointing == "off_sun":
        return off_sun_dcm_BN(panel_B, req.sun_hat_N, math.radians(req.off_sun_deg))

    bore_B = resolve_boresight_B(spacecraft_cfg, req.boresight)
    if req.pointing == "ground_target" and req.target_pos_N is not None:
        los = req.target_pos_N - req.r_BN_N
        target_dir_N = -normalize(req.r_BN_N) if np.linalg.norm(los) < 1.0 else normalize(los)
    else:
        target_dir_N = -normalize(req.r_BN_N)

    # Align active boresight with target_dir_N, rolling optimally around boresight toward Sun
    return triad_dcm_BN(
        primary_B=bore_B,
        primary_N=target_dir_N,
        secondary_B=panel_B,
        secondary_N=req.sun_hat_N,
    )


def _resolve_slew_template(activities: dict[str, ActivityTemplate]) -> ActivityTemplate:
    for preferred in ("slew_slow", "slew_fast"):
        if preferred in activities:
            return activities[preferred]
    for tmpl in activities.values():
        if tmpl.pointing == "slew":
            return tmpl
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


def _event_sig(ev_item: ResolvedEvent | None, default_sig: tuple[Any, ...]) -> tuple[Any, ...]:
    if ev_item is None:
        return default_sig
    return _pointing_signature(ev_item.pointing, ev_item.boresight, ev_item.target_pos_N)


def _gap_slews(
    ctx: _SlewTemplateContext,
    neighbors: tuple[ResolvedEvent | None, ResolvedEvent | None],
    bounds: tuple[float, float],
    slew_duration_sec: float,
) -> list[ResolvedEvent]:
    """Generate 0, 1, or 2 transition slew events inside the gap between adjacent events."""
    prev_ev, next_ev = neighbors
    gap_a, gap_b = bounds
    if gap_b - gap_a <= 1e-6:
        return []

    prev_sig = _event_sig(prev_ev, ctx.default_sig)
    next_sig = _event_sig(next_ev, ctx.default_sig)
    prev_off = prev_ev is not None and prev_ev.pointing != "slew" and prev_sig != ctx.default_sig
    next_off = next_ev is not None and next_ev.pointing != "slew" and next_sig != ctx.default_sig

    slews: list[ResolvedEvent] = []
    if prev_off and next_off and next_ev is not None:
        if (gap_b - gap_a) <= 2.0 * slew_duration_sec:
            if prev_sig != next_sig:
                slews.append(
                    _make_slew_event(
                        ctx, gap_a, min(gap_b, gap_a + slew_duration_sec), label=f"Auto slew to {next_ev.label}"
                    )
                )
        else:
            slews.extend(
                [
                    _make_slew_event(ctx, gap_a, gap_a + slew_duration_sec, label="Auto slew to sun"),
                    _make_slew_event(ctx, gap_b - slew_duration_sec, gap_b, label=f"Auto slew to {next_ev.label}"),
                ]
            )
    elif prev_off and not (next_ev is not None and next_ev.pointing == "slew"):
        slews.append(
            _make_slew_event(ctx, gap_a, min(gap_b, gap_a + slew_duration_sec), label="Auto slew to sun")
        )
    elif next_off and next_ev is not None and not (prev_ev is not None and prev_ev.pointing == "slew"):
        slews.append(
            _make_slew_event(
                ctx, max(gap_a, gap_b - slew_duration_sec), gap_b, label=f"Auto slew to {next_ev.label}"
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
        prev_ev = resolved[idx - 1] if idx > 0 else None
        next_ev = resolved[idx] if idx < len(resolved) else None
        bounds = (
            prev_ev.end_sec if prev_ev is not None else 0.0,
            next_ev.start_sec if next_ev is not None else total_duration_sec,
        )
        auto_slews.extend(_gap_slews(ctx, (prev_ev, next_ev), bounds, slew_duration_sec))

    if auto_slews:
        combined = list(resolved) + auto_slews
        combined.sort(key=lambda item: (item.start_sec, item.end_sec))
        return combined
    return resolved


def _resolve_target_pos(
    ev: ScheduledEvent,
    pointing: str,
    window: tuple[float, float],
    params: OrbitFrameParams,
    mean_motion: float,
) -> np.ndarray | None:
    if pointing != "ground_target":
        return None
    if ev.target_lon_deg is not None:
        return ground_point_N(
            params.req_m,
            math.radians(ev.target_lon_deg),
            math.radians(ev.target_lat_deg),
        )
    # Place ground target / ground station at sub-satellite point at pass midpoint
    t_mid = 0.5 * (window[0] + window[1])
    r_mid = circular_position_N(
        params.r_orb_m, params.inc_rad, params.f0_rad + mean_motion * t_mid, raan_rad=params.raan_rad
    )
    return params.req_m * normalize(r_mid)


def _expand_single_event(
    ev: ScheduledEvent,
    activities: dict[str, ActivityTemplate],
    defaults: tuple[dict[str, str], set[str]],
    params: OrbitFrameParams,
    max_orbits: int,
) -> list[ResolvedEvent]:
    act = activities[ev.activity]
    comp_modes = {**defaults[0], **act.component_modes, **ev.component_modes}
    explicit_set = defaults[1] | set(act.component_modes) | set(ev.component_modes)
    pointing = ev.pointing if ev.pointing is not None else act.pointing
    mean_motion = 2.0 * math.pi / params.period_sec

    out: list[ResolvedEvent] = []
    for t_start, t_end in iter_event_intervals(ev, params.period_sec, params.total_duration_sec, max_orbits):
        out.append(
            ResolvedEvent(
                activity=ev.activity,
                label=ev.label or ev.activity,
                start_sec=t_start,
                end_sec=t_end,
                pointing=pointing,
                boresight=ev.boresight if ev.boresight is not None else act.boresight,
                solar_fraction=ev.solar_fraction if ev.solar_fraction is not None else act.solar_fraction,
                off_sun_deg=ev.off_sun_deg if ev.off_sun_deg is not None else act.off_sun_deg,
                component_modes=comp_modes,
                explicit_components=explicit_set,
                target_pos_N=_resolve_target_pos(ev, pointing, (t_start, t_end), params, mean_motion),
            )
        )
    return out


def _attach_slew_boundaries(
    resolved: list[ResolvedEvent],
    spacecraft_cfg: SpacecraftConfig,
    default_act: ActivityTemplate,
    params: OrbitFrameParams,
) -> None:
    mean_motion = 2.0 * math.pi / params.period_sec

    def non_slew_dcm_at(t_query: float, prefer_before: bool) -> np.ndarray:
        r_q = circular_position_N(
            params.r_orb_m, params.inc_rad, params.f0_rad + mean_motion * t_query, raan_rad=params.raan_rad
        )
        chosen: ResolvedEvent | None = None
        eps = 1e-3
        t_probe = max(0.0, t_query - eps) if prefer_before else min(params.total_duration_sec, t_query + eps)
        for cand in resolved:
            if cand.pointing == "slew":
                continue
            if cand.start_sec - 1e-6 <= t_probe <= cand.end_sec + 1e-6:
                chosen = cand
                if not prefer_before:
                    break
        src = chosen if chosen is not None else default_act
        return compute_pointing_dcm(
            spacecraft_cfg,
            params.solar_mode,
            PointingRequest(
                pointing=src.pointing,
                boresight=src.boresight,
                solar_fraction=src.solar_fraction,
                off_sun_deg=src.off_sun_deg,
                r_BN_N=r_q,
                sun_hat_N=params.sun_hat_N,
                target_pos_N=chosen.target_pos_N if chosen is not None else None,
            ),
        )

    for ev_item in resolved:
        if ev_item.pointing == "slew":
            ev_item.slew_dcm_from = non_slew_dcm_at(ev_item.start_sec, prefer_before=True)
            ev_item.slew_dcm_to = non_slew_dcm_at(ev_item.end_sec, prefer_before=False)


def expand_events(
    spacecraft_cfg: SpacecraftConfig,
    scenario_cfg: ScenarioConfig,
    params: OrbitFrameParams,
) -> list[ResolvedEvent]:
    """Expand scheduled scenario events across orbits, insert auto-slews, and resolve SLERP endpoints."""
    activities = {**spacecraft_cfg.activities, **scenario_cfg.activities}
    max_orbits = max(1, math.ceil(scenario_cfg.orbit.num_orbits - 1e-9))

    base_modes = {name: comp.default_mode for name, comp in spacecraft_cfg.components.items()}
    base_modes.update(scenario_cfg.default_component_modes)
    base_explicit = set(scenario_cfg.default_component_modes.keys())

    resolved: list[ResolvedEvent] = []
    for ev in scenario_cfg.events:
        resolved.extend(
            _expand_single_event(ev, activities, (base_modes, base_explicit), params, max_orbits)
        )

    resolved.sort(key=lambda item: (item.start_sec, item.end_sec))
    default_act = activities[scenario_cfg.default_activity]

    if scenario_cfg.auto_slew:
        resolved = insert_auto_slews(
            resolved,
            SlewContext(
                activities=activities,
                default_act=default_act,
                base_modes=base_modes,
                base_explicit=base_explicit,
            ),
            params.total_duration_sec,
            scenario_cfg.auto_slew_duration_sec,
        )

    _attach_slew_boundaries(resolved, spacecraft_cfg, default_act, params)
    return resolved


def _check_transition_warning(
    idx: int,
    expanded: list[ResolvedEvent],
    default_sig: tuple[Any, ...],
    default_name: str,
    add_warn: Any,
) -> None:
    ev_item = expanded[idx]
    if ev_item.pointing == "slew":
        return
    ev_sig = _pointing_signature(ev_item.pointing, ev_item.boresight, ev_item.target_pos_N)
    if ev_sig == default_sig:
        return

    prev_ev = expanded[idx - 1] if idx > 0 else None
    next_ev = expanded[idx + 1] if idx + 1 < len(expanded) else None
    if prev_ev is None or (ev_item.start_sec - prev_ev.end_sec) > 1e-3:
        if prev_ev is None or prev_ev.pointing != "slew":
            add_warn(
                ("enter", ev_item.label),
                f"'{ev_item.label}' ({ev_item.start_sec / 60.0:.1f} min) "
                f"enters '{ev_item.pointing}' without a preceding slew.",
            )
    elif prev_ev.pointing != "slew" and _event_sig(prev_ev, default_sig) != ev_sig:
        add_warn(
            (prev_ev.label, ev_item.label),
            f"'{prev_ev.label}' transitions directly to '{ev_item.label}' "
            f"({ev_item.start_sec / 60.0:.1f} min) with no slew.",
        )

    if next_ev is None or (next_ev.start_sec - ev_item.end_sec) > 1e-3:
        if next_ev is None or next_ev.pointing != "slew":
            add_warn(
                ("exit", ev_item.label),
                f"'{ev_item.label}' ({ev_item.end_sec / 60.0:.1f} min) "
                f"returns to '{default_name}' without a following slew.",
            )


def _orbit_params_for_scenario(scenario_cfg: ScenarioConfig) -> OrbitFrameParams:
    _, req, r_orb, period_sec, f0_rad = compute_orbit_parameters(
        altitude_km=scenario_cfg.orbit.altitude_km,
        start_at=scenario_cfg.orbit.start_at,
        initial_true_anomaly_deg=scenario_cfg.orbit.initial_true_anomaly_deg,
        inclination_deg=scenario_cfg.orbit.inclination_deg,
        raan_deg=scenario_cfg.orbit.raan_deg,
    )
    return OrbitFrameParams(
        period_sec=period_sec,
        total_duration_sec=scenario_cfg.orbit.num_orbits * period_sec,
        req_m=req,
        r_orb_m=r_orb,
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

    default_act = {**spacecraft_cfg.activities, **scenario_cfg.activities}[scenario_cfg.default_activity]
    default_sig = _pointing_signature(default_act.pointing, default_act.boresight, None)

    warnings: list[str] = []
    seen_pairs: set[tuple[str, str]] = set()

    def add_warn(key: tuple[str, str], msg: str) -> None:
        if key not in seen_pairs and len(warnings) < max_warnings:
            seen_pairs.add(key)
            warnings.append(msg)

    for idx in range(len(expanded)):
        _check_transition_warning(idx, expanded, default_sig, default_act.name, add_warn)
    return warnings
