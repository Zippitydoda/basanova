"""Pure-Python timeline expansion and 3D attitude target resolution."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .constants import iter_event_intervals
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
    pointing_request: PointingRequest,
) -> np.ndarray:
    """Compute desired inertial-to-body DCM [BN] using 3D cosine-loss attitude pointing."""
    panel_B = np.asarray(spacecraft_cfg.solar_array.panel_normal_B, dtype=float)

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
    """Expand scheduled scenario events across orbits and resolve explicit slew SLERP endpoints."""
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
    _attach_slew_boundaries(resolved, spacecraft_cfg, default_activity, params)
    return resolved
