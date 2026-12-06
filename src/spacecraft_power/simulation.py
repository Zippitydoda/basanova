"""Basilisk (BSK) orbital, eclipse, attitude-pointing, and electrical power simulation engine."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from Basilisk.architecture import astroConstants, messaging, sysModel
from Basilisk.simulation import (
    eclipse,
    simpleBattery,
    simplePowerSink,
    simpleSolarPanel,
    spacecraft,
)
from Basilisk.utilities import (
    SimulationBaseClass,
    macros,
    orbitalMotion,
    simIncludeGravBody,
    vizSupport,
)

from .kinematics import (
    circular_position_N,
    dcm_to_mrp,
    ground_point_N,
    normalize,
    off_sun_dcm_BN,
    slerp_dcm_to_mrp,
    triad_dcm_BN,
)
from .models import ActivityTemplate, ScenarioConfig, SpacecraftConfig


@dataclass
class ResolvedEvent:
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
class SimulationSummary:
    spacecraft_name: str
    scenario_name: str
    altitude_km: float
    orbital_period_min: float
    num_orbits: float
    solar_mode: str
    sunlight_fraction: float
    eclipse_duration_min_per_orbit: float
    initial_soc_pct: float
    final_soc_pct: float
    net_soc_change_pct: float
    min_soc_pct: float
    min_soc_time_min: float
    max_soc_pct: float
    min_soc_limit_pct: float
    limit_broken: bool
    first_breach_time_min: float | None
    depleted_zero: bool
    total_energy_generated_wh: float
    total_energy_consumed_wh: float
    net_energy_generated_minus_load_wh: float
    peak_solar_power_w: float
    avg_solar_power_w: float
    peak_load_power_w: float
    avg_load_power_w: float
    power_positive: bool
    healthy: bool


@dataclass
class SimulationResult:
    spacecraft: SpacecraftConfig
    scenario: ScenarioConfig
    orbital_period_sec: float
    altitude_km: float
    solar_mode: str
    time_sec: np.ndarray
    time_min: np.ndarray
    orbit_number: np.ndarray
    r_BN_N_m: np.ndarray
    sigma_BN: np.ndarray
    panel_normal_N: np.ndarray
    boresight_N: np.ndarray
    target_pos_N_m: np.ndarray
    sun_hat_N: np.ndarray
    shadow_factor: np.ndarray
    in_eclipse: np.ndarray
    panel_sun_angle_deg: np.ndarray
    cosine_factor: np.ndarray
    solar_power_w: np.ndarray
    total_load_w: np.ndarray
    net_power_w: np.ndarray
    battery_energy_wh: np.ndarray
    battery_soc_pct: np.ndarray
    component_power_w: dict[str, np.ndarray]
    activity_series: list[str]
    resolved_events: list[ResolvedEvent]
    summary: SimulationSummary


def compute_orbit_parameters(
    altitude_km: float,
    start_at: str = "dawn",
    initial_true_anomaly_deg: float = 0.0,
    inclination_deg: float = 0.0,
    raan_deg: float = 0.0,
) -> tuple[float, float, float, float, float]:
    """Return (mu_m3_s2, req_m, r_orbit_m, orbital_period_sec, f0_rad)."""
    mu = astroConstants.MU_EARTH * 1e9
    req = astroConstants.REQ_EARTH * 1e3
    r_orb = req + altitude_km * 1e3
    period = 2.0 * math.pi * math.sqrt((r_orb**3) / mu)

    inc_rad = math.radians(inclination_deg)
    raan_rad = math.radians(raan_deg)
    # Projection of Sun (+X) onto perifocal frame (P, Q) with argp = 0
    s_p = math.cos(raan_rad)
    s_q = -math.sin(raan_rad) * math.cos(inc_rad)
    cos_beta = math.hypot(s_p, s_q)
    f_noon = math.atan2(s_q, s_p) if cos_beta > 1e-12 else 0.0
    cos_crit = math.sqrt(max(0.0, 1.0 - min(1.0, req / r_orb) ** 2))

    if start_at == "dawn":
        if cos_beta > cos_crit + 1e-12:
            psi_ecl = math.acos(min(1.0, cos_crit / cos_beta))
            f0_rad = f_noon - (math.pi - psi_ecl)
        else:
            # Orbit clears Earth's shadow cylinder completely (e.g. dawn-dusk SSO)
            f0_rad = f_noon - 0.5 * math.pi
    elif start_at == "noon":
        f0_rad = f_noon
    else:
        f0_rad = math.radians(initial_true_anomaly_deg)
    return mu, req, r_orb, period, f0_rad


def _resolve_boresight_B(spacecraft_cfg: SpacecraftConfig, boresight_name: str) -> np.ndarray:
    if boresight_name == "camera":
        return np.asarray(spacecraft_cfg.geometry.camera_boresight_B, dtype=float)
    if boresight_name == "antenna":
        return np.asarray(spacecraft_cfg.geometry.antenna_boresight_B, dtype=float)
    return np.asarray(spacecraft_cfg.solar_array.panel_normal_B, dtype=float)


def _compute_pointing_dcm(
    spacecraft_cfg: SpacecraftConfig,
    solar_mode: str,
    pointing: str,
    boresight: str,
    solar_fraction: float,
    off_sun_deg: float,
    r_BN_N: np.ndarray,
    sun_hat_N: np.ndarray,
    target_pos_N: np.ndarray | None,
) -> np.ndarray:
    panel_B = np.asarray(spacecraft_cfg.solar_array.panel_normal_B, dtype=float)

    if solar_mode == "zero_off_sun":
        if pointing == "sun":
            return off_sun_dcm_BN(panel_B, sun_hat_N, 0.0)
        return off_sun_dcm_BN(panel_B, sun_hat_N, 0.5 * math.pi)

    if solar_mode == "fixed_fraction":
        frac = max(0.0, min(1.0, solar_fraction if pointing != "sun" else 1.0))
        return off_sun_dcm_BN(panel_B, sun_hat_N, math.acos(frac))

    # Full 3D kinematic pointing (cosine_3d)
    if pointing == "sun":
        return off_sun_dcm_BN(panel_B, sun_hat_N, 0.0)

    if pointing == "off_sun":
        return off_sun_dcm_BN(panel_B, sun_hat_N, math.radians(off_sun_deg))

    bore_B = _resolve_boresight_B(spacecraft_cfg, boresight)
    if pointing == "nadir":
        target_dir_N = -normalize(r_BN_N)
    elif pointing == "ground_target" and target_pos_N is not None:
        los = target_pos_N - r_BN_N
        if np.linalg.norm(los) < 1.0:
            target_dir_N = -normalize(r_BN_N)
        else:
            target_dir_N = normalize(los)
    else:
        target_dir_N = -normalize(r_BN_N)

    # Align active boresight with target_dir_N, rolling optimally around boresight toward Sun
    return triad_dcm_BN(
        primary_B=bore_B,
        primary_N=target_dir_N,
        secondary_B=panel_B,
        secondary_N=sun_hat_N,
    )


def _resolve_slew_template(activities: dict[str, ActivityTemplate]) -> ActivityTemplate:
    for preferred in ("slew_slow", "slew_fast"):
        if preferred in activities:
            return activities[preferred]
    for tmpl in activities.values():
        if tmpl.pointing == "slew":
            return tmpl
    return ActivityTemplate(
        name="slew_slow",
        pointing="slew",
        boresight="panel",
        solar_fraction=0.65,
    )


def _pointing_signature(
    pointing: str,
    boresight: str,
    target_pos_N: np.ndarray | None,
) -> tuple[Any, ...]:
    tgt_key = None if target_pos_N is None else tuple(np.round(target_pos_N / 1000.0, 1))
    return (pointing, boresight, tgt_key)


def _make_slew_event(
    slew_tmpl: ActivityTemplate,
    base_modes: dict[str, str],
    base_explicit: set[str],
    start_sec: float,
    end_sec: float,
    label: str = "Auto slew",
) -> ResolvedEvent:
    comp_modes = dict(base_modes)
    comp_modes.update(slew_tmpl.component_modes)
    explicit_set = set(base_explicit) | set(slew_tmpl.component_modes.keys())
    return ResolvedEvent(
        activity=slew_tmpl.name,
        label=label,
        start_sec=start_sec,
        end_sec=end_sec,
        pointing="slew",
        boresight=slew_tmpl.boresight,
        solar_fraction=slew_tmpl.solar_fraction,
        off_sun_deg=slew_tmpl.off_sun_deg,
        component_modes=comp_modes,
        explicit_components=explicit_set,
        target_pos_N=None,
    )


def _insert_auto_slews(
    resolved: list[ResolvedEvent],
    *,
    activities: dict[str, ActivityTemplate],
    default_act: ActivityTemplate,
    base_modes: dict[str, str],
    base_explicit: set[str],
    total_duration_sec: float,
    slew_duration_sec: float,
) -> list[ResolvedEvent]:
    """Insert transition slew events into gaps whenever attitude pointing changes."""
    if not resolved:
        return resolved

    slew_tmpl = _resolve_slew_template(activities)
    default_sig = _pointing_signature(default_act.pointing, default_act.boresight, None)
    base_events = list(resolved)
    auto_slews: list[ResolvedEvent] = []

    def sig_for(ev_item: ResolvedEvent | None) -> tuple[Any, ...]:
        if ev_item is None:
            return default_sig
        return _pointing_signature(ev_item.pointing, ev_item.boresight, ev_item.target_pos_N)

    for idx in range(len(base_events) + 1):
        prev_ev = base_events[idx - 1] if idx > 0 else None
        next_ev = base_events[idx] if idx < len(base_events) else None

        gap_a = prev_ev.end_sec if prev_ev is not None else 0.0
        gap_b = next_ev.start_sec if next_ev is not None else total_duration_sec
        gap = gap_b - gap_a
        if gap <= 1e-6:
            continue

        prev_is_slew = prev_ev is not None and prev_ev.pointing == "slew"
        next_is_slew = next_ev is not None and next_ev.pointing == "slew"
        prev_off_default = (prev_ev is not None) and (not prev_is_slew) and (sig_for(prev_ev) != default_sig)
        next_off_default = (next_ev is not None) and (not next_is_slew) and (sig_for(next_ev) != default_sig)

        if prev_off_default and next_off_default:
            if gap <= 2.0 * slew_duration_sec:
                if sig_for(prev_ev) != sig_for(next_ev):
                    slew_end = min(gap_b, gap_a + slew_duration_sec)
                    auto_slews.append(
                        _make_slew_event(
                            slew_tmpl,
                            base_modes,
                            base_explicit,
                            gap_a,
                            slew_end,
                            label=f"Auto slew to {next_ev.label}",
                        )
                    )
            else:
                auto_slews.append(
                    _make_slew_event(
                        slew_tmpl,
                        base_modes,
                        base_explicit,
                        gap_a,
                        gap_a + slew_duration_sec,
                        label="Auto slew to sun",
                    )
                )
                auto_slews.append(
                    _make_slew_event(
                        slew_tmpl,
                        base_modes,
                        base_explicit,
                        gap_b - slew_duration_sec,
                        gap_b,
                        label=f"Auto slew to {next_ev.label}",
                    )
                )
        elif prev_off_default and not next_is_slew:
            slew_end = min(gap_b, gap_a + slew_duration_sec)
            auto_slews.append(
                _make_slew_event(
                    slew_tmpl,
                    base_modes,
                    base_explicit,
                    gap_a,
                    slew_end,
                    label="Auto slew to sun",
                )
            )
        elif next_off_default and not prev_is_slew:
            slew_start = max(gap_a, gap_b - slew_duration_sec)
            auto_slews.append(
                _make_slew_event(
                    slew_tmpl,
                    base_modes,
                    base_explicit,
                    slew_start,
                    gap_b,
                    label=f"Auto slew to {next_ev.label}",
                )
            )

    if auto_slews:
        combined = base_events + auto_slews
        combined.sort(key=lambda item: (item.start_sec, item.end_sec))
        return combined
    return resolved


def find_missing_slew_warnings(
    spacecraft_cfg: SpacecraftConfig,
    scenario_cfg: ScenarioConfig,
    *,
    max_warnings: int = 6,
) -> list[str]:
    """Detect transitions between distinct attitudes without an intervening slew event."""
    if scenario_cfg.auto_slew or not scenario_cfg.events:
        return []

    _, req, r_orb, period_sec, f0_rad = compute_orbit_parameters(
        altitude_km=scenario_cfg.orbit.altitude_km,
        start_at=scenario_cfg.orbit.start_at,
        initial_true_anomaly_deg=scenario_cfg.orbit.initial_true_anomaly_deg,
        inclination_deg=scenario_cfg.orbit.inclination_deg,
        raan_deg=scenario_cfg.orbit.raan_deg,
    )
    inc_rad = math.radians(scenario_cfg.orbit.inclination_deg)
    raan_rad = math.radians(scenario_cfg.orbit.raan_deg)
    sun_hat_N = np.array([1.0, 0.0, 0.0], dtype=float)
    total_duration_sec = scenario_cfg.orbit.num_orbits * period_sec

    expanded = _expand_events(
        spacecraft_cfg=spacecraft_cfg,
        scenario_cfg=scenario_cfg,
        period_sec=period_sec,
        total_duration_sec=total_duration_sec,
        req_m=req,
        r_orb_m=r_orb,
        inc_rad=inc_rad,
        raan_rad=raan_rad,
        f0_rad=f0_rad,
        sun_hat_N=sun_hat_N,
        solar_mode=scenario_cfg.solar_mode,
    )
    if not expanded:
        return []

    activities = {**spacecraft_cfg.activities, **scenario_cfg.activities}
    default_act = activities[scenario_cfg.default_activity]
    default_sig = _pointing_signature(default_act.pointing, default_act.boresight, None)

    def sig_for(ev_item: ResolvedEvent) -> tuple[Any, ...]:
        return _pointing_signature(ev_item.pointing, ev_item.boresight, ev_item.target_pos_N)

    warnings: list[str] = []
    seen_pairs: set[tuple[str, str]] = set()

    def add_warn(key: tuple[str, str], msg: str) -> None:
        if key not in seen_pairs and len(warnings) < max_warnings:
            seen_pairs.add(key)
            warnings.append(msg)

    for idx, ev_item in enumerate(expanded):
        if ev_item.pointing == "slew":
            continue
        ev_sig = sig_for(ev_item)
        prev_ev = expanded[idx - 1] if idx > 0 else None
        next_ev = expanded[idx + 1] if idx + 1 < len(expanded) else None

        # Check entry transition
        if ev_sig != default_sig:
            if prev_ev is None or (ev_ev_gap := ev_item.start_sec - prev_ev.end_sec) > 1e-3:
                if prev_ev is None or prev_ev.pointing != "slew":
                    add_warn(
                        ("enter", ev_item.label),
                        f"'{ev_item.label}' ({ev_item.start_sec / 60.0:.1f} min) enters '{ev_item.pointing}' without a preceding slew.",
                    )
            elif prev_ev.pointing != "slew" and sig_for(prev_ev) != ev_sig:
                add_warn(
                    (prev_ev.label, ev_item.label),
                    f"'{prev_ev.label}' transitions directly to '{ev_item.label}' ({ev_item.start_sec / 60.0:.1f} min) with no slew.",
                )

        # Check exit transition back to default or next event
        if ev_sig != default_sig:
            if next_ev is None or (next_ev.start_sec - ev_item.end_sec) > 1e-3:
                if next_ev is None or next_ev.pointing != "slew":
                    add_warn(
                        ("exit", ev_item.label),
                        f"'{ev_item.label}' ({ev_item.end_sec / 60.0:.1f} min) returns to '{default_act.name}' without a following slew.",
                    )

    return warnings


def _expand_events(
    spacecraft_cfg: SpacecraftConfig,
    scenario_cfg: ScenarioConfig,
    period_sec: float,
    total_duration_sec: float,
    req_m: float,
    r_orb_m: float,
    inc_rad: float,
    raan_rad: float,
    f0_rad: float,
    sun_hat_N: np.ndarray,
    solar_mode: str,
) -> list[ResolvedEvent]:
    activities = {**spacecraft_cfg.activities, **scenario_cfg.activities}
    mean_motion = 2.0 * math.pi / period_sec
    max_orbits = max(1, math.ceil(scenario_cfg.orbit.num_orbits - 1e-9))

    base_modes = {name: comp.default_mode for name, comp in spacecraft_cfg.components.items()}
    base_modes.update(scenario_cfg.default_component_modes)
    base_explicit = set(scenario_cfg.default_component_modes.keys())

    resolved: list[ResolvedEvent] = []
    for ev in scenario_cfg.events:
        act = activities[ev.activity]
        pointing = ev.pointing if ev.pointing is not None else act.pointing
        boresight = ev.boresight if ev.boresight is not None else act.boresight
        solar_fraction = ev.solar_fraction if ev.solar_fraction is not None else act.solar_fraction
        off_sun_deg = ev.off_sun_deg if ev.off_sun_deg is not None else act.off_sun_deg

        comp_modes = dict(base_modes)
        comp_modes.update(act.component_modes)
        comp_modes.update(ev.component_modes)
        explicit_set = set(base_explicit) | set(act.component_modes.keys()) | set(ev.component_modes.keys())

        if ev.orbit == "absolute":
            orbit_indices = [0]
            use_offset = False
        elif ev.orbit == "all":
            orbit_indices = list(range(max_orbits))
            use_offset = True
        elif isinstance(ev.orbit, int):
            orbit_indices = [ev.orbit - 1]
            use_offset = True
        else:
            orbit_indices = [idx - 1 for idx in ev.orbit]
            use_offset = True

        for orb_idx in orbit_indices:
            if orb_idx < 0:
                continue
            offset = orb_idx * period_sec if use_offset else 0.0
            t_start = offset + ev.start_sec
            t_end = offset + ev.end_sec
            if t_start >= total_duration_sec:
                continue
            t_end = min(t_end, total_duration_sec)
            if t_end <= t_start:
                continue

            target_pos_N: np.ndarray | None = None
            if pointing == "ground_target":
                if ev.target_lon_deg is not None:
                    target_pos_N = ground_point_N(
                        req_m,
                        math.radians(ev.target_lon_deg),
                        math.radians(ev.target_lat_deg),
                    )
                else:
                    # Place ground target / ground station at sub-satellite point at pass midpoint
                    t_mid = 0.5 * (t_start + t_end)
                    r_mid = circular_position_N(
                        r_orb_m, inc_rad, f0_rad + mean_motion * t_mid, raan_rad=raan_rad
                    )
                    target_pos_N = req_m * normalize(r_mid)

            resolved.append(
                ResolvedEvent(
                    activity=ev.activity,
                    label=ev.label or ev.activity,
                    start_sec=t_start,
                    end_sec=t_end,
                    pointing=pointing,
                    boresight=boresight,
                    solar_fraction=solar_fraction,
                    off_sun_deg=off_sun_deg,
                    component_modes=comp_modes,
                    explicit_components=explicit_set,
                    target_pos_N=target_pos_N,
                )
            )

    resolved.sort(key=lambda item: (item.start_sec, item.end_sec))

    # Precompute smooth SLERP boundary attitudes for any 'slew' events
    default_act = activities[scenario_cfg.default_activity]

    if scenario_cfg.auto_slew:
        resolved = _insert_auto_slews(
            resolved,
            activities=activities,
            default_act=default_act,
            base_modes=base_modes,
            base_explicit=base_explicit,
            total_duration_sec=total_duration_sec,
            slew_duration_sec=scenario_cfg.auto_slew_duration_sec,
        )

    def non_slew_dcm_at(t_query: float, prefer_before: bool) -> np.ndarray:
        r_q = circular_position_N(
            r_orb_m, inc_rad, f0_rad + mean_motion * t_query, raan_rad=raan_rad
        )
        chosen: ResolvedEvent | None = None
        eps = 1e-3
        t_probe = max(0.0, t_query - eps) if prefer_before else min(total_duration_sec, t_query + eps)
        for cand in resolved:
            if cand.pointing == "slew":
                continue
            if cand.start_sec - 1e-6 <= t_probe <= cand.end_sec + 1e-6:
                chosen = cand
                if not prefer_before:
                    break
        if chosen is None:
            return _compute_pointing_dcm(
                spacecraft_cfg=spacecraft_cfg,
                solar_mode=solar_mode,
                pointing=default_act.pointing,
                boresight=default_act.boresight,
                solar_fraction=default_act.solar_fraction,
                off_sun_deg=default_act.off_sun_deg,
                r_BN_N=r_q,
                sun_hat_N=sun_hat_N,
                target_pos_N=None,
            )
        return _compute_pointing_dcm(
            spacecraft_cfg=spacecraft_cfg,
            solar_mode=solar_mode,
            pointing=chosen.pointing,
            boresight=chosen.boresight,
            solar_fraction=chosen.solar_fraction,
            off_sun_deg=chosen.off_sun_deg,
            r_BN_N=r_q,
            sun_hat_N=sun_hat_N,
            target_pos_N=chosen.target_pos_N,
        )

    for ev_item in resolved:
        if ev_item.pointing == "slew":
            ev_item.slew_dcm_from = non_slew_dcm_at(ev_item.start_sec, prefer_before=True)
            ev_item.slew_dcm_to = non_slew_dcm_at(ev_item.end_sec, prefer_before=False)

    return resolved


class MissionActivityController(sysModel.SysModel):
    """Basilisk SysModel driving kinematic 3D spacecraft attitude and component power sinks."""

    def __init__(
        self,
        spacecraft_cfg: SpacecraftConfig,
        scenario_cfg: ScenarioConfig,
        solar_mode: str,
        resolved_events: list[ResolvedEvent],
        sun_hat_N: np.ndarray,
        initial_r_BN_N: np.ndarray,
        sc_state_msg: Any,
        eclipse_msg: Any,
        component_sinks: dict[str, simplePowerSink.SimplePowerSink],
        battery_msg: Any = None,
    ) -> None:
        super().__init__()
        self.ModelTag = "missionActivityController"
        self.spacecraft_cfg = spacecraft_cfg
        self.scenario_cfg = scenario_cfg
        self.solar_mode = solar_mode
        self.resolved_events = resolved_events
        self.sun_hat_N = sun_hat_N
        self.initial_r_BN_N = np.asarray(initial_r_BN_N, dtype=float)
        self.component_sinks = component_sinks

        self.sc_state_reader = messaging.SCStatesMsgReader()
        self.sc_state_reader.subscribeTo(sc_state_msg)

        self.eclipse_reader = messaging.EclipseMsgReader()
        self.eclipse_reader.subscribeTo(eclipse_msg)

        self.battery_reader = battery_msg.addSubscriber() if battery_msg is not None else None

        self.att_state_out_msg = messaging.SCStatesMsg()
        self.viz_state_out_msg = messaging.SCStatesMsg()

        self.activities = {**spacecraft_cfg.activities, **scenario_cfg.activities}
        self.default_act: ActivityTemplate = self.activities[scenario_cfg.default_activity]
        self.default_modes = {
            name: comp.default_mode for name, comp in spacecraft_cfg.components.items()
        }
        self.default_modes.update(scenario_cfg.default_component_modes)
        self.default_modes.update(self.default_act.component_modes)
        self.default_explicit = set(scenario_cfg.default_component_modes.keys()) | set(
            self.default_act.component_modes.keys()
        )

        self._in_reset = False
        self._dead = False
        self._event_cursor = 0
        self._last_t_sec = -1.0
        self.activity_log: list[str] = []
        self.sigma_log: list[list[float]] = []
        self.panel_normal_N_log: list[np.ndarray] = []
        self.boresight_N_log: list[np.ndarray] = []
        self.target_pos_N_log: list[np.ndarray] = []
        self.panel_angle_deg_log: list[float] = []
        self.cosine_factor_log: list[float] = []

    def Reset(self, CurrentSimNanos: int) -> None:
        self._dead = False
        self._event_cursor = 0
        self._last_t_sec = -1.0
        self.activity_log.clear()
        self.sigma_log.clear()
        self.panel_normal_N_log.clear()
        self.boresight_N_log.clear()
        self.target_pos_N_log.clear()
        self.panel_angle_deg_log.clear()
        self.cosine_factor_log.clear()

        self._in_reset = True
        try:
            self.UpdateState(CurrentSimNanos)
        finally:
            self._in_reset = False

    def _find_active_event(self, t_sec: float) -> ResolvedEvent | None:
        if t_sec < self._last_t_sec:
            self._event_cursor = 0
        self._last_t_sec = t_sec

        n_ev = len(self.resolved_events)
        while (
            self._event_cursor < n_ev
            and self.resolved_events[self._event_cursor].end_sec - 1e-9 <= t_sec
        ):
            self._event_cursor += 1

        if self._event_cursor < n_ev:
            cand = self.resolved_events[self._event_cursor]
            if cand.start_sec <= t_sec + 1e-9 and t_sec < cand.end_sec - 1e-9:
                return cand
        return None

    def UpdateState(self, CurrentSimNanos: int) -> None:
        t_sec = CurrentSimNanos * macros.NANO2SEC
        sc_in = self.sc_state_reader()
        ecl_in = self.eclipse_reader()
        r_BN_N = np.asarray(sc_in.r_BN_N, dtype=float)
        if np.linalg.norm(r_BN_N) < 1.0:
            r_BN_N = self.initial_r_BN_N
        shadow_factor = float(ecl_in.shadowFactor)
        in_eclipse = shadow_factor < 0.5

        if (
            not self._in_reset
            and not self._dead
            and self.scenario_cfg.halt_on_breach
            and self.battery_reader is not None
            and self.battery_reader.isWritten()
        ):
            bat_in = self.battery_reader()
            if bat_in.storageCapacity > 0.0:
                soc_pct = 100.0 * (bat_in.storageLevel / bat_in.storageCapacity)
                if soc_pct < self.spacecraft_cfg.battery.min_soc_pct - 1e-6:
                    self._dead = True

        panel_B = np.asarray(self.spacecraft_cfg.solar_array.panel_normal_B, dtype=float)

        if self._dead:
            ev = None
            act_name = "dead (low battery)"
            modes = {}
            explicit_set = set()
            bore_B = _resolve_boresight_B(self.spacecraft_cfg, self.default_act.boresight)
            dcm_BN = off_sun_dcm_BN(panel_B, self.sun_hat_N, 0.5 * math.pi)
            mrp = dcm_to_mrp(dcm_BN)
        else:
            ev = self._find_active_event(t_sec)

            if ev is None:
                act_name = self.default_act.name
                modes = dict(self.default_modes)
                explicit_set = self.default_explicit
                bore_B = _resolve_boresight_B(self.spacecraft_cfg, self.default_act.boresight)
                dcm_BN = _compute_pointing_dcm(
                    spacecraft_cfg=self.spacecraft_cfg,
                    solar_mode=self.solar_mode,
                    pointing=self.default_act.pointing,
                    boresight=self.default_act.boresight,
                    solar_fraction=self.default_act.solar_fraction,
                    off_sun_deg=self.default_act.off_sun_deg,
                    r_BN_N=r_BN_N,
                    sun_hat_N=self.sun_hat_N,
                    target_pos_N=None,
                )
                mrp = dcm_to_mrp(dcm_BN)
            else:
                act_name = ev.activity
                modes = dict(ev.component_modes)
                explicit_set = ev.explicit_components
                bore_B = _resolve_boresight_B(self.spacecraft_cfg, ev.boresight)
                if ev.pointing == "slew" and ev.slew_dcm_from is not None and ev.slew_dcm_to is not None:
                    if self.solar_mode == "zero_off_sun":
                        dcm_BN = off_sun_dcm_BN(panel_B, self.sun_hat_N, 0.5 * math.pi)
                        mrp = dcm_to_mrp(dcm_BN)
                    elif self.solar_mode == "fixed_fraction":
                        frac = max(0.0, min(1.0, ev.solar_fraction))
                        dcm_BN = off_sun_dcm_BN(panel_B, self.sun_hat_N, math.acos(frac))
                        mrp = dcm_to_mrp(dcm_BN)
                    else:
                        u = (t_sec - ev.start_sec) / max(1e-6, ev.end_sec - ev.start_sec)
                        mrp, dcm_BN = slerp_dcm_to_mrp(ev.slew_dcm_from, ev.slew_dcm_to, u)
                else:
                    dcm_BN = _compute_pointing_dcm(
                        spacecraft_cfg=self.spacecraft_cfg,
                        solar_mode=self.solar_mode,
                        pointing=ev.pointing,
                        boresight=ev.boresight,
                        solar_fraction=ev.solar_fraction,
                        off_sun_deg=ev.off_sun_deg,
                        r_BN_N=r_BN_N,
                        sun_hat_N=self.sun_hat_N,
                        target_pos_N=ev.target_pos_N,
                    )
                    mrp = dcm_to_mrp(dcm_BN)

        # Write spacecraft attitude state message consumed by Basilisk SimpleSolarPanel
        att_payload = messaging.SCStatesMsgPayload()
        if self.scenario_cfg.normalize_solar_distance:
            att_payload.r_BN_N = [0.0, 0.0, 0.0]
        else:
            att_payload.r_BN_N = sc_in.r_BN_N
        att_payload.v_BN_N = sc_in.v_BN_N
        att_payload.sigma_BN = mrp
        self.att_state_out_msg.write(att_payload, CurrentSimNanos)

        # Full 6-DOF state message (orbital position + kinematic attitude) for Vizard export
        viz_payload = messaging.SCStatesMsgPayload()
        viz_payload.r_BN_N = sc_in.r_BN_N
        viz_payload.v_BN_N = sc_in.v_BN_N
        viz_payload.r_CN_N = sc_in.r_CN_N
        viz_payload.v_CN_N = sc_in.v_CN_N
        viz_payload.sigma_BN = mrp
        self.viz_state_out_msg.write(viz_payload, CurrentSimNanos)

        # Update each component's Basilisk SimplePowerSink
        for comp_name, comp_spec in self.spacecraft_cfg.components.items():
            if self._dead:
                watts = 0.0
            else:
                mode_name = modes[comp_name]
                if (
                    self.scenario_cfg.auto_eclipse_heaters
                    and in_eclipse
                    and comp_spec.eclipse_mode is not None
                    and comp_name not in explicit_set
                ):
                    mode_name = comp_spec.eclipse_mode
                watts = comp_spec.power_for_mode(mode_name)
            self.component_sinks[comp_name].nodePowerOut = -watts

        if not self._in_reset:
            panel_N = normalize(dcm_BN.T @ panel_B)
            bore_N = normalize(dcm_BN.T @ bore_B)
            cos_raw = float(np.dot(panel_N, self.sun_hat_N))
            cos_clamped = max(-1.0, min(1.0, cos_raw))
            angle_deg = math.degrees(math.acos(cos_clamped))

            self.activity_log.append(act_name)
            self.sigma_log.append(mrp)
            self.panel_normal_N_log.append(panel_N)
            self.boresight_N_log.append(bore_N)
            if ev is not None and ev.target_pos_N is not None:
                self.target_pos_N_log.append(ev.target_pos_N.copy())
            else:
                self.target_pos_N_log.append(np.array([np.nan, np.nan, np.nan], dtype=float))
            self.panel_angle_deg_log.append(angle_deg)
            self.cosine_factor_log.append(max(0.0, cos_clamped))


def _apply_runtime_overrides(
    scenario_cfg: ScenarioConfig,
    *,
    altitude_km: float | None,
    inclination_deg: float | None,
    raan_deg: float | None,
    solar_mode: str | None,
    initial_soc_pct: float | None,
    num_orbits: float | None,
    halt_on_breach: bool | None = None,
    auto_slew: bool | None = None,
) -> ScenarioConfig:
    eff_scenario = scenario_cfg
    orb_updates: dict[str, Any] = {}
    if altitude_km is not None:
        orb_updates["altitude_km"] = float(altitude_km)
    if inclination_deg is not None:
        orb_updates["inclination_deg"] = float(inclination_deg)
    if raan_deg is not None:
        orb_updates["raan_deg"] = float(raan_deg)
    if num_orbits is not None:
        orb_updates["num_orbits"] = float(num_orbits)
    if orb_updates:
        eff_orbit = dataclasses.replace(eff_scenario.orbit, **orb_updates)
        eff_scenario = dataclasses.replace(eff_scenario, orbit=eff_orbit)

    scen_updates: dict[str, Any] = {}
    if solar_mode is not None:
        scen_updates["solar_mode"] = str(solar_mode)
    if initial_soc_pct is not None:
        scen_updates["initial_soc_pct"] = float(initial_soc_pct)
    if halt_on_breach is not None:
        scen_updates["halt_on_breach"] = bool(halt_on_breach)
    if auto_slew is not None:
        scen_updates["auto_slew"] = bool(auto_slew)
    if scen_updates:
        eff_scenario = dataclasses.replace(eff_scenario, **scen_updates)
    return eff_scenario


def _summarize_simulation(
    spacecraft_cfg: SpacecraftConfig,
    eff_scenario: ScenarioConfig,
    period_sec: float,
    init_soc: float,
    time_sec: np.ndarray,
    time_min: np.ndarray,
    shadow_factor: np.ndarray,
    solar_power_w: np.ndarray,
    total_load_w: np.ndarray,
    battery_soc_pct: np.ndarray,
) -> SimulationSummary:
    n_steps = len(time_sec)
    if n_steps > 1:
        dt_arr = np.diff(time_sec)
        total_sim_sec = max(1e-9, float(time_sec[-1] - time_sec[0]))
        energy_gen_wh = float(np.sum(solar_power_w[1:] * dt_arr) / 3600.0)
        energy_load_wh = float(np.sum(total_load_w[1:] * dt_arr) / 3600.0)
        sun_frac = float(np.sum(shadow_factor[1:] * dt_arr) / total_sim_sec)
        avg_solar_w = float(energy_gen_wh * 3600.0 / total_sim_sec)
        avg_load_w = float(energy_load_wh * 3600.0 / total_sim_sec)
    else:
        energy_gen_wh = 0.0
        energy_load_wh = 0.0
        sun_frac = float(shadow_factor[0]) if n_steps else 1.0
        avg_solar_w = float(solar_power_w[0]) if n_steps else 0.0
        avg_load_w = float(total_load_w[0]) if n_steps else 0.0

    min_idx = int(np.argmin(battery_soc_pct))
    min_soc_val = float(battery_soc_pct[min_idx])
    min_soc_time_min = float(time_min[min_idx])
    max_soc_val = float(np.max(battery_soc_pct))

    limit_pct = spacecraft_cfg.battery.min_soc_pct
    breach_indices = np.where(battery_soc_pct < limit_pct - 1e-6)[0]
    limit_broken = bool(len(breach_indices) > 0)
    first_breach_min = float(time_min[int(breach_indices[0])]) if limit_broken else None
    depleted_zero = bool(np.any(battery_soc_pct <= 1e-4))

    final_soc = float(battery_soc_pct[-1])
    net_soc_change = final_soc - init_soc
    net_gen_minus_load = energy_gen_wh - energy_load_wh
    saturated = max_soc_val >= 99.95
    if saturated and eff_scenario.orbit.num_orbits >= 2.0 and n_steps > 1 and time_sec[-1] > period_sec:
        prev_orb_soc = float(np.interp(float(time_sec[-1]) - period_sec, time_sec, battery_soc_pct))
        steady_state_ok = final_soc >= prev_orb_soc - 0.05
    else:
        steady_state_ok = saturated or (final_soc >= init_soc - 0.05)
    power_positive = bool(net_gen_minus_load >= -0.05 and steady_state_ok)

    return SimulationSummary(
        spacecraft_name=spacecraft_cfg.name,
        scenario_name=eff_scenario.name,
        altitude_km=eff_scenario.orbit.altitude_km,
        orbital_period_min=period_sec / 60.0,
        num_orbits=eff_scenario.orbit.num_orbits,
        solar_mode=eff_scenario.solar_mode,
        sunlight_fraction=sun_frac,
        eclipse_duration_min_per_orbit=(1.0 - sun_frac) * (period_sec / 60.0),
        initial_soc_pct=init_soc,
        final_soc_pct=final_soc,
        net_soc_change_pct=net_soc_change,
        min_soc_pct=min_soc_val,
        min_soc_time_min=min_soc_time_min,
        max_soc_pct=max_soc_val,
        min_soc_limit_pct=limit_pct,
        limit_broken=limit_broken,
        first_breach_time_min=first_breach_min,
        depleted_zero=depleted_zero,
        total_energy_generated_wh=energy_gen_wh,
        total_energy_consumed_wh=energy_load_wh,
        net_energy_generated_minus_load_wh=net_gen_minus_load,
        peak_solar_power_w=float(np.max(solar_power_w)),
        avg_solar_power_w=avg_solar_w,
        peak_load_power_w=float(np.max(total_load_w)),
        avg_load_power_w=avg_load_w,
        power_positive=power_positive,
        healthy=not limit_broken,
    )


def run_simulation(
    spacecraft_cfg: SpacecraftConfig,
    scenario_cfg: ScenarioConfig,
    *,
    altitude_km: float | None = None,
    inclination_deg: float | None = None,
    raan_deg: float | None = None,
    solar_mode: str | None = None,
    initial_soc_pct: float | None = None,
    num_orbits: float | None = None,
    halt_on_breach: bool | None = None,
    auto_slew: bool | None = None,
    vizard_save_path: str | Path | None = None,
) -> SimulationResult:
    """Execute a full Basilisk orbital & electrical power simulation."""
    eff_scenario = _apply_runtime_overrides(
        scenario_cfg,
        altitude_km=altitude_km,
        inclination_deg=inclination_deg,
        raan_deg=raan_deg,
        solar_mode=solar_mode,
        initial_soc_pct=initial_soc_pct,
        num_orbits=num_orbits,
        halt_on_breach=halt_on_breach,
        auto_slew=auto_slew,
    )

    if vizard_save_path is not None and Path(vizard_save_path).suffix.lower() != ".bin":
        raise ValueError("vizard_save_path must end with '.bin'")

    spacecraft_cfg.validate()
    eff_scenario.validate_against(spacecraft_cfg)

    alt_km = eff_scenario.orbit.altitude_km
    eff_solar_mode = eff_scenario.solar_mode
    init_soc = (
        eff_scenario.initial_soc_pct
        if eff_scenario.initial_soc_pct is not None
        else spacecraft_cfg.battery.default_initial_soc_pct
    )

    mu, req, r_orb, period_sec, f0_rad = compute_orbit_parameters(
        altitude_km=alt_km,
        start_at=eff_scenario.orbit.start_at,
        initial_true_anomaly_deg=eff_scenario.orbit.initial_true_anomaly_deg,
        inclination_deg=eff_scenario.orbit.inclination_deg,
        raan_deg=eff_scenario.orbit.raan_deg,
    )
    inc_rad = math.radians(eff_scenario.orbit.inclination_deg)
    raan_rad = math.radians(eff_scenario.orbit.raan_deg)
    total_duration_sec = eff_scenario.orbit.num_orbits * period_sec
    dt_sec = eff_scenario.orbit.time_step_sec
    sun_hat_N = np.array([1.0, 0.0, 0.0], dtype=float)

    resolved_events = _expand_events(
        spacecraft_cfg=spacecraft_cfg,
        scenario_cfg=eff_scenario,
        period_sec=period_sec,
        total_duration_sec=total_duration_sec,
        req_m=req,
        r_orb_m=r_orb,
        inc_rad=inc_rad,
        raan_rad=raan_rad,
        f0_rad=f0_rad,
        sun_hat_N=sun_hat_N,
        solar_mode=eff_solar_mode,
    )

    # 1. Initialize Basilisk simulation & process/task
    scSim = SimulationBaseClass.SimBaseClass()
    dynProcess = scSim.CreateNewProcess("epsSimProcess")
    dt_nanos = macros.sec2nano(dt_sec)
    dynTask = scSim.CreateNewTask("epsSimTask", dt_nanos)
    dynProcess.addTask(dynTask)

    # 2. Spacecraft orbital dynamics with Earth point-mass gravity
    scObject = spacecraft.Spacecraft()
    scObject.ModelTag = spacecraft_cfg.name
    scObject.hub.mHub = spacecraft_cfg.mass_kg

    gravFactory = simIncludeGravBody.gravBodyFactory()
    earth = gravFactory.createEarth()
    earth.isCentralBody = True
    gravFactory.addBodiesTo(scObject)

    oe = orbitalMotion.ClassicElements()
    oe.a = r_orb
    oe.e = 0.0
    oe.i = inc_rad
    oe.Omega = raan_rad
    oe.omega = 0.0
    oe.f = f0_rad
    rN, vN = orbitalMotion.elem2rv(mu, oe)
    scObject.hub.r_CN_NInit = rN
    scObject.hub.v_CN_NInit = vN

    # 3. Fixed Sun (1 AU along +X in orbital plane) & central Earth messages
    sunPayload = messaging.SpicePlanetStateMsgPayload()
    sunPayload.PositionVector = [astroConstants.AU * 1000.0, 0.0, 0.0]
    sunPayload.PlanetName = "sun"
    sunMsg = messaging.SpicePlanetStateMsg().write(sunPayload)

    earthPayload = messaging.SpicePlanetStateMsgPayload()
    earthPayload.PositionVector = [0.0, 0.0, 0.0]
    earthPayload.PlanetName = "earth"
    earthMsg = messaging.SpicePlanetStateMsg().write(earthPayload)

    # 4. Basilisk Eclipse module
    eclipseObj = eclipse.Eclipse()
    eclipseObj.ModelTag = "earthEclipse"
    eclipseObj.sunInMsg.subscribeTo(sunMsg)
    eclipseObj.addPlanetToModel(earthMsg)
    eclipseObj.addSpacecraftToModel(scObject.scStateOutMsg)

    # 5. One Basilisk SimplePowerSink per spacecraft component
    component_sinks: dict[str, simplePowerSink.SimplePowerSink] = {}
    for comp_name, comp_spec in spacecraft_cfg.components.items():
        sink = simplePowerSink.SimplePowerSink()
        sink.ModelTag = f"sink_{comp_name}"
        sink.nodePowerOut = -comp_spec.power_for_mode(comp_spec.default_mode)
        component_sinks[comp_name] = sink

    # 6. Battery & MissionActivityController (sets 3D attitude MRPs & component power states)
    battery = simpleBattery.SimpleBattery()
    battery.ModelTag = "mainBattery"
    battery.storageCapacity = spacecraft_cfg.battery.capacity_j
    battery.storedCharge_Init = spacecraft_cfg.battery.capacity_j * (init_soc / 100.0)

    controller = MissionActivityController(
        spacecraft_cfg=spacecraft_cfg,
        scenario_cfg=eff_scenario,
        solar_mode=eff_solar_mode,
        resolved_events=resolved_events,
        sun_hat_N=sun_hat_N,
        initial_r_BN_N=rN,
        sc_state_msg=scObject.scStateOutMsg,
        eclipse_msg=eclipseObj.eclipseOutMsgs[0],
        component_sinks=component_sinks,
        battery_msg=battery.batPowerOutMsg,
    )

    # 7. Basilisk SimpleSolarPanel
    solarPanel = simpleSolarPanel.SimpleSolarPanel()
    solarPanel.ModelTag = "solarArray"
    eff = spacecraft_cfg.solar_array.efficiency
    area = spacecraft_cfg.solar_array.max_power_w / (astroConstants.SOLAR_FLUX_EARTH * eff)
    solarPanel.setPanelParameters(
        list(spacecraft_cfg.solar_array.panel_normal_B),
        area,
        eff,
    )
    solarPanel.stateInMsg.subscribeTo(controller.att_state_out_msg)
    solarPanel.sunInMsg.subscribeTo(sunMsg)
    solarPanel.sunEclipseInMsg.subscribeTo(eclipseObj.eclipseOutMsgs[0])

    # 8. Connect solar panel + all component sinks to Basilisk SimpleBattery
    battery.addPowerNodeToModel(solarPanel.nodePowerOutMsg)
    for sink in component_sinks.values():
        battery.addPowerNodeToModel(sink.nodePowerOutMsg)

    # 9. Schedule models in deterministic priority order (all sinks at priority 70 > battery 40)
    scSim.AddModelToTask("epsSimTask", scObject, ModelPriority=100)
    scSim.AddModelToTask("epsSimTask", eclipseObj, ModelPriority=90)
    scSim.AddModelToTask("epsSimTask", controller, ModelPriority=80)
    scSim.AddModelToTask("epsSimTask", solarPanel, ModelPriority=70)
    for sink in component_sinks.values():
        scSim.AddModelToTask("epsSimTask", sink, ModelPriority=70)
    scSim.AddModelToTask("epsSimTask", battery, ModelPriority=40)

    # 10. Attach Basilisk message recorders
    scRec = scObject.scStateOutMsg.recorder()
    eclRec = eclipseObj.eclipseOutMsgs[0].recorder()
    panRec = solarPanel.nodePowerOutMsg.recorder()
    batRec = battery.batPowerOutMsg.recorder()
    sinkRecs = {name: sink.nodePowerOutMsg.recorder() for name, sink in component_sinks.items()}

    scSim.AddModelToTask("epsSimTask", scRec, ModelPriority=10)
    scSim.AddModelToTask("epsSimTask", eclRec, ModelPriority=10)
    scSim.AddModelToTask("epsSimTask", panRec, ModelPriority=10)
    scSim.AddModelToTask("epsSimTask", batRec, ModelPriority=10)
    for s_rec in sinkRecs.values():
        scSim.AddModelToTask("epsSimTask", s_rec, ModelPriority=10)

    if vizard_save_path is not None and vizSupport.vizFound:
        viz_out = Path(vizard_save_path).resolve()
        viz_out.parent.mkdir(parents=True, exist_ok=True)
        earth.planetBodyInMsg.subscribeTo(earthMsg)
        viz = vizSupport.enableUnityVisualization(
            scSim,
            "epsSimTask",
            scObject,
            saveFile=str(viz_out),
        )
        viz.scData[0].scStateInMsg.subscribeTo(controller.viz_state_out_msg)

    stop_nanos = macros.sec2nano(total_duration_sec)
    scSim.InitializeSimulation()
    scSim.ConfigureStopTime(stop_nanos)
    scSim.ExecuteSimulation()

    # 11. Extract recorded time series
    time_sec = np.asarray(batRec.times(), dtype=float) * macros.NANO2SEC
    n_steps = len(time_sec)
    time_min = time_sec / 60.0
    orbit_number = time_sec / period_sec

    r_BN_N_m = np.asarray(scRec.r_BN_N, dtype=float)[:n_steps]
    shadow_factor = np.asarray(eclRec.shadowFactor, dtype=float)[:n_steps]
    in_eclipse = shadow_factor < 0.5
    solar_power_w = np.asarray(panRec.netPower, dtype=float)[:n_steps]

    component_power_w: dict[str, np.ndarray] = {}
    total_load_w = np.zeros(n_steps, dtype=float)
    for name, s_rec in sinkRecs.items():
        comp_draw = -np.asarray(s_rec.netPower, dtype=float)[:n_steps]
        component_power_w[name] = comp_draw
        total_load_w += comp_draw

    net_power_w = np.asarray(batRec.currentNetPower, dtype=float)[:n_steps]
    battery_energy_wh = np.asarray(batRec.storageLevel, dtype=float)[:n_steps] / 3600.0
    battery_soc_pct = 100.0 * battery_energy_wh / spacecraft_cfg.battery.capacity_wh

    sigma_BN = np.asarray(controller.sigma_log[:n_steps], dtype=float)
    panel_normal_N = np.asarray(controller.panel_normal_N_log[:n_steps], dtype=float)
    boresight_N = np.asarray(controller.boresight_N_log[:n_steps], dtype=float)
    target_pos_N_m = np.asarray(controller.target_pos_N_log[:n_steps], dtype=float)
    panel_sun_angle_deg = np.asarray(controller.panel_angle_deg_log[:n_steps], dtype=float)
    cosine_factor = np.asarray(controller.cosine_factor_log[:n_steps], dtype=float)
    activity_series = controller.activity_log[:n_steps]

    summary = _summarize_simulation(
        spacecraft_cfg=spacecraft_cfg,
        eff_scenario=eff_scenario,
        period_sec=period_sec,
        init_soc=init_soc,
        time_sec=time_sec,
        time_min=time_min,
        shadow_factor=shadow_factor,
        solar_power_w=solar_power_w,
        total_load_w=total_load_w,
        battery_soc_pct=battery_soc_pct,
    )

    return SimulationResult(
        spacecraft=spacecraft_cfg,
        scenario=eff_scenario,
        orbital_period_sec=period_sec,
        altitude_km=alt_km,
        solar_mode=eff_solar_mode,
        time_sec=time_sec,
        time_min=time_min,
        orbit_number=orbit_number,
        r_BN_N_m=r_BN_N_m,
        sigma_BN=sigma_BN,
        panel_normal_N=panel_normal_N,
        boresight_N=boresight_N,
        target_pos_N_m=target_pos_N_m,
        sun_hat_N=sun_hat_N,
        shadow_factor=shadow_factor,
        in_eclipse=in_eclipse,
        panel_sun_angle_deg=panel_sun_angle_deg,
        cosine_factor=cosine_factor,
        solar_power_w=solar_power_w,
        total_load_w=total_load_w,
        net_power_w=net_power_w,
        battery_energy_wh=battery_energy_wh,
        battery_soc_pct=battery_soc_pct,
        component_power_w=component_power_w,
        activity_series=activity_series,
        resolved_events=resolved_events,
        summary=summary,
    )
