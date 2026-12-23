"""Basilisk SysModel controller driving kinematic 3D attitude pointing and component power sinks."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from Basilisk.architecture import messaging, sysModel
from Basilisk.simulation import simplePowerSink
from Basilisk.utilities import macros

from .constants import ECLIPSE_SHADOW_THRESHOLD
from .kinematics import dcm_to_mrp, dcm_to_quat, normalize, slerp_quat_to_mrp
from .models import ActivityTemplate, ScenarioConfig, SpacecraftConfig
from .schedule import (
    PointingRequest,
    ResolvedEvent,
    compute_pointing_dcm,
    resolve_boresight_B,
)

_NAN3 = np.array([np.nan, np.nan, np.nan], dtype=float)
_NAN3.setflags(write=False)


@dataclass(frozen=True)
class ControllerConfig:
    """Immutable mission, attitude, and schedule configuration for MissionActivityController."""

    spacecraft_cfg: SpacecraftConfig
    scenario_cfg: ScenarioConfig
    resolved_events: list[ResolvedEvent]
    sun_hat_N: np.ndarray
    initial_r_BN_N: np.ndarray


@dataclass(frozen=True)
class ControllerMessages:
    """Connected Basilisk input message handles and output component power sinks."""

    sc_state_msg: Any
    eclipse_msg: Any
    component_sinks: dict[str, simplePowerSink.SimplePowerSink]


@dataclass
class ControllerLogs:
    """Step-by-step telemetry recorded by MissionActivityController during execution."""

    activity_log: list[str] = field(default_factory=list)
    sigma_log: list[list[float]] = field(default_factory=list)
    panel_normal_N_log: list[np.ndarray] = field(default_factory=list)
    boresight_N_log: list[np.ndarray] = field(default_factory=list)
    target_pos_N_log: list[np.ndarray] = field(default_factory=list)
    panel_angle_deg_log: list[float] = field(default_factory=list)
    cosine_factor_log: list[float] = field(default_factory=list)

    def clear(self) -> None:
        """Reset all recorded telemetry lists at the start of a simulation run."""
        self.activity_log.clear()
        self.sigma_log.clear()
        self.panel_normal_N_log.clear()
        self.boresight_N_log.clear()
        self.target_pos_N_log.clear()
        self.panel_angle_deg_log.clear()
        self.cosine_factor_log.clear()


@dataclass
class _RuntimeState:
    in_reset: bool = False
    event_cursor: int = 0
    last_t_sec: float = -1.0
    last_sink_key: tuple[int | None, bool] | None = None


@dataclass(frozen=True)
class _DefaultProfile:
    activity: ActivityTemplate
    modes: Mapping[str, str]
    explicit: set[str]


@dataclass(frozen=True)
class _StaticAttitude:
    dcm_BN: np.ndarray
    mrp: list[float]
    panel_N: np.ndarray
    bore_N: np.ndarray
    panel_angle_deg: float
    cosine_factor: float


@dataclass(frozen=True)
class _CachedGeometry:
    panel_B: np.ndarray
    boresights_B: dict[str, np.ndarray]
    att_payload: Any
    static_attitudes: dict[tuple[str, str, float], _StaticAttitude]
    slew_quats: dict[int, tuple[np.ndarray, np.ndarray]]


@dataclass
class _ControllerRuntime:
    state: _RuntimeState
    defaults: _DefaultProfile
    geom: _CachedGeometry


@dataclass(frozen=True)
class _StepCommand:
    event: ResolvedEvent | None
    act_name: str
    modes: Mapping[str, str]
    explicit_set: set[str]
    bore_B: np.ndarray
    pose: tuple[np.ndarray, list[float]]
    static_att: _StaticAttitude | None = None


class MissionActivityController(sysModel.SysModel):
    """Basilisk SysModel driving kinematic 3D spacecraft attitude and component power sinks."""

    def __init__(self, config: ControllerConfig, messages: ControllerMessages) -> None:
        super().__init__()
        self.ModelTag = "missionActivityController"  # pylint: disable=invalid-name
        self._cfg = config
        self._msgs = self._bind_messages(messages)
        self.att_state_out_msg = messaging.SCStatesMsg()
        self.logs = ControllerLogs()

        activities = {**config.spacecraft_cfg.activities, **config.scenario_cfg.activities}
        default_act: ActivityTemplate = activities[config.scenario_cfg.default_activity]
        default_modes = {
            name: comp.default_mode for name, comp in config.spacecraft_cfg.components.items()
        }
        default_modes.update(config.scenario_cfg.default_component_modes)
        default_modes.update(default_act.component_modes)
        default_explicit = set(config.scenario_cfg.default_component_modes.keys()) | set(
            default_act.component_modes.keys()
        )
        att_payload = messaging.SCStatesMsgPayload()
        if config.scenario_cfg.normalize_solar_distance:
            att_payload.r_BN_N = [0.0, 0.0, 0.0]
        panel_B = np.asarray(config.spacecraft_cfg.solar_array.panel_normal_B, dtype=float)
        boresights_B = {
            name: resolve_boresight_B(config.spacecraft_cfg, name)
            for name in ("camera", "antenna", "panel")
        }
        slew_quats = {
            id(ev): (dcm_to_quat(ev.slew_dcm_from), dcm_to_quat(ev.slew_dcm_to))
            for ev in config.resolved_events
            if ev.pointing == "slew" and ev.slew_dcm_from is not None and ev.slew_dcm_to is not None
        }
        geom = _CachedGeometry(
            panel_B=panel_B,
            boresights_B=boresights_B,
            att_payload=att_payload,
            static_attitudes={},
            slew_quats=slew_quats,
        )
        self._runtime = _ControllerRuntime(
            state=_RuntimeState(),
            defaults=_DefaultProfile(
                activity=default_act,
                modes=default_modes,
                explicit=default_explicit,
            ),
            geom=geom,
        )
        if default_act.pointing in {"sun", "off_sun"}:
            self._get_static_attitude(default_act.pointing, default_act.boresight, default_act.off_sun_deg)

    @staticmethod
    def _bind_messages(messages: ControllerMessages) -> dict[str, Any]:
        sc_reader = messaging.SCStatesMsgReader()
        sc_reader.subscribeTo(messages.sc_state_msg)
        ecl_reader = messaging.EclipseMsgReader()
        ecl_reader.subscribeTo(messages.eclipse_msg)
        return {
            "sc_reader": sc_reader,
            "ecl_reader": ecl_reader,
            "component_sinks": messages.component_sinks,
        }

    def Reset(self, CurrentSimNanos: int) -> None:  # pylint: disable=invalid-name
        """Reset Basilisk controller state and telemetry buffers."""
        self._runtime = _ControllerRuntime(
            state=_RuntimeState(in_reset=True),
            defaults=self._runtime.defaults,
            geom=self._runtime.geom,
        )
        self.logs.clear()
        try:
            # Publish a valid t=0 attitude message for SimpleSolarPanel initialization;
            # in_reset=True suppresses _record_step so step 0 is not logged twice.
            self.UpdateState(CurrentSimNanos)
        finally:
            self._runtime.state.in_reset = False
            self._runtime.state.last_sink_key = None

    def _find_active_event(self, t_sec: float) -> ResolvedEvent | None:
        # resolved_events is sorted and non-overlapping, so event_cursor advances in O(1) amortized time.
        state = self._runtime.state
        if t_sec < state.last_t_sec:
            state.event_cursor = 0
        state.last_t_sec = t_sec

        events = self._cfg.resolved_events
        n_ev = len(events)
        while state.event_cursor < n_ev and events[state.event_cursor].end_sec - 1e-9 <= t_sec:
            state.event_cursor += 1

        if state.event_cursor < n_ev:
            cand = events[state.event_cursor]
            if cand.start_sec <= t_sec + 1e-9 and t_sec < cand.end_sec - 1e-9:
                return cand
        return None

    def _get_static_attitude(self, pointing: str, boresight: str, off_sun_deg: float) -> _StaticAttitude:
        geom = self._runtime.geom
        key = (pointing, boresight, float(off_sun_deg))
        cached = geom.static_attitudes.get(key)
        if cached is not None:
            return cached
        bore_B = geom.boresights_B.get(boresight, geom.panel_B)
        dcm_BN = compute_pointing_dcm(
            self._cfg.spacecraft_cfg,
            PointingRequest(
                pointing=pointing,
                boresight=boresight,
                off_sun_deg=off_sun_deg,
                r_BN_N=self._cfg.initial_r_BN_N,
                sun_hat_N=self._cfg.sun_hat_N,
            ),
        )
        panel_N = normalize(dcm_BN.T @ geom.panel_B)
        bore_N = normalize(dcm_BN.T @ bore_B)
        cos_clamped = max(-1.0, min(1.0, float(np.dot(panel_N, self._cfg.sun_hat_N))))
        static_att = _StaticAttitude(
            dcm_BN=dcm_BN,
            mrp=dcm_to_mrp(dcm_BN),
            panel_N=panel_N,
            bore_N=bore_N,
            panel_angle_deg=math.degrees(math.acos(cos_clamped)),
            cosine_factor=max(0.0, cos_clamped),
        )
        geom.static_attitudes[key] = static_att
        return static_att

    def _compute_slew_dcm(
        self,
        event: ResolvedEvent,
        t_sec: float,
    ) -> tuple[list[float], np.ndarray]:
        u_frac = (t_sec - event.start_sec) / max(1e-6, event.end_sec - event.start_sec)
        quats = self._runtime.geom.slew_quats.get(id(event))
        if quats is None:
            raise RuntimeError(f"Slew event '{event.label}' is missing resolved boundary DCMs.")
        return slerp_quat_to_mrp(quats[0], quats[1], u_frac)

    def _resolve_dynamic_r_BN_N(self, sc_in: Any) -> np.ndarray:
        r_BN_N = np.asarray(sc_in.r_BN_N, dtype=float)
        if (
            self._runtime.state.in_reset
            and abs(float(r_BN_N[0])) + abs(float(r_BN_N[1])) + abs(float(r_BN_N[2])) < 1.0
        ):
            # During Reset(), Spacecraft has not yet published its initial state message.
            return np.asarray(self._cfg.initial_r_BN_N, dtype=float)
        return r_BN_N

    def _compute_attitude_and_modes(
        self,
        t_sec: float,
        active_event: ResolvedEvent | None,
        sc_in: Any,
    ) -> _StepCommand:
        defaults = self._runtime.defaults
        geom = self._runtime.geom
        meta: tuple[str, Mapping[str, str], set[str], np.ndarray | None]
        if active_event is None:
            prof = (defaults.activity.pointing, defaults.activity.boresight, defaults.activity.off_sun_deg)
            meta = (defaults.activity.name, defaults.modes, defaults.explicit, None)
        else:
            prof = (active_event.pointing, active_event.boresight, active_event.off_sun_deg)
            meta = (
                active_event.activity,
                active_event.component_modes,
                active_event.explicit_components,
                active_event.target_pos_N,
            )
        bore_B = geom.boresights_B.get(prof[1], geom.panel_B)
        if prof[0] in {"sun", "off_sun"}:
            static_att = self._get_static_attitude(prof[0], prof[1], prof[2])
            return _StepCommand(
                active_event, meta[0], meta[1], meta[2],
                bore_B, (static_att.dcm_BN, static_att.mrp), static_att,
            )
        if active_event is not None and prof[0] == "slew" and id(active_event) in geom.slew_quats:
            mrp, dcm_BN = self._compute_slew_dcm(active_event, t_sec)
            return _StepCommand(active_event, meta[0], meta[1], meta[2], bore_B, (dcm_BN, mrp))

        pointing_request = PointingRequest(
            pointing=prof[0],
            boresight=prof[1],
            off_sun_deg=prof[2],
            r_BN_N=self._resolve_dynamic_r_BN_N(sc_in),
            sun_hat_N=self._cfg.sun_hat_N,
            target_pos_N=meta[3],
        )
        dcm_BN = compute_pointing_dcm(self._cfg.spacecraft_cfg, pointing_request)
        return _StepCommand(active_event, meta[0], meta[1], meta[2], bore_B, (dcm_BN, dcm_to_mrp(dcm_BN)))

    def _write_attitude_message(self, sc_in: Any, mrp: list[float], sim_nanos: int) -> None:
        att_payload = self._runtime.geom.att_payload
        if not self._cfg.scenario_cfg.normalize_solar_distance:
            att_payload.r_BN_N = sc_in.r_BN_N
        att_payload.v_BN_N = sc_in.v_BN_N
        att_payload.sigma_BN = mrp
        self.att_state_out_msg.write(att_payload, sim_nanos)

    def _command_component_sinks(self, cmd: _StepCommand, in_eclipse: bool) -> None:
        state = self._runtime.state
        sink_key = (None if cmd.event is None else id(cmd.event), in_eclipse)
        if sink_key == state.last_sink_key:
            return
        state.last_sink_key = sink_key
        sinks = self._msgs["component_sinks"]
        auto_heaters = self._cfg.scenario_cfg.auto_eclipse_heaters
        for comp_name, comp_spec in self._cfg.spacecraft_cfg.components.items():
            mode_name = cmd.modes[comp_name]
            if (
                auto_heaters
                and in_eclipse
                and comp_spec.eclipse_mode is not None
                and comp_name not in cmd.explicit_set
            ):
                mode_name = comp_spec.eclipse_mode
            # Basilisk SimplePowerSink expects negative Watts for load draw.
            sinks[comp_name].nodePowerOut = -comp_spec.power_for_mode(mode_name)

    def _record_step(self, cmd: _StepCommand) -> None:
        static_att = cmd.static_att
        if static_att is not None:
            panel_N = static_att.panel_N
            bore_N = static_att.bore_N
            panel_angle_deg = static_att.panel_angle_deg
            cosine_factor = static_att.cosine_factor
        else:
            dcm_BN = cmd.pose[0]
            panel_N = normalize(dcm_BN.T @ self._runtime.geom.panel_B)
            bore_N = normalize(dcm_BN.T @ cmd.bore_B)
            cos_clamped = max(-1.0, min(1.0, float(np.dot(panel_N, self._cfg.sun_hat_N))))
            panel_angle_deg = math.degrees(math.acos(cos_clamped))
            cosine_factor = max(0.0, cos_clamped)

        logs = self.logs
        logs.activity_log.append(cmd.act_name)
        logs.sigma_log.append(cmd.pose[1])
        logs.panel_normal_N_log.append(panel_N)
        logs.boresight_N_log.append(bore_N)
        target_vec = (
            cmd.event.target_pos_N
            if cmd.event is not None and cmd.event.target_pos_N is not None
            else _NAN3
        )
        logs.target_pos_N_log.append(target_vec)
        logs.panel_angle_deg_log.append(panel_angle_deg)
        logs.cosine_factor_log.append(cosine_factor)

    def UpdateState(self, CurrentSimNanos: int) -> None:  # pylint: disable=invalid-name
        """Update spacecraft pointing MRP and component power sinks at one simulation step."""
        sc_in = self._msgs["sc_reader"]()
        ecl_in = self._msgs["ecl_reader"]()
        t_sec = CurrentSimNanos * macros.NANO2SEC
        active_event = self._find_active_event(t_sec)
        cmd = self._compute_attitude_and_modes(t_sec, active_event, sc_in)

        self._write_attitude_message(sc_in, cmd.pose[1], CurrentSimNanos)
        self._command_component_sinks(cmd, float(ecl_in.shadowFactor) < ECLIPSE_SHADOW_THRESHOLD)
        if not self._runtime.state.in_reset:
            self._record_step(cmd)
