"""Basilisk SysModel controller driving kinematic 3D attitude pointing and component power sinks."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from Basilisk.architecture import messaging, sysModel
from Basilisk.simulation import simplePowerSink
from Basilisk.utilities import macros

from .kinematics import dcm_to_mrp, normalize, off_sun_dcm_BN, slerp_dcm_to_mrp
from .models import ActivityTemplate, ScenarioConfig, SpacecraftConfig
from .schedule import (
    PointingRequest,
    ResolvedEvent,
    compute_pointing_dcm,
    resolve_boresight_B,
)


@dataclass(frozen=True)
class ControllerConfig:
    """Immutable mission, attitude, and schedule configuration for MissionActivityController."""

    spacecraft_cfg: SpacecraftConfig
    scenario_cfg: ScenarioConfig
    solar_mode: str
    resolved_events: list[ResolvedEvent]
    sun_hat_N: np.ndarray
    initial_r_BN_N: np.ndarray


@dataclass(frozen=True)
class ControllerMessages:
    """Connected Basilisk input message handles and output component power sinks."""

    sc_state_msg: Any
    eclipse_msg: Any
    component_sinks: dict[str, simplePowerSink.SimplePowerSink]
    battery_msg: Any = None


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
    dead: bool = False
    event_cursor: int = 0
    last_t_sec: float = -1.0


@dataclass(frozen=True)
class _DefaultProfile:
    activity: ActivityTemplate
    modes: dict[str, str]
    explicit: set[str]


@dataclass
class _ControllerRuntime:
    state: _RuntimeState
    defaults: _DefaultProfile


@dataclass(frozen=True)
class _StepCommand:
    event: ResolvedEvent | None
    act_name: str
    modes: dict[str, str]
    explicit_set: set[str]
    bore_B: np.ndarray
    dcm_BN: np.ndarray
    mrp: list[float]


class MissionActivityController(sysModel.SysModel):
    """Basilisk SysModel driving kinematic 3D spacecraft attitude and component power sinks."""

    def __init__(self, config: ControllerConfig, messages: ControllerMessages) -> None:
        super().__init__()
        self.ModelTag = "missionActivityController"  # pylint: disable=invalid-name
        self._cfg = config
        self._msgs = self._bind_messages(messages)
        self.att_state_out_msg = messaging.SCStatesMsg()
        self.viz_state_out_msg = messaging.SCStatesMsg()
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
        self._runtime = _ControllerRuntime(
            state=_RuntimeState(),
            defaults=_DefaultProfile(
                activity=default_act,
                modes=default_modes,
                explicit=default_explicit,
            ),
        )

    @staticmethod
    def _bind_messages(messages: ControllerMessages) -> dict[str, Any]:
        sc_reader = messaging.SCStatesMsgReader()
        sc_reader.subscribeTo(messages.sc_state_msg)
        ecl_reader = messaging.EclipseMsgReader()
        ecl_reader.subscribeTo(messages.eclipse_msg)
        bat_reader = (
            messages.battery_msg.addSubscriber() if messages.battery_msg is not None else None
        )
        return {
            "sc_reader": sc_reader,
            "ecl_reader": ecl_reader,
            "bat_reader": bat_reader,
            "component_sinks": messages.component_sinks,
        }

    def Reset(self, CurrentSimNanos: int) -> None:  # pylint: disable=invalid-name
        """Reset Basilisk controller state and telemetry buffers."""
        self._runtime = _ControllerRuntime(
            state=_RuntimeState(in_reset=True),
            defaults=self._runtime.defaults,
        )
        self.logs.clear()
        try:
            self.UpdateState(CurrentSimNanos)
        finally:
            self._runtime.state.in_reset = False

    def _find_active_event(self, t_sec: float) -> ResolvedEvent | None:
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

    def _check_breach_latch(self) -> None:
        state = self._runtime.state
        bat_reader = self._msgs["bat_reader"]
        if (
            not state.in_reset
            and not state.dead
            and self._cfg.scenario_cfg.halt_on_breach
            and bat_reader is not None
            and bat_reader.isWritten()
        ):
            bat_in = bat_reader()
            if bat_in.storageCapacity > 0.0:
                soc_pct = 100.0 * (bat_in.storageLevel / bat_in.storageCapacity)
                if soc_pct < self._cfg.spacecraft_cfg.battery.min_soc_pct - 1e-6:
                    state.dead = True

    def _compute_slew_dcm(
        self,
        event: ResolvedEvent,
        t_sec: float,
        panel_B: np.ndarray,
    ) -> tuple[list[float], np.ndarray]:
        if self._cfg.solar_mode == "zero_off_sun":
            dcm_BN = off_sun_dcm_BN(panel_B, self._cfg.sun_hat_N, 0.5 * math.pi)
            return dcm_to_mrp(dcm_BN), dcm_BN
        if self._cfg.solar_mode == "fixed_fraction":
            fraction = max(0.0, min(1.0, event.solar_fraction))
            dcm_BN = off_sun_dcm_BN(panel_B, self._cfg.sun_hat_N, math.acos(fraction))
            return dcm_to_mrp(dcm_BN), dcm_BN
        u_frac = (t_sec - event.start_sec) / max(1e-6, event.end_sec - event.start_sec)
        if event.slew_dcm_from is None or event.slew_dcm_to is None:
            raise RuntimeError(f"Slew event '{event.label}' is missing resolved boundary DCMs.")
        return slerp_dcm_to_mrp(event.slew_dcm_from, event.slew_dcm_to, u_frac)

    def _compute_attitude_and_modes(
        self,
        t_sec: float,
        r_BN_N: np.ndarray,
        panel_B: np.ndarray,
    ) -> _StepCommand:
        state = self._runtime.state
        defaults = self._runtime.defaults
        if state.dead:
            boresight_B = resolve_boresight_B(self._cfg.spacecraft_cfg, defaults.activity.boresight)
            dcm_BN = off_sun_dcm_BN(panel_B, self._cfg.sun_hat_N, 0.5 * math.pi)
            return _StepCommand(None, "dead (low battery)", {}, set(), boresight_B, dcm_BN, dcm_to_mrp(dcm_BN))

        active_event = self._find_active_event(t_sec)
        if active_event is None:
            boresight_B = resolve_boresight_B(self._cfg.spacecraft_cfg, defaults.activity.boresight)
            pointing_request = PointingRequest(
                pointing=defaults.activity.pointing,
                boresight=defaults.activity.boresight,
                solar_fraction=defaults.activity.solar_fraction,
                off_sun_deg=defaults.activity.off_sun_deg,
                r_BN_N=r_BN_N,
                sun_hat_N=self._cfg.sun_hat_N,
            )
            dcm_BN = compute_pointing_dcm(self._cfg.spacecraft_cfg, self._cfg.solar_mode, pointing_request)
            return _StepCommand(
                None,
                defaults.activity.name,
                dict(defaults.modes),
                defaults.explicit,
                boresight_B,
                dcm_BN,
                dcm_to_mrp(dcm_BN),
            )

        boresight_B = resolve_boresight_B(self._cfg.spacecraft_cfg, active_event.boresight)
        if (
            active_event.pointing == "slew"
            and active_event.slew_dcm_from is not None
            and active_event.slew_dcm_to is not None
        ):
            mrp, dcm_BN = self._compute_slew_dcm(active_event, t_sec, panel_B)
        else:
            pointing_request = PointingRequest(
                pointing=active_event.pointing,
                boresight=active_event.boresight,
                solar_fraction=active_event.solar_fraction,
                off_sun_deg=active_event.off_sun_deg,
                r_BN_N=r_BN_N,
                sun_hat_N=self._cfg.sun_hat_N,
                target_pos_N=active_event.target_pos_N,
            )
            dcm_BN = compute_pointing_dcm(self._cfg.spacecraft_cfg, self._cfg.solar_mode, pointing_request)
            mrp = dcm_to_mrp(dcm_BN)
        return _StepCommand(
            active_event,
            active_event.activity,
            dict(active_event.component_modes),
            active_event.explicit_components,
            boresight_B,
            dcm_BN,
            mrp,
        )

    def _write_state_messages(self, sc_in: Any, mrp: list[float], sim_nanos: int) -> None:
        att_payload = messaging.SCStatesMsgPayload()
        att_payload.r_BN_N = [0.0, 0.0, 0.0] if self._cfg.scenario_cfg.normalize_solar_distance else sc_in.r_BN_N
        att_payload.v_BN_N = sc_in.v_BN_N
        att_payload.sigma_BN = mrp
        self.att_state_out_msg.write(att_payload, sim_nanos)

        viz_payload = messaging.SCStatesMsgPayload()
        viz_payload.r_BN_N = sc_in.r_BN_N
        viz_payload.v_BN_N = sc_in.v_BN_N
        viz_payload.r_CN_N = sc_in.r_CN_N
        viz_payload.v_CN_N = sc_in.v_CN_N
        viz_payload.sigma_BN = mrp
        self.viz_state_out_msg.write(viz_payload, sim_nanos)

    def _command_component_sinks(self, cmd: _StepCommand, in_eclipse: bool) -> None:
        sinks = self._msgs["component_sinks"]
        is_dead = self._runtime.state.dead
        for comp_name, comp_spec in self._cfg.spacecraft_cfg.components.items():
            if is_dead:
                watts = 0.0
            else:
                mode_name = cmd.modes[comp_name]
                if (
                    self._cfg.scenario_cfg.auto_eclipse_heaters
                    and in_eclipse
                    and comp_spec.eclipse_mode is not None
                    and comp_name not in cmd.explicit_set
                ):
                    mode_name = comp_spec.eclipse_mode
                watts = comp_spec.power_for_mode(mode_name)
            sinks[comp_name].nodePowerOut = -watts

    def _record_step(self, cmd: _StepCommand, panel_B: np.ndarray) -> None:
        panel_N = normalize(cmd.dcm_BN.T @ panel_B)
        bore_N = normalize(cmd.dcm_BN.T @ cmd.bore_B)
        cos_clamped = max(-1.0, min(1.0, float(np.dot(panel_N, self._cfg.sun_hat_N))))

        self.logs.activity_log.append(cmd.act_name)
        self.logs.sigma_log.append(cmd.mrp)
        self.logs.panel_normal_N_log.append(panel_N)
        self.logs.boresight_N_log.append(bore_N)
        target_vec = (
            cmd.event.target_pos_N.copy()
            if cmd.event is not None and cmd.event.target_pos_N is not None
            else np.array([np.nan, np.nan, np.nan], dtype=float)
        )
        self.logs.target_pos_N_log.append(target_vec)
        self.logs.panel_angle_deg_log.append(math.degrees(math.acos(cos_clamped)))
        self.logs.cosine_factor_log.append(max(0.0, cos_clamped))

    def UpdateState(self, CurrentSimNanos: int) -> None:  # pylint: disable=invalid-name
        """Update spacecraft pointing MRP, component power sinks, and Vizard state at one sim step."""
        sc_in = self._msgs["sc_reader"]()
        ecl_in = self._msgs["ecl_reader"]()
        r_BN_N = np.asarray(sc_in.r_BN_N, dtype=float)
        if np.linalg.norm(r_BN_N) < 1.0:
            r_BN_N = np.asarray(self._cfg.initial_r_BN_N, dtype=float)

        self._check_breach_latch()
        panel_B = np.asarray(self._cfg.spacecraft_cfg.solar_array.panel_normal_B, dtype=float)
        cmd = self._compute_attitude_and_modes(CurrentSimNanos * macros.NANO2SEC, r_BN_N, panel_B)

        self._write_state_messages(sc_in, cmd.mrp, CurrentSimNanos)
        self._command_component_sinks(cmd, float(ecl_in.shadowFactor) < 0.5)
        if not self._runtime.state.in_reset:
            self._record_step(cmd, panel_B)
