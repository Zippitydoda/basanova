"""Basilisk (BSK) orbital, eclipse, attitude-pointing, and electrical power simulation engine."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from Basilisk.architecture import astroConstants, messaging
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

from .constants import compute_orbit_parameters
from .controller import ControllerConfig, ControllerMessages, MissionActivityController
from .models import ScenarioConfig, SpacecraftConfig
from .schedule import OrbitFrameParams, ResolvedEvent, expand_events, find_missing_slew_warnings

__all__ = [
    "MissionActivityController",
    "ResolvedEvent",
    "SimulationOverrides",
    "SimulationResult",
    "SimulationSummary",
    "compute_orbit_parameters",
    "find_missing_slew_warnings",
    "run_simulation",
]


@dataclass(frozen=True)
class SimulationOverrides:  # pylint: disable=too-many-instance-attributes
    """Optional runtime overrides applied on top of a loaded ScenarioConfig."""

    altitude_km: float | None = None
    inclination_deg: float | None = None
    raan_deg: float | None = None
    solar_mode: str | None = None
    initial_soc_pct: float | None = None
    num_orbits: float | None = None
    halt_on_breach: bool | None = None
    auto_slew: bool | None = None


@dataclass(frozen=True)
class SimulationSummary:  # pylint: disable=too-many-instance-attributes
    """High-level EPS mission KPIs, energy totals, and battery health verdict."""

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
class SimulationResult:  # pylint: disable=too-many-instance-attributes
    """Complete time-series telemetry and mission summary from a Basilisk EPS run."""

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


def _apply_runtime_overrides(
    scenario_cfg: ScenarioConfig,
    overrides: SimulationOverrides,
) -> ScenarioConfig:
    effective_scenario = scenario_cfg
    orbit_updates: dict[str, Any] = {}
    for field_name in ("altitude_km", "inclination_deg", "raan_deg", "num_orbits"):
        value = getattr(overrides, field_name)
        if value is not None:
            orbit_updates[field_name] = float(value)
    if orbit_updates:
        effective_scenario = dataclasses.replace(
            effective_scenario,
            orbit=dataclasses.replace(effective_scenario.orbit, **orbit_updates),
        )

    scenario_updates: dict[str, Any] = {}
    if overrides.solar_mode is not None:
        scenario_updates["solar_mode"] = str(overrides.solar_mode)
    if overrides.initial_soc_pct is not None:
        scenario_updates["initial_soc_pct"] = float(overrides.initial_soc_pct)
    if overrides.halt_on_breach is not None:
        scenario_updates["halt_on_breach"] = bool(overrides.halt_on_breach)
    if overrides.auto_slew is not None:
        scenario_updates["auto_slew"] = bool(overrides.auto_slew)
    if scenario_updates:
        effective_scenario = dataclasses.replace(effective_scenario, **scenario_updates)
    return effective_scenario


@dataclass(frozen=True)
class _SummaryInputs:
    spacecraft_cfg: SpacecraftConfig
    effective_scenario: ScenarioConfig
    period_sec: float
    initial_soc_pct: float


def _integrate_energies(
    time_sec: np.ndarray,
    shadow_factor: np.ndarray,
    solar_power_w: np.ndarray,
    total_load_w: np.ndarray,
) -> tuple[float, float, float, float, float]:
    n_steps = len(time_sec)
    if n_steps <= 1:
        sun_frac = float(shadow_factor[0]) if n_steps else 1.0
        avg_solar_w = float(solar_power_w[0]) if n_steps else 0.0
        avg_load_w = float(total_load_w[0]) if n_steps else 0.0
        return 0.0, 0.0, sun_frac, avg_solar_w, avg_load_w

    dt_arr = np.diff(time_sec)
    total_sim_sec = max(1e-9, float(time_sec[-1] - time_sec[0]))
    energy_gen_wh = float(np.sum(solar_power_w[1:] * dt_arr) / 3600.0)
    energy_load_wh = float(np.sum(total_load_w[1:] * dt_arr) / 3600.0)
    sun_frac = float(np.sum(shadow_factor[1:] * dt_arr) / total_sim_sec)
    return (
        energy_gen_wh,
        energy_load_wh,
        sun_frac,
        energy_gen_wh * 3600.0 / total_sim_sec,
        energy_load_wh * 3600.0 / total_sim_sec,
    )


def _is_power_positive(
    meta: _SummaryInputs,
    time_sec: np.ndarray,
    battery_soc_pct: np.ndarray,
    net_gen_minus_load: float,
    max_soc_val: float,
) -> bool:
    saturated = max_soc_val >= 99.95
    final_soc = float(battery_soc_pct[-1])
    if (
        saturated
        and meta.effective_scenario.orbit.num_orbits >= 2.0
        and len(time_sec) > 1
        and time_sec[-1] > meta.period_sec
    ):
        prev_orbit_soc = float(np.interp(float(time_sec[-1]) - meta.period_sec, time_sec, battery_soc_pct))
        steady_state_ok = final_soc >= prev_orbit_soc - 0.05
    else:
        steady_state_ok = saturated or (final_soc >= meta.initial_soc_pct - 0.05)
    return bool(net_gen_minus_load >= -0.05 and steady_state_ok)


@dataclass(frozen=True)
class _SummaryArrays:
    shadow_factor: np.ndarray
    solar_power_w: np.ndarray
    total_load_w: np.ndarray
    battery_soc_pct: np.ndarray


def _summarize_simulation(
    meta: _SummaryInputs,
    time_sec: np.ndarray,
    arrays: _SummaryArrays,
) -> SimulationSummary:
    energy_gen_wh, energy_load_wh, sun_frac, avg_solar_w, avg_load_w = _integrate_energies(
        time_sec, arrays.shadow_factor, arrays.solar_power_w, arrays.total_load_w
    )
    min_idx = int(np.argmin(arrays.battery_soc_pct))
    max_soc_pct = float(np.max(arrays.battery_soc_pct))
    breach_indices = np.where(arrays.battery_soc_pct < meta.spacecraft_cfg.battery.min_soc_pct - 1e-6)[0]

    return SimulationSummary(
        spacecraft_name=meta.spacecraft_cfg.name,
        scenario_name=meta.effective_scenario.name,
        altitude_km=meta.effective_scenario.orbit.altitude_km,
        orbital_period_min=meta.period_sec / 60.0,
        num_orbits=meta.effective_scenario.orbit.num_orbits,
        solar_mode=meta.effective_scenario.solar_mode,
        sunlight_fraction=sun_frac,
        eclipse_duration_min_per_orbit=(1.0 - sun_frac) * (meta.period_sec / 60.0),
        initial_soc_pct=meta.initial_soc_pct,
        final_soc_pct=float(arrays.battery_soc_pct[-1]),
        net_soc_change_pct=float(arrays.battery_soc_pct[-1]) - meta.initial_soc_pct,
        min_soc_pct=float(arrays.battery_soc_pct[min_idx]),
        min_soc_time_min=float(time_sec[min_idx] / 60.0),
        max_soc_pct=max_soc_pct,
        min_soc_limit_pct=meta.spacecraft_cfg.battery.min_soc_pct,
        limit_broken=bool(len(breach_indices) > 0),
        first_breach_time_min=float(time_sec[int(breach_indices[0])] / 60.0) if len(breach_indices) > 0 else None,
        depleted_zero=bool(np.any(arrays.battery_soc_pct <= 1e-4)),
        total_energy_generated_wh=energy_gen_wh,
        total_energy_consumed_wh=energy_load_wh,
        net_energy_generated_minus_load_wh=energy_gen_wh - energy_load_wh,
        peak_solar_power_w=float(np.max(arrays.solar_power_w)),
        avg_solar_power_w=avg_solar_w,
        peak_load_power_w=float(np.max(arrays.total_load_w)),
        avg_load_power_w=avg_load_w,
        power_positive=_is_power_positive(
            meta, time_sec, arrays.battery_soc_pct, energy_gen_wh - energy_load_wh, max_soc_pct
        ),
        healthy=len(breach_indices) == 0,
    )


@dataclass(frozen=True)
class _OrbitalBodies:
    sc_obj: spacecraft.Spacecraft
    grav_factory: Any
    earth: Any
    earth_msg: Any
    sun_msg: Any
    eclipse_obj: Any


@dataclass(frozen=True)
class _PowerSubsystem:
    component_sinks: dict[str, simplePowerSink.SimplePowerSink]
    battery: simpleBattery.SimpleBattery
    solar_panel: simpleSolarPanel.SimpleSolarPanel
    controller: MissionActivityController


@dataclass(frozen=True)
class _SceneContext:
    spacecraft_cfg: SpacecraftConfig
    effective_scenario: ScenarioConfig
    mu: float
    params: OrbitFrameParams
    resolved_events: list[ResolvedEvent]
    initial_soc_pct: float


@dataclass(frozen=True)
class _SceneHandles:
    sc_sim: SimulationBaseClass.SimBaseClass
    controller: MissionActivityController
    recorders: dict[str, Any]
    keepalive: tuple[Any, ...] = ()  # Retain Basilisk SWIG objects across helper return


def _setup_spacecraft_and_bodies(
    spacecraft_cfg: SpacecraftConfig,
    mu: float,
    params: OrbitFrameParams,
) -> _OrbitalBodies:
    sc_obj = spacecraft.Spacecraft()
    sc_obj.ModelTag = spacecraft_cfg.name
    sc_obj.hub.mHub = spacecraft_cfg.mass_kg

    grav_factory = simIncludeGravBody.gravBodyFactory()
    earth = grav_factory.createEarth()
    earth.isCentralBody = True
    grav_factory.addBodiesTo(sc_obj)

    oe: Any = orbitalMotion.ClassicElements()
    oe.a = params.r_orb_m
    oe.e = 0.0
    oe.i = params.inc_rad
    oe.Omega = params.raan_rad
    oe.omega = 0.0
    oe.f = params.f0_rad
    r_init_N, v_init_N = orbitalMotion.elem2rv(mu, oe)
    sc_obj.hub.r_CN_NInit = r_init_N
    sc_obj.hub.v_CN_NInit = v_init_N

    sun_payload = messaging.SpicePlanetStateMsgPayload()
    sun_payload.PositionVector = [astroConstants.AU * 1000.0, 0.0, 0.0]
    sun_payload.PlanetName = "sun"
    sun_msg = messaging.SpicePlanetStateMsg().write(sun_payload)

    earth_payload = messaging.SpicePlanetStateMsgPayload()
    earth_payload.PositionVector = [0.0, 0.0, 0.0]
    earth_payload.PlanetName = "earth"
    earth_msg = messaging.SpicePlanetStateMsg().write(earth_payload)

    eclipse_obj = eclipse.Eclipse()
    eclipse_obj.ModelTag = "earthEclipse"
    eclipse_obj.sunInMsg.subscribeTo(sun_msg)
    eclipse_obj.addPlanetToModel(earth_msg)
    eclipse_obj.addSpacecraftToModel(sc_obj.scStateOutMsg)

    return _OrbitalBodies(
        sc_obj=sc_obj,
        grav_factory=grav_factory,
        earth=earth,
        earth_msg=earth_msg,
        sun_msg=sun_msg,
        eclipse_obj=eclipse_obj,
    )


def _build_power_subsystem(
    ctx: _SceneContext,
    bodies: _OrbitalBodies,
) -> _PowerSubsystem:
    component_sinks: dict[str, simplePowerSink.SimplePowerSink] = {}
    for comp_name, comp_spec in ctx.spacecraft_cfg.components.items():
        sink = simplePowerSink.SimplePowerSink()
        sink.ModelTag = f"sink_{comp_name}"
        sink.nodePowerOut = -comp_spec.power_for_mode(comp_spec.default_mode)
        component_sinks[comp_name] = sink

    battery = simpleBattery.SimpleBattery()
    battery.ModelTag = "mainBattery"
    battery.storageCapacity = ctx.spacecraft_cfg.battery.capacity_j
    battery.storedCharge_Init = ctx.spacecraft_cfg.battery.capacity_j * (ctx.initial_soc_pct / 100.0)

    controller = MissionActivityController(
        ControllerConfig(
            spacecraft_cfg=ctx.spacecraft_cfg,
            scenario_cfg=ctx.effective_scenario,
            solar_mode=ctx.params.solar_mode,
            resolved_events=ctx.resolved_events,
            sun_hat_N=ctx.params.sun_hat_N,
            initial_r_BN_N=np.asarray(bodies.sc_obj.hub.r_CN_NInit, dtype=float),
        ),
        ControllerMessages(
            sc_state_msg=bodies.sc_obj.scStateOutMsg,
            eclipse_msg=bodies.eclipse_obj.eclipseOutMsgs[0],
            component_sinks=component_sinks,
            battery_msg=battery.batPowerOutMsg,
        ),
    )

    solar_panel = simpleSolarPanel.SimpleSolarPanel()
    solar_panel.ModelTag = "solarArray"
    panel_efficiency = ctx.spacecraft_cfg.solar_array.efficiency
    panel_area_m2 = ctx.spacecraft_cfg.solar_array.max_power_w / (
        astroConstants.SOLAR_FLUX_EARTH * panel_efficiency
    )
    solar_panel.setPanelParameters(
        list(ctx.spacecraft_cfg.solar_array.panel_normal_B), panel_area_m2, panel_efficiency
    )
    solar_panel.stateInMsg.subscribeTo(controller.att_state_out_msg)
    solar_panel.sunInMsg.subscribeTo(bodies.sun_msg)
    solar_panel.sunEclipseInMsg.subscribeTo(bodies.eclipse_obj.eclipseOutMsgs[0])

    battery.addPowerNodeToModel(solar_panel.nodePowerOutMsg)
    for sink in component_sinks.values():
        battery.addPowerNodeToModel(sink.nodePowerOutMsg)

    return _PowerSubsystem(
        component_sinks=component_sinks,
        battery=battery,
        solar_panel=solar_panel,
        controller=controller,
    )


def _attach_recorders(
    sc_sim: SimulationBaseClass.SimBaseClass,
    bodies: _OrbitalBodies,
    power: _PowerSubsystem,
) -> dict[str, Any]:
    recorders: dict[str, Any] = {
        "sc_rec": bodies.sc_obj.scStateOutMsg.recorder(),
        "ecl_rec": bodies.eclipse_obj.eclipseOutMsgs[0].recorder(),
        "pan_rec": power.solar_panel.nodePowerOutMsg.recorder(),
        "bat_rec": power.battery.batPowerOutMsg.recorder(),
        "sink_recs": {name: sink.nodePowerOutMsg.recorder() for name, sink in power.component_sinks.items()},
    }
    for key in ("sc_rec", "ecl_rec", "pan_rec", "bat_rec"):
        sc_sim.AddModelToTask("epsSimTask", recorders[key], ModelPriority=10)
    for s_rec in recorders["sink_recs"].values():
        sc_sim.AddModelToTask("epsSimTask", s_rec, ModelPriority=10)
    return recorders


def _wire_vizard(
    sc_sim: SimulationBaseClass.SimBaseClass,
    bodies: _OrbitalBodies,
    controller: MissionActivityController,
    vizard_save_path: str | Path | None,
) -> Any:
    if vizard_save_path is None or not vizSupport.vizFound:
        return None
    viz_out = Path(vizard_save_path).resolve()
    viz_out.parent.mkdir(parents=True, exist_ok=True)
    bodies.earth.planetBodyInMsg.subscribeTo(bodies.earth_msg)
    viz = vizSupport.enableUnityVisualization(sc_sim, "epsSimTask", bodies.sc_obj, saveFile=str(viz_out))
    if viz is not None:
        viz.scData[0].scStateInMsg.subscribeTo(controller.viz_state_out_msg)
    return viz


def _build_basilisk_scene(ctx: _SceneContext, vizard_save_path: str | Path | None) -> _SceneHandles:
    sc_sim = SimulationBaseClass.SimBaseClass()
    dyn_process = sc_sim.CreateNewProcess("epsSimProcess")
    dyn_task = sc_sim.CreateNewTask("epsSimTask", macros.sec2nano(ctx.effective_scenario.orbit.time_step_sec))
    dyn_process.addTask(dyn_task)

    bodies = _setup_spacecraft_and_bodies(ctx.spacecraft_cfg, ctx.mu, ctx.params)
    power = _build_power_subsystem(ctx, bodies)

    # All sinks share priority 70 (> battery 40) so >30 sinks never push priority negative
    sc_sim.AddModelToTask("epsSimTask", bodies.sc_obj, ModelPriority=100)
    sc_sim.AddModelToTask("epsSimTask", bodies.eclipse_obj, ModelPriority=90)
    sc_sim.AddModelToTask("epsSimTask", power.controller, ModelPriority=80)
    sc_sim.AddModelToTask("epsSimTask", power.solar_panel, ModelPriority=70)
    for sink in power.component_sinks.values():
        sc_sim.AddModelToTask("epsSimTask", sink, ModelPriority=70)
    sc_sim.AddModelToTask("epsSimTask", power.battery, ModelPriority=40)

    recorders = _attach_recorders(sc_sim, bodies, power)
    viz = _wire_vizard(sc_sim, bodies, power.controller, vizard_save_path)

    return _SceneHandles(
        sc_sim=sc_sim,
        controller=power.controller,
        recorders=recorders,
        keepalive=(dyn_process, dyn_task, bodies, power, viz),
    )


def _extract_telemetry(ctx: _SceneContext, scene: _SceneHandles) -> SimulationResult:
    time_sec = np.asarray(scene.recorders["bat_rec"].times(), dtype=float) * macros.NANO2SEC
    n_steps = len(time_sec)
    shadow_factor = np.asarray(scene.recorders["ecl_rec"].shadowFactor, dtype=float)[:n_steps]
    solar_power_w = np.asarray(scene.recorders["pan_rec"].netPower, dtype=float)[:n_steps]

    component_power_w: dict[str, np.ndarray] = {}
    total_load_w = np.zeros(n_steps, dtype=float)
    for name, s_rec in scene.recorders["sink_recs"].items():
        comp_draw = -np.asarray(s_rec.netPower, dtype=float)[:n_steps]
        component_power_w[name] = comp_draw
        total_load_w += comp_draw

    battery_energy_wh = np.asarray(scene.recorders["bat_rec"].storageLevel, dtype=float)[:n_steps] / 3600.0
    battery_soc_pct = 100.0 * battery_energy_wh / ctx.spacecraft_cfg.battery.capacity_wh
    logs = scene.controller.logs

    return SimulationResult(
        spacecraft=ctx.spacecraft_cfg,
        scenario=ctx.effective_scenario,
        orbital_period_sec=ctx.params.period_sec,
        altitude_km=ctx.effective_scenario.orbit.altitude_km,
        solar_mode=ctx.params.solar_mode,
        time_sec=time_sec,
        time_min=time_sec / 60.0,
        orbit_number=time_sec / ctx.params.period_sec,
        r_BN_N_m=np.asarray(scene.recorders["sc_rec"].r_BN_N, dtype=float)[:n_steps],
        sigma_BN=np.asarray(logs.sigma_log[:n_steps], dtype=float),
        panel_normal_N=np.asarray(logs.panel_normal_N_log[:n_steps], dtype=float),
        boresight_N=np.asarray(logs.boresight_N_log[:n_steps], dtype=float),
        target_pos_N_m=np.asarray(logs.target_pos_N_log[:n_steps], dtype=float),
        sun_hat_N=ctx.params.sun_hat_N,
        shadow_factor=shadow_factor,
        in_eclipse=shadow_factor < 0.5,
        panel_sun_angle_deg=np.asarray(logs.panel_angle_deg_log[:n_steps], dtype=float),
        cosine_factor=np.asarray(logs.cosine_factor_log[:n_steps], dtype=float),
        solar_power_w=solar_power_w,
        total_load_w=total_load_w,
        net_power_w=np.asarray(scene.recorders["bat_rec"].currentNetPower, dtype=float)[:n_steps],
        battery_energy_wh=battery_energy_wh,
        battery_soc_pct=battery_soc_pct,
        component_power_w=component_power_w,
        activity_series=logs.activity_log[:n_steps],
        resolved_events=ctx.resolved_events,
        summary=_summarize_simulation(
            _SummaryInputs(ctx.spacecraft_cfg, ctx.effective_scenario, ctx.params.period_sec, ctx.initial_soc_pct),
            time_sec,
            _SummaryArrays(shadow_factor, solar_power_w, total_load_w, battery_soc_pct),
        ),
    )


def _merge_overrides(
    overrides: SimulationOverrides | None,
    legacy_kwargs: dict[str, Any],
) -> SimulationOverrides:
    base = overrides or SimulationOverrides()
    updates = {k: v for k, v in legacy_kwargs.items() if v is not None}
    return dataclasses.replace(base, **updates) if updates else base


def _prepare_scene_context(
    spacecraft_cfg: SpacecraftConfig,
    effective_scenario: ScenarioConfig,
) -> _SceneContext:
    spacecraft_cfg.validate()
    effective_scenario.validate_against(spacecraft_cfg)

    initial_soc_pct = (
        effective_scenario.initial_soc_pct
        if effective_scenario.initial_soc_pct is not None
        else spacecraft_cfg.battery.default_initial_soc_pct
    )
    mu, earth_radius_m, orbit_radius_m, period_sec, f0_rad = compute_orbit_parameters(
        altitude_km=effective_scenario.orbit.altitude_km,
        start_at=effective_scenario.orbit.start_at,
        initial_true_anomaly_deg=effective_scenario.orbit.initial_true_anomaly_deg,
        inclination_deg=effective_scenario.orbit.inclination_deg,
        raan_deg=effective_scenario.orbit.raan_deg,
    )
    params = OrbitFrameParams(
        period_sec=period_sec,
        total_duration_sec=effective_scenario.orbit.num_orbits * period_sec,
        req_m=earth_radius_m,
        r_orb_m=orbit_radius_m,
        inc_rad=math.radians(effective_scenario.orbit.inclination_deg),
        raan_rad=math.radians(effective_scenario.orbit.raan_deg),
        f0_rad=f0_rad,
        sun_hat_N=np.array([1.0, 0.0, 0.0], dtype=float),
        solar_mode=effective_scenario.solar_mode,
    )
    return _SceneContext(
        spacecraft_cfg=spacecraft_cfg,
        effective_scenario=effective_scenario,
        mu=mu,
        params=params,
        resolved_events=expand_events(spacecraft_cfg, effective_scenario, params),
        initial_soc_pct=initial_soc_pct,
    )


def run_simulation(  # pylint: disable=too-many-arguments
    spacecraft_cfg: SpacecraftConfig,
    scenario_cfg: ScenarioConfig,
    *,
    overrides: SimulationOverrides | None = None,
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
    if vizard_save_path is not None and Path(vizard_save_path).suffix.lower() != ".bin":
        raise ValueError("vizard_save_path must end with '.bin'")

    effective_overrides = _merge_overrides(
        overrides,
        {
            "altitude_km": altitude_km,
            "inclination_deg": inclination_deg,
            "raan_deg": raan_deg,
            "solar_mode": solar_mode,
            "initial_soc_pct": initial_soc_pct,
            "num_orbits": num_orbits,
            "halt_on_breach": halt_on_breach,
            "auto_slew": auto_slew,
        },
    )
    ctx = _prepare_scene_context(spacecraft_cfg, _apply_runtime_overrides(scenario_cfg, effective_overrides))
    scene = _build_basilisk_scene(ctx, vizard_save_path)
    scene.sc_sim.InitializeSimulation()
    scene.sc_sim.ConfigureStopTime(macros.sec2nano(ctx.params.total_duration_sec))
    scene.sc_sim.ExecuteSimulation()

    return _extract_telemetry(ctx, scene)
