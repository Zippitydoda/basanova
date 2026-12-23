"""Declarative EarthScout-100 catalog and contiguous RTS pass-chain preset seeding."""

from __future__ import annotations

import re
from typing import Any

from .models import ActivityTemplate, ComponentSpec, ScenarioConfig, ScheduledEvent, SpacecraftConfig
from .studio_models import (
    DEFAULT_EPOCH_UTC,
    CommandParameterSpec,
    CommandPointingEffect,
    CommandPowerEffect,
    CommandSpec,
    MacroSpec,
    MacroStepSpec,
    StudioComponentSpec,
    StudioWorkspace,
    TimelinePlacementSpec,
)

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_COMPONENT_CATALOG: dict[str, tuple[str, str, int]] = {
    "flight_computer": ("FlightComputer", "CDH", 101),
    "reaction_wheels": ("ReactionWheels", "ADCS", 201),
    "star_tracker": ("StarTracker", "ADCS", 202),
    "gps_receiver": ("GpsReceiver", "ADCS", 203),
    "camera": ("Camera", "Payload", 301),
    "data_processor": ("DataProcessor", "Payload", 302),
    "radio": ("Radio", "Comms", 401),
    "heaters": ("Heaters", "Thermal", 501),
}
_PASS_LABEL_PRIORITY = ("imaging", "downlinking", "processing", "warmup", "off_sun", "nadir")
_MODE_CMD_PREFS: dict[tuple[str, str], str] = {
    ("camera", "low"): "warmup_optics",
    ("camera", "high"): "capture_imagery",
    ("radio", "high"): "transmit_downlink",
    ("flight_computer", "high"): "run_diagnostics",
}


def _slugify(text: str, fallback: str = "item") -> str:
    return _SLUG_RE.sub("_", text.strip().lower()).strip("_") or fallback


def _duration_param(default_sec: float, max_sec: float = 7200.0, desc: str = "Active duration") -> CommandParameterSpec:
    return CommandParameterSpec("duration_sec", "float", "sec", default_sec, 1.0, max_sec, description=desc)


def _mode_command(cmd_id: str, name: str, comp: ComponentSpec, desc: str) -> CommandSpec:
    keys = tuple(comp.modes.keys())
    default_mode = comp.default_mode if comp.default_mode in comp.modes else keys[0]
    param = CommandParameterSpec("mode", "enum", default=default_mode, enum_values=keys, description="Operating mode")
    effect = CommandPowerEffect(float(comp.modes[default_mode]), mode_param="mode", mode_watts_map=dict(comp.modes))
    return CommandSpec(cmd_id, name, desc, (param,), effect)


def _timed_mode_command(cmd_id: str, name: str, comp: ComponentSpec, desc: str) -> CommandSpec:
    keys = tuple(comp.modes.keys())
    default_mode = comp.default_mode if comp.default_mode in comp.modes else keys[0]
    params = (
        CommandParameterSpec("mode", "enum", default=default_mode, enum_values=keys, description="Operating mode"),
        _duration_param(60.0, desc="Auto-revert duration"),
    )
    effect = CommandPowerEffect(
        float(comp.modes[default_mode]),
        mode_param="mode",
        mode_watts_map=dict(comp.modes),
        duration_param="duration_sec",
    )
    return CommandSpec(cmd_id, name, desc, params, effect)


def _fixed_power_cmd(
    cmd_id: str,
    name: str,
    spec: tuple[float, str, float | None],
    desc: str,
) -> CommandSpec:
    watts, mode_name, timed_default = spec
    params = (_duration_param(timed_default),) if timed_default is not None else ()
    dur_param = "duration_sec" if timed_default is not None else None
    return CommandSpec(cmd_id, name, desc, params, CommandPowerEffect(watts, mode_name, duration_param=dur_param))


def _reaction_wheel_commands(comp: ComponentSpec) -> tuple[CommandSpec, ...]:
    low_w = float(comp.modes.get("low", comp.modes[comp.default_mode]))
    high_w = float(comp.modes.get("high", comp.modes.get("medium", low_w)))
    slew_map = {k: float(v) for k, v in comp.modes.items() if k in {"low", "medium", "high"}} or dict(comp.modes)
    slew_default = "medium" if "medium" in slew_map else next(iter(slew_map))
    boresight_param = CommandParameterSpec(
        "boresight", "enum", default="camera", enum_values=("camera", "antenna", "panel")
    )
    slew_params = (
        CommandParameterSpec("rate_mode", "enum", default=slew_default, enum_values=tuple(slew_map)),
        _duration_param(60.0, max_sec=3600.0, desc="Slew maneuver duration"),
    )
    track_params = (
        boresight_param,
        _duration_param(240.0, desc="Tracking pass duration"),
        CommandParameterSpec("use_custom_coords", "boolean", default=False, description="Use explicit lon/lat"),
        CommandParameterSpec("lon_deg", "float", "deg", 0.0, -180.0, 180.0, description="Target longitude"),
        CommandParameterSpec("lat_deg", "float", "deg", 0.0, -90.0, 90.0, description="Target latitude"),
    )
    return (
        _mode_command("set_mode", "SetPowerMode", comp, "Latch reaction wheel power mode."),
        CommandSpec(
            "point_sun",
            "PointSun",
            "Align solar array normal with the Sun.",
            (),
            pointing_effect=CommandPointingEffect(),
        ),
        CommandSpec(
            "slew",
            "Slew",
            "Smooth rest-to-rest attitude slew between neighboring targets.",
            slew_params,
            CommandPowerEffect(
                slew_map[slew_default],
                mode_param="rate_mode",
                mode_watts_map=slew_map,
                duration_param="duration_sec",
            ),
            CommandPointingEffect("slew", "panel", duration_param="duration_sec"),
        ),
        CommandSpec(
            "track_ground_target",
            "TrackGroundTarget",
            "Track a ground target or station using camera or antenna boresight.",
            track_params,
            CommandPowerEffect(low_w, "low", duration_param="duration_sec"),
            CommandPointingEffect(
                "ground_target",
                "camera",
                boresight_param="boresight",
                use_custom_coords_param="use_custom_coords",
                target_lon_param="lon_deg",
                target_lat_param="lat_deg",
                duration_param="duration_sec",
            ),
        ),
        CommandSpec(
            "point_nadir",
            "PointNadir",
            "Point selected boresight toward Earth nadir.",
            (boresight_param, _duration_param(180.0)),
            pointing_effect=CommandPointingEffect(
                "nadir", "camera", boresight_param="boresight", duration_param="duration_sec"
            ),
        ),
        CommandSpec(
            "tilt_off_sun",
            "TiltOffSun",
            "Tilt solar array normal away from the Sun.",
            (CommandParameterSpec("angle_deg", "float", "deg", 30.0, 0.0, 180.0), _duration_param(300.0)),
            pointing_effect=CommandPointingEffect(
                "off_sun", "panel", off_sun_param="angle_deg", duration_param="duration_sec"
            ),
        ),
        CommandSpec(
            "set_wheel_speed",
            "SetWheelSpeed",
            "Command reaction wheel RPM with linear power draw scaling.",
            (CommandParameterSpec("rpm", "float", "rpm", 1500.0, -6000.0, 6000.0),),
            CommandPowerEffect(low_w, scale_param="rpm", watts_per_unit=max(0.0, (high_w - low_w) / 6000.0)),
        ),
        _fixed_power_cmd("hold_nominal", "HoldNominal", (low_w, "low", None), "Return wheels to holding power."),
    )


def _commands_for_component(comp_id: str, comp: ComponentSpec) -> tuple[CommandSpec, ...]:
    low_w = float(comp.modes.get("low", comp.modes[comp.default_mode]))
    high_w = float(comp.modes.get("high", low_w))
    off_w = float(comp.modes.get("off", 0.0))
    builders: dict[str, tuple[CommandSpec, ...]] = {
        "reaction_wheels": _reaction_wheel_commands(comp),
        "flight_computer": (
            _mode_command("set_mode", "SetPowerMode", comp, "Set flight computer mode."),
            _fixed_power_cmd(
                "run_diagnostics", "RunDiagnostics", (high_w, "high", 120.0), "Timed high-CPU diagnostics."
            ),
        ),
        "camera": (
            _mode_command("set_mode", "SetCameraMode", comp, "Latch camera mode."),
            _fixed_power_cmd("warmup_optics", "WarmupOptics", (low_w, "low", 120.0), "Pre-heat camera optics."),
            _fixed_power_cmd("capture_imagery", "CaptureImagery", (high_w, "high", 240.0), "Capture optical imagery."),
            _fixed_power_cmd("power_off", "PowerOff", (off_w, "off", None), "Power off camera."),
        ),
        "data_processor": (
            _mode_command("set_mode", "SetProcessorMode", comp, "Latch processor mode."),
            _timed_mode_command("process_data", "ProcessData", comp, "Run image processing for a duration."),
            _fixed_power_cmd("burst_process", "BurstProcess", (high_w, "high", 300.0), "High-power batch processing."),
        ),
        "radio": (
            _mode_command("set_mode", "SetTransceiverMode", comp, "Latch radio mode."),
            _fixed_power_cmd("transmit_downlink", "TransmitDownlink", (high_w, "high", 300.0), "X/S-band downlink."),
        ),
    }
    base = builders.get(comp_id, (_mode_command("set_mode", "SetMode", comp, f"Set {comp.name} power mode."),))
    if any(cmd.id == "run_timed_mode" for cmd in base):
        return base
    return (*base, _timed_mode_command("run_timed_mode", "RunTimedMode", comp, f"Timed {comp.name} mode."))


def seed_studio_components(
    spacecraft_cfg: SpacecraftConfig,
    scenario_cfg: ScenarioConfig | None = None,
) -> tuple[StudioComponentSpec, ...]:
    """Seed studio component specs from a SpacecraftConfig and optional scenario defaults."""
    default_modes = scenario_cfg.default_component_modes if scenario_cfg is not None else {}
    seeded: list[StudioComponentSpec] = []
    next_custom_apid = 601
    for comp_id, comp in spacecraft_cfg.components.items():
        if comp_id in _COMPONENT_CATALOG:
            disp, subsystem, apid = _COMPONENT_CATALOG[comp_id]
        else:
            disp = "".join(part.capitalize() for part in comp_id.split("_")) or comp_id
            subsystem, apid = "Custom", next_custom_apid
            next_custom_apid += 1
        explicit = comp_id in default_modes
        idle_mode = default_modes[comp_id] if explicit else comp.default_mode
        seeded.append(
            StudioComponentSpec(
                id=comp_id,
                name=disp,
                subsystem=subsystem,
                apid=apid,
                description=comp.notes,
                idle_watts=float(comp.modes.get(idle_mode, comp.modes[comp.default_mode])),
                eclipse_watts=float(comp.modes[comp.eclipse_mode]) if comp.eclipse_mode is not None else None,
                explicit_default=explicit,
                commands=_commands_for_component(comp_id, comp),
            )
        )
    return tuple(seeded)


def _adcs_step_for_phase(
    event: ScheduledEvent,
    template: ActivityTemplate,
    merged_modes: dict[str, str],
    step_id: str,
    delay_sec: float,
) -> list[MacroStepSpec]:
    dur = float(event.duration_sec)
    pointing = event.pointing if event.pointing is not None else template.pointing
    boresight = event.boresight if event.boresight is not None else template.boresight
    off_sun = event.off_sun_deg if event.off_sun_deg is not None else template.off_sun_deg
    rw_mode = merged_modes.get("reaction_wheels")
    note = event.label or event.activity

    if pointing == "slew":
        args: dict[str, Any] = {"rate_mode": rw_mode or "medium", "duration_sec": dur}
        return [MacroStepSpec(step_id, delay_sec, "command", "reaction_wheels", "slew", args, notes=note)]
    if pointing == "ground_target":
        has_custom = event.target_lon_deg is not None
        args = {
            "boresight": boresight,
            "duration_sec": dur,
            "use_custom_coords": has_custom,
            "lon_deg": float(event.target_lon_deg) if event.target_lon_deg is not None else 0.0,
            "lat_deg": float(event.target_lat_deg),
        }
        steps = [
            MacroStepSpec(
                step_id, delay_sec, "command", "reaction_wheels", "track_ground_target", args, notes=note
            )
        ]
        if rw_mode and rw_mode != "low":
            extra_args = {"mode": rw_mode, "duration_sec": dur}
            steps.append(
                MacroStepSpec(f"{step_id}_rw", 0.0, "command", "reaction_wheels", "run_timed_mode", extra_args)
            )
        return steps
    if pointing == "nadir":
        args = {"boresight": boresight, "duration_sec": dur}
        return [MacroStepSpec(step_id, delay_sec, "command", "reaction_wheels", "point_nadir", args, notes=note)]
    if pointing == "off_sun":
        args = {"angle_deg": float(off_sun), "duration_sec": dur}
        return [MacroStepSpec(step_id, delay_sec, "command", "reaction_wheels", "tilt_off_sun", args, notes=note)]
    if rw_mode:
        args = {"mode": rw_mode, "duration_sec": dur}
        return [MacroStepSpec(step_id, delay_sec, "command", "reaction_wheels", "run_timed_mode", args, notes=note)]
    return []


def _component_step_for_phase(
    comp_spec: StudioComponentSpec,
    mode_name: str,
    dur_sec: float,
    step_id: str,
    delay_sec: float,
) -> MacroStepSpec:
    preferred = _MODE_CMD_PREFS.get((comp_spec.id, mode_name))
    if preferred and comp_spec.command_by_id(preferred) is not None:
        return MacroStepSpec(step_id, delay_sec, "command", comp_spec.id, preferred, {"duration_sec": dur_sec})
    if comp_spec.id == "data_processor" and comp_spec.command_by_id("process_data") is not None:
        return MacroStepSpec(
            step_id,
            delay_sec,
            "command",
            comp_spec.id,
            "process_data",
            {"mode": mode_name, "duration_sec": dur_sec},
        )
    cmd_id = "run_timed_mode" if comp_spec.command_by_id("run_timed_mode") is not None else "set_mode"
    args: dict[str, Any] = (
        {"mode": mode_name, "duration_sec": dur_sec} if cmd_id == "run_timed_mode" else {"mode": mode_name}
    )
    return MacroStepSpec(step_id, delay_sec, "command", comp_spec.id, cmd_id, args)


def _group_contiguous_chains(events: list[ScheduledEvent]) -> list[list[ScheduledEvent]]:
    """Group back-to-back events sharing the same orbit selector into chronological pass chains."""
    chains: list[list[ScheduledEvent]] = []
    for event in events:
        if chains:
            prev = chains[-1][-1]
            same_orbit = prev.orbit == event.orbit
            contiguous = abs((prev.start_sec + prev.duration_sec) - event.start_sec) <= 1e-6
            if same_orbit and contiguous:
                chains[-1].append(event)
                continue
        chains.append([event])
    return chains


def _derive_chain_name(chain: list[ScheduledEvent]) -> str:
    activities = [ev.activity for ev in chain]
    for candidate in _PASS_LABEL_PRIORITY:
        if candidate in activities:
            if candidate == "imaging":
                return "ImagingPass"
            if candidate == "downlinking":
                return "DownlinkPass"
            if candidate == "processing":
                return "ProcessingPass"
            if candidate == "warmup":
                return "WarmupPass"
            return f"{candidate.title()}Pass"
    primary = chain[0].activity
    return primary if len(chain) == 1 else f"{primary.replace('_', ' ').title().replace(' ', '')}Pass"


def _phase_to_steps(
    phase: ScheduledEvent,
    activities: dict[str, ActivityTemplate],
    comp_map: dict[str, StudioComponentSpec],
    id_and_delay: tuple[str, int, float],
) -> list[MacroStepSpec]:
    prefix, step_num, delay = id_and_delay
    template = activities.get(phase.activity) or ActivityTemplate(name=phase.activity)
    merged_modes = {**template.component_modes, **phase.component_modes}
    pointing = phase.pointing if phase.pointing is not None else template.pointing
    phase_steps: list[MacroStepSpec] = []
    if "reaction_wheels" in comp_map and (pointing != "sun" or "reaction_wheels" in merged_modes):
        adcs_steps = _adcs_step_for_phase(phase, template, merged_modes, f"{prefix}_s{step_num}", delay)
        phase_steps.extend(adcs_steps)
        step_num += len(adcs_steps)
        if adcs_steps:
            delay = 0.0
    for comp_id, mode_name in merged_modes.items():
        if comp_id == "reaction_wheels" or comp_id not in comp_map:
            continue
        phase_steps.append(
            _component_step_for_phase(
                comp_map[comp_id], mode_name, float(phase.duration_sec), f"{prefix}_s{step_num}", delay
            )
        )
        step_num += 1
        delay = 0.0
    return phase_steps


def _chain_to_steps(
    chain: list[ScheduledEvent],
    activities: dict[str, ActivityTemplate],
    comp_map: dict[str, StudioComponentSpec],
    prefix: str,
) -> tuple[MacroStepSpec, ...]:
    steps: list[MacroStepSpec] = []
    prev_dur = 0.0
    for phase in chain:
        steps.extend(_phase_to_steps(phase, activities, comp_map, (prefix, len(steps) + 1, prev_dur)))
        prev_dur = float(phase.duration_sec)
    return tuple(steps)


def _steps_signature(steps: tuple[MacroStepSpec, ...]) -> tuple[Any, ...]:
    return tuple(
        (s.delay_sec, s.kind, s.component_id, s.command_id, tuple(sorted(s.args.items())), s.sub_macro_id)
        for s in steps
    )


def _sun_safe_macro(comp_map: dict[str, StudioComponentSpec]) -> MacroSpec:
    steps: list[MacroStepSpec] = []
    if "reaction_wheels" in comp_map:
        steps.append(
            MacroStepSpec("safe_1", 0.0, "command", "reaction_wheels", "point_sun", notes="Align arrays to Sun")
        )
    if "camera" in comp_map:
        steps.append(
            MacroStepSpec("safe_2", 0.0, "command", "camera", "power_off", notes="Safe optical payload")
        )
    if "radio" in comp_map:
        steps.append(
            MacroStepSpec("safe_3", 5.0, "command", "radio", "set_mode", {"mode": "low"}, notes="Beacon listen")
        )
    return MacroSpec(
        id="macro_enter_sun_safe",
        name="EnterSunSafe",
        description="Safe-mode RTS macro returning arrays to Sun and disabling high-power payloads.",
        trigger_notes="On low-SoC alert or FSW safe-mode transition",
        steps=tuple(steps),
    )


def _register_chain_macro(
    chain: list[ScheduledEvent],
    state: tuple[dict[str, ActivityTemplate], dict[str, StudioComponentSpec], str],
    registry: tuple[list[MacroSpec], dict[tuple[Any, ...], MacroSpec], set[str]],
) -> MacroSpec:
    macros, macros_by_sig, existing_ids = registry
    pass_name = _derive_chain_name(chain)
    base_id = f"macro_{_slugify(pass_name, 'pass')}"
    steps = _chain_to_steps(chain, state[0], state[1], base_id)
    sig = _steps_signature(steps)
    if sig in macros_by_sig:
        return macros_by_sig[sig]
    macro_id = _unique_macro_id(base_id, existing_ids)
    if macro_id != base_id:
        steps = _chain_to_steps(chain, state[0], state[1], macro_id)
    name = pass_name if pass_name not in {m.name for m in macros} else f"{pass_name}_{len(existing_ids)}"
    macro = MacroSpec(
        id=macro_id,
        name=name,
        description=f"Multi-step RTS sequence ({len(chain)} phase(s)) from '{state[2]}'.",
        trigger_notes=f"Scheduled from scenario '{state[2]}'",
        steps=steps,
    )
    macros_by_sig[sig] = macro
    macros.append(macro)
    return macro


def _unique_macro_id(base_id: str, existing_ids: set[str]) -> str:
    macro_id = base_id
    suffix = 2
    while macro_id in existing_ids:
        macro_id = f"{base_id}_{suffix}"
        suffix += 1
    existing_ids.add(macro_id)
    return macro_id


def build_studio_workspace(
    spacecraft_cfg: SpacecraftConfig,
    scenario_cfg: ScenarioConfig,
) -> StudioWorkspace:
    """Convert a SpacecraftConfig + ScenarioConfig into multi-step RTS pass macros and ATS placements."""
    components = seed_studio_components(spacecraft_cfg, scenario_cfg)
    comp_map = {comp.id: comp for comp in components}
    activities = {**spacecraft_cfg.activities, **scenario_cfg.activities}
    macros: list[MacroSpec] = []
    macros_by_sig: dict[tuple[Any, ...], MacroSpec] = {}
    placements: list[TimelinePlacementSpec] = []
    existing_ids: set[str] = set()

    for idx, chain in enumerate(_group_contiguous_chains(scenario_cfg.events), start=1):
        macro = _register_chain_macro(
            chain,
            (activities, comp_map, scenario_cfg.name),
            (macros, macros_by_sig, existing_ids),
        )
        placements.append(
            TimelinePlacementSpec(
                placement_id=f"plc_{idx}",
                macro_id=macro.id,
                orbit=list(chain[0].orbit) if isinstance(chain[0].orbit, list) else chain[0].orbit,
                start_sec=float(chain[0].start_sec),
                enabled=True,
                label=macro.name if len(chain) > 1 else (chain[0].label or macro.name),
            )
        )

    safe_macro = _sun_safe_macro(comp_map)
    if safe_macro.id not in existing_ids:
        macros.append(safe_macro)
    return StudioWorkspace(
        epoch_utc=DEFAULT_EPOCH_UTC,
        components=components,
        macros=tuple(macros),
        placements=tuple(placements),
        active_macro_id=macros[0].id if macros else "",
    )
