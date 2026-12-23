"""Pure-Python schema contracts for the Spacecraft Component & Macro Studio."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .models import VALID_BORESIGHTS, VALID_POINTING_MODES

VALID_PARAM_TYPES = frozenset({"float", "integer", "boolean", "enum", "string"})
VALID_STEP_KINDS = frozenset({"command", "macro"})
DEFAULT_SUBSYSTEMS: tuple[str, ...] = ("ADCS", "CDH", "Power", "Payload", "Comms", "Thermal")
DEFAULT_EPOCH_UTC = "2026-01-01T00:00:00Z"

MAX_STUDIO_COMPONENTS = 128
MAX_COMMANDS_PER_COMPONENT = 64
MAX_PARAMS_PER_COMMAND = 16
MAX_MACROS = 256
MAX_STEPS_PER_MACRO = 500
MAX_PLACEMENTS = 1000


def _pick(data: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in data:
            return data[key]
    return default


def _require_str(raw: Any, field_name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(raw, str):
        raise ValueError(f"'{field_name}' must be a string, got {type(raw).__name__}")
    val = raw.strip()
    if not allow_empty and not val:
        raise ValueError(f"'{field_name}' cannot be empty")
    return val


def _finite_float(raw: Any, field_name: str) -> float:
    if isinstance(raw, bool):
        raise ValueError(f"'{field_name}' must be a finite number, got boolean {raw!r}")
    try:
        num = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{field_name}' must be a finite number, got {raw!r}") from exc
    if not math.isfinite(num):
        raise ValueError(f"'{field_name}' must be a finite number, got {raw!r}")
    return num


def _opt_float(raw: Any, field_name: str) -> float | None:
    if raw is None or raw == "":
        return None
    return _finite_float(raw, field_name)


def _strict_int(raw: Any, field_name: str) -> int:
    if isinstance(raw, bool):
        raise ValueError(f"'{field_name}' must be an integer, got boolean {raw!r}")
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float) and math.isfinite(raw) and raw.is_integer():
        return int(raw)
    raise ValueError(f"'{field_name}' must be an integer, got {raw!r}")


def _opt_str(raw: Any) -> str | None:
    if raw is None:
        return None
    return str(raw).strip() or None


def _parse_orbit_value(raw: Any, field_name: str) -> str | int | list[int]:
    if isinstance(raw, bool):
        raise ValueError(f"'{field_name}' cannot be a boolean")
    if isinstance(raw, list):
        return [_strict_int(item, f"{field_name}[]") for item in raw]
    if isinstance(raw, int):
        return raw
    text = str(raw).strip().lower()
    if text in {"all", "absolute"}:
        return text
    if "," in text:
        parts = [part.strip() for part in text.split(",") if part.strip()]
        if not parts:
            raise ValueError(f"'{field_name}' cannot be empty")
        try:
            return [int(part) for part in parts]
        except ValueError as exc:
            raise ValueError(f"'{field_name}' has invalid orbit list {raw!r}") from exc
    try:
        return int(text)
    except ValueError as exc:
        raise ValueError(f"'{field_name}' has invalid orbit selector {raw!r}") from exc


def _as_mapping(raw: Any, field_name: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"Expected object for '{field_name}', got {type(raw).__name__}")
    return raw


def _as_list(raw: Any, field_name: str) -> list[Any]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError(f"Expected array for '{field_name}', got {type(raw).__name__}")
    return raw


def _json_safe_arg(val: Any) -> Any:
    if val is None or isinstance(val, (bool, str, int)):
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite argument value {val!r} is not allowed")
        return val
    return str(val)


def _coerce_default(raw_default: Any, param_type: str) -> Any:
    if raw_default is None:
        return None
    if param_type == "float":
        return _finite_float(raw_default, "parameter.default")
    if param_type == "integer":
        return _strict_int(raw_default, "parameter.default")
    if param_type == "boolean":
        if not isinstance(raw_default, bool):
            raise ValueError("Boolean parameter default must be true or false")
        return raw_default
    return _json_safe_arg(raw_default)


@dataclass(frozen=True)
class CommandParameterSpec:  # pylint: disable=too-many-instance-attributes
    """Typed parameter definition belonging to a spacecraft component command."""

    name: str
    param_type: str = "float"
    unit: str = ""
    default: Any = None
    min_val: float | None = None
    max_val: float | None = None
    enum_values: tuple[str, ...] = ()
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize parameter schema to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "type": self.param_type,
            "unit": self.unit,
            "default": _json_safe_arg(self.default),
            "min": self.min_val,
            "max": self.max_val,
            "enumValues": list(self.enum_values),
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> CommandParameterSpec:
        """Parse and validate a parameter definition from a dictionary."""
        data = _as_mapping(raw, "parameter")
        param_type = _require_str(_pick(data, "type", "param_type", default="float"), "parameter.type")
        if param_type not in VALID_PARAM_TYPES:
            raise ValueError(f"Unsupported parameter type '{param_type}'. Valid: {sorted(VALID_PARAM_TYPES)}")
        enum_vals = tuple(str(v) for v in _as_list(_pick(data, "enumValues", "enum_values"), "enumValues"))
        return cls(
            name=_require_str(data.get("name"), "parameter.name"),
            param_type=param_type,
            unit=str(data.get("unit", "")),
            default=_coerce_default(data.get("default"), param_type),
            min_val=_opt_float(_pick(data, "min", "min_val"), "parameter.min"),
            max_val=_opt_float(_pick(data, "max", "max_val"), "parameter.max"),
            enum_values=enum_vals,
            description=str(data.get("description", "")),
        )


@dataclass(frozen=True)
class CommandPowerEffect:  # pylint: disable=too-many-instance-attributes
    """Electrical power draw and optional bounded duration induced by a command."""

    base_watts: float
    mode_name: str | None = None
    mode_param: str | None = None
    mode_watts_map: dict[str, float] = field(default_factory=dict)
    scale_param: str | None = None
    watts_per_unit: float = 0.0
    duration_sec: float | None = None
    duration_param: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode_watts_map", {str(k): float(v) for k, v in self.mode_watts_map.items()})

    def to_dict(self) -> dict[str, Any]:
        """Serialize power effect to a JSON-compatible dictionary."""
        return {
            "baseWatts": self.base_watts,
            "modeName": self.mode_name,
            "modeParam": self.mode_param,
            "modeWattsMap": dict(self.mode_watts_map),
            "scaleParam": self.scale_param,
            "wattsPerUnit": self.watts_per_unit,
            "durationSec": self.duration_sec,
            "durationParam": self.duration_param,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> CommandPowerEffect | None:
        """Parse a power effect dictionary, or return None when absent."""
        if raw is None:
            return None
        data = _as_mapping(raw, "powerEffect")
        raw_map = _pick(data, "modeWattsMap", "mode_watts_map") or {}
        if not isinstance(raw_map, dict):
            raise ValueError("powerEffect.modeWattsMap must be an object")
        dur_sec = _opt_float(_pick(data, "durationSec", "duration_sec"), "durationSec")
        if dur_sec is not None and dur_sec < 0.0:
            raise ValueError("powerEffect.durationSec must be >= 0")
        return cls(
            base_watts=max(0.0, _finite_float(_pick(data, "baseWatts", "base_watts", default=0.0), "baseWatts")),
            mode_name=_opt_str(_pick(data, "modeName", "mode_name")),
            mode_param=_opt_str(_pick(data, "modeParam", "mode_param")),
            mode_watts_map={str(k): max(0.0, _finite_float(v, f"modeWattsMap.{k}")) for k, v in raw_map.items()},
            scale_param=_opt_str(_pick(data, "scaleParam", "scale_param")),
            watts_per_unit=_finite_float(_pick(data, "wattsPerUnit", "watts_per_unit", default=0.0), "wattsPerUnit"),
            duration_sec=dur_sec,
            duration_param=_opt_str(_pick(data, "durationParam", "duration_param")),
        )


@dataclass(frozen=True)
class CommandPointingEffect:  # pylint: disable=too-many-instance-attributes
    """3D ADCS attitude directive induced by a command."""

    pointing: str = "sun"
    boresight: str = "panel"
    boresight_param: str | None = None
    off_sun_deg: float = 0.0
    off_sun_param: str | None = None
    target_lon_deg: float | None = None
    target_lon_param: str | None = None
    target_lat_deg: float = 0.0
    target_lat_param: str | None = None
    use_custom_coords_param: str | None = None
    duration_sec: float | None = None
    duration_param: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize pointing effect to a JSON-compatible dictionary."""
        return {
            "pointing": self.pointing,
            "boresight": self.boresight,
            "boresightParam": self.boresight_param,
            "offSunDeg": self.off_sun_deg,
            "offSunParam": self.off_sun_param,
            "targetLonDeg": self.target_lon_deg,
            "targetLonParam": self.target_lon_param,
            "targetLatDeg": self.target_lat_deg,
            "targetLatParam": self.target_lat_param,
            "useCustomCoordsParam": self.use_custom_coords_param,
            "durationSec": self.duration_sec,
            "durationParam": self.duration_param,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> CommandPointingEffect | None:
        """Parse a pointing effect dictionary, or return None when absent."""
        if raw is None:
            return None
        data = _as_mapping(raw, "pointingEffect")
        pointing = _require_str(data.get("pointing", "sun"), "pointingEffect.pointing")
        if pointing not in VALID_POINTING_MODES:
            raise ValueError(f"Invalid pointing '{pointing}'. Valid: {sorted(VALID_POINTING_MODES)}")
        boresight = _require_str(data.get("boresight", "panel"), "pointingEffect.boresight")
        if boresight not in VALID_BORESIGHTS:
            raise ValueError(f"Invalid boresight '{boresight}'. Valid: {sorted(VALID_BORESIGHTS)}")
        dur_sec = _opt_float(_pick(data, "durationSec", "duration_sec"), "pointingEffect.durationSec")
        if dur_sec is not None and dur_sec < 0.0:
            raise ValueError("pointingEffect.durationSec must be >= 0")
        return cls(
            pointing=pointing,
            boresight=boresight,
            boresight_param=_opt_str(_pick(data, "boresightParam", "boresight_param")),
            off_sun_deg=_finite_float(_pick(data, "offSunDeg", "off_sun_deg", default=0.0), "offSunDeg"),
            off_sun_param=_opt_str(_pick(data, "offSunParam", "off_sun_param")),
            target_lon_deg=_opt_float(_pick(data, "targetLonDeg", "target_lon_deg"), "targetLonDeg"),
            target_lon_param=_opt_str(_pick(data, "targetLonParam", "target_lon_param")),
            target_lat_deg=_finite_float(_pick(data, "targetLatDeg", "target_lat_deg", default=0.0), "targetLatDeg"),
            target_lat_param=_opt_str(_pick(data, "targetLatParam", "target_lat_param")),
            use_custom_coords_param=_opt_str(_pick(data, "useCustomCoordsParam", "use_custom_coords_param")),
            duration_sec=dur_sec,
            duration_param=_opt_str(_pick(data, "durationParam", "duration_param")),
        )


@dataclass(frozen=True)
class CommandSpec:
    """Callable command exposed by a component inside the studio inventory."""

    id: str
    name: str
    description: str = ""
    parameters: tuple[CommandParameterSpec, ...] = ()
    power_effect: CommandPowerEffect | None = None
    pointing_effect: CommandPointingEffect | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize command definition to a JSON-compatible dictionary."""
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "parameters": [param.to_dict() for param in self.parameters],
            "powerEffect": self.power_effect.to_dict() if self.power_effect is not None else None,
            "pointingEffect": self.pointing_effect.to_dict() if self.pointing_effect is not None else None,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> CommandSpec:
        """Parse and validate a command definition from a dictionary."""
        data = _as_mapping(raw, "command")
        params_raw = _as_list(data.get("parameters"), "command.parameters")
        if len(params_raw) > MAX_PARAMS_PER_COMMAND:
            raise ValueError(f"Command parameter count exceeds limit of {MAX_PARAMS_PER_COMMAND}")
        return cls(
            id=_require_str(data.get("id"), "command.id"),
            name=_require_str(data.get("name"), "command.name"),
            description=str(data.get("description", "")),
            parameters=tuple(CommandParameterSpec.from_dict(p) for p in params_raw),
            power_effect=CommandPowerEffect.from_dict(_pick(data, "powerEffect", "power_effect")),
            pointing_effect=CommandPointingEffect.from_dict(_pick(data, "pointingEffect", "pointing_effect")),
        )


@dataclass(frozen=True)
class StudioComponentSpec:  # pylint: disable=too-many-instance-attributes
    """Spacecraft subsystem component entry with APID, idle watts, and callable commands."""

    id: str
    name: str
    subsystem: str
    apid: int
    description: str = ""
    idle_watts: float = 0.0
    eclipse_watts: float | None = None
    explicit_default: bool = False
    commands: tuple[CommandSpec, ...] = ()

    def command_by_id(self, command_id: str) -> CommandSpec | None:
        """Return the matching command by id or None."""
        for cmd in self.commands:
            if cmd.id == command_id:
                return cmd
        return None

    def to_dict(self) -> dict[str, Any]:
        """Serialize component definition to a JSON-compatible dictionary."""
        return {
            "id": self.id,
            "name": self.name,
            "subsystem": self.subsystem,
            "apid": self.apid,
            "description": self.description,
            "idleWatts": self.idle_watts,
            "eclipseWatts": self.eclipse_watts,
            "explicitDefault": self.explicit_default,
            "commands": [cmd.to_dict() for cmd in self.commands],
        }

    @classmethod
    def from_dict(cls, raw: Any) -> StudioComponentSpec:
        """Parse and validate a studio component from a dictionary."""
        data = _as_mapping(raw, "component")
        cmds_raw = _as_list(data.get("commands"), "component.commands")
        if len(cmds_raw) > MAX_COMMANDS_PER_COMPONENT:
            raise ValueError(f"Component command count exceeds limit of {MAX_COMMANDS_PER_COMPONENT}")
        apid = _strict_int(data.get("apid", 100), "component.apid")
        if apid < 0 or apid > 2047:
            raise ValueError(f"APID must be in [0, 2047], got {apid}")
        ecl_watts = _opt_float(_pick(data, "eclipseWatts", "eclipse_watts"), "eclipseWatts")
        if ecl_watts is not None and ecl_watts < 0.0:
            raise ValueError("eclipseWatts must be >= 0")
        return cls(
            id=_require_str(data.get("id"), "component.id"),
            name=_require_str(data.get("name"), "component.name"),
            subsystem=_require_str(data.get("subsystem", "Custom"), "component.subsystem"),
            apid=apid,
            description=str(data.get("description", "")),
            idle_watts=max(0.0, _finite_float(_pick(data, "idleWatts", "idle_watts", default=0.0), "idleWatts")),
            eclipse_watts=ecl_watts,
            explicit_default=bool(_pick(data, "explicitDefault", "explicit_default", default=False)),
            commands=tuple(CommandSpec.from_dict(c) for c in cmds_raw),
        )


@dataclass(frozen=True)
class MacroStepSpec:  # pylint: disable=too-many-instance-attributes
    """One chronological step inside an RTS macro (component command or nested macro)."""

    step_id: str
    delay_sec: float = 0.0
    kind: str = "command"
    component_id: str | None = None
    command_id: str | None = None
    args: dict[str, Any] = field(default_factory=dict)
    sub_macro_id: str | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "args", dict(self.args))

    def to_dict(self) -> dict[str, Any]:
        """Serialize macro step to a JSON-compatible dictionary."""
        return {
            "stepId": self.step_id,
            "delaySec": self.delay_sec,
            "kind": self.kind,
            "componentId": self.component_id,
            "commandId": self.command_id,
            "args": {str(k): _json_safe_arg(v) for k, v in self.args.items()},
            "subMacroId": self.sub_macro_id,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> MacroStepSpec:
        """Parse and validate a macro step from a dictionary."""
        data = _as_mapping(raw, "step")
        sub_macro_id = _opt_str(_pick(data, "subMacroId", "sub_macro_id"))
        raw_kind = _opt_str(data.get("kind"))
        kind = raw_kind if raw_kind is not None else ("macro" if sub_macro_id else "command")
        if kind not in VALID_STEP_KINDS:
            raise ValueError(f"Invalid step kind '{kind}'. Valid: {sorted(VALID_STEP_KINDS)}")
        delay_sec = _finite_float(_pick(data, "delaySec", "delaySeconds", "delay_sec", default=0.0), "step.delaySec")
        raw_args = data.get("args") or {}
        if not isinstance(raw_args, dict):
            raise ValueError("step.args must be an object")
        return cls(
            step_id=_require_str(_pick(data, "stepId", "step_id"), "step.stepId"),
            delay_sec=delay_sec,
            kind=kind,
            component_id=_opt_str(_pick(data, "componentId", "component_id")),
            command_id=_opt_str(_pick(data, "commandId", "command_id")),
            args={str(k): _json_safe_arg(v) for k, v in raw_args.items()},
            sub_macro_id=sub_macro_id,
            notes=str(data.get("notes", "")),
        )


@dataclass(frozen=True)
class MacroSpec:
    """Reusable Relative Time Sequence (RTS) macro composed of ordered steps."""

    id: str
    name: str
    description: str = ""
    trigger_notes: str = ""
    steps: tuple[MacroStepSpec, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize macro definition to a JSON-compatible dictionary."""
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "triggerNotes": self.trigger_notes,
            "steps": [step.to_dict() for step in self.steps],
        }

    @classmethod
    def from_dict(cls, raw: Any) -> MacroSpec:
        """Parse and validate a macro definition from a dictionary."""
        data = _as_mapping(raw, "macro")
        steps_raw = _as_list(data.get("steps"), "macro.steps")
        if len(steps_raw) > MAX_STEPS_PER_MACRO:
            raise ValueError(f"Macro step count exceeds limit of {MAX_STEPS_PER_MACRO}")
        return cls(
            id=_require_str(data.get("id"), "macro.id"),
            name=_require_str(data.get("name"), "macro.name"),
            description=str(data.get("description", "")),
            trigger_notes=str(_pick(data, "triggerNotes", "trigger_notes", default="")),
            steps=tuple(MacroStepSpec.from_dict(s) for s in steps_raw),
        )


@dataclass(frozen=True)
class TimelinePlacementSpec:
    """Placement of a reusable macro onto the mission ATS timeline."""

    placement_id: str
    macro_id: str
    orbit: str | int | list[int] = "all"
    start_sec: float = 0.0
    enabled: bool = True
    label: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.orbit, list):
            object.__setattr__(self, "orbit", list(self.orbit))

    def to_dict(self) -> dict[str, Any]:
        """Serialize timeline placement to a JSON-compatible dictionary."""
        return {
            "placementId": self.placement_id,
            "macroId": self.macro_id,
            "orbit": list(self.orbit) if isinstance(self.orbit, list) else self.orbit,
            "startSec": self.start_sec,
            "enabled": self.enabled,
            "label": self.label,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> TimelinePlacementSpec:
        """Parse and validate a timeline placement from a dictionary."""
        data = _as_mapping(raw, "placement")
        return cls(
            placement_id=_require_str(_pick(data, "placementId", "placement_id"), "placement.placementId"),
            macro_id=_require_str(_pick(data, "macroId", "macro_id"), "placement.macroId"),
            orbit=_parse_orbit_value(data.get("orbit", "all"), "placement.orbit"),
            start_sec=_finite_float(_pick(data, "startSec", "start_sec", default=0.0), "placement.startSec"),
            enabled=bool(data.get("enabled", True)),
            label=str(data.get("label", "")),
        )


@dataclass(frozen=True)
class StudioWorkspace:
    """Complete Three-Pane Studio state serialized between Python and the CCv2 frontend."""

    epoch_utc: str = DEFAULT_EPOCH_UTC
    components: tuple[StudioComponentSpec, ...] = ()
    macros: tuple[MacroSpec, ...] = ()
    placements: tuple[TimelinePlacementSpec, ...] = ()
    active_macro_id: str = ""

    def component_map(self) -> dict[str, StudioComponentSpec]:
        """Return mapping from component id to StudioComponentSpec."""
        return {comp.id: comp for comp in self.components}

    def macro_map(self) -> dict[str, MacroSpec]:
        """Return mapping from macro id to MacroSpec."""
        return {macro.id: macro for macro in self.macros}

    def to_dict(self) -> dict[str, Any]:
        """Serialize entire workspace to a JSON-compatible dictionary."""
        return {
            "epochUtc": self.epoch_utc,
            "activeMacroId": self.active_macro_id,
            "components": [comp.to_dict() for comp in self.components],
            "macros": [macro.to_dict() for macro in self.macros],
            "placements": [placement.to_dict() for placement in self.placements],
        }

    @classmethod
    def from_dict(cls, raw: Any) -> StudioWorkspace:
        """Parse and validate a StudioWorkspace from a JSON-decoded object."""
        data = _as_mapping(raw, "workspace")
        comps_raw = _as_list(data.get("components"), "workspace.components")
        macros_raw = _as_list(data.get("macros"), "workspace.macros")
        placements_raw = _as_list(data.get("placements"), "workspace.placements")
        if len(comps_raw) > MAX_STUDIO_COMPONENTS:
            raise ValueError(f"Component count exceeds limit of {MAX_STUDIO_COMPONENTS}")
        if len(macros_raw) > MAX_MACROS:
            raise ValueError(f"Macro count exceeds limit of {MAX_MACROS}")
        if len(placements_raw) > MAX_PLACEMENTS:
            raise ValueError(f"Placement count exceeds limit of {MAX_PLACEMENTS}")
        macros = tuple(MacroSpec.from_dict(m) for m in macros_raw)
        active_macro = str(_pick(data, "activeMacroId", "active_macro_id", default=""))
        if not active_macro and macros:
            active_macro = macros[0].id
        return cls(
            epoch_utc=_require_str(_pick(data, "epochUtc", "epoch_utc", default=DEFAULT_EPOCH_UTC), "epochUtc"),
            components=tuple(StudioComponentSpec.from_dict(c) for c in comps_raw),
            macros=macros,
            placements=tuple(TimelinePlacementSpec.from_dict(p) for p in placements_raw),
            active_macro_id=active_macro,
        )
