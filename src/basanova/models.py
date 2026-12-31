"""Configuration schemas and YAML/JSON loaders for spacecraft and mission scenarios."""

from __future__ import annotations

import json
import math
import os
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .constants import compute_orbit_parameters, iter_event_intervals
from .telemetry_utils import normalize_color_value

VALID_POINTING_MODES = {"sun", "nadir", "ground_target", "off_sun", "slew"}
VALID_BORESIGHTS = {"panel", "camera", "antenna"}
VALID_START_AT = {"dawn", "noon", "angle"}
MAX_CONFIG_BYTES = 5 * 1024 * 1024
MAX_SIMULATION_STEPS = 200_000
MIN_TIME_STEP_SEC = 1e-3
MAX_ALTITUDE_KM = 1_000_000.0
MAX_ORBITS = 10_000.0
MAX_EVENTS = 2_000
MAX_EXPANDED_EVENTS = 20_000
MAX_YAML_ALIASES = 100
MAX_YAML_NODES = 50_000


class _BoundedSafeLoader(yaml.SafeLoader):  # pylint: disable=too-many-ancestors
    """SafeLoader capping YAML alias and node counts to prevent expansion DoS."""

    def __init__(self, stream: str) -> None:
        super().__init__(stream)
        self._alias_count = 0
        self._node_count = 0

    def compose_node(self, parent: yaml.Node | None, index: Any) -> yaml.Node:
        """Compose a single YAML node while enforcing alias and total-node limits."""
        if self.check_event(yaml.AliasEvent):
            self._alias_count += 1
            if self._alias_count > MAX_YAML_ALIASES:
                raise ValueError(f"YAML alias count exceeds safety limit of {MAX_YAML_ALIASES}")
        self._node_count += 1
        if self._node_count > MAX_YAML_NODES:
            raise ValueError(f"YAML node count exceeds safety limit of {MAX_YAML_NODES}")
        node: Any = super().compose_node(parent, index)
        return node


def _reject_json_constant(constant: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {constant!r} is not allowed")


def _opt_mapping(val: Any, field_name: str) -> dict[str, Any]:
    if val is None:
        return {}
    if not isinstance(val, dict):
        raise ValueError(f"Expected mapping for '{field_name}', got {type(val).__name__}")
    return val


def _opt_list(val: Any, field_name: str) -> list[Any]:
    if val is None:
        return []
    if not isinstance(val, list):
        raise ValueError(f"Expected list for '{field_name}', got {type(val).__name__}")
    return val


def _finite_float(val: Any, field_name: str) -> float:
    if isinstance(val, bool):
        raise ValueError(f"'{field_name}' must be a finite number, got boolean {val!r}")
    try:
        num = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{field_name}' must be a finite number, got {val!r}") from exc
    if not math.isfinite(num):
        raise ValueError(f"'{field_name}' must be a finite number, got {val!r}")
    return num


def _unit_vector(vec: list[float] | tuple[float, ...], field_name: str) -> tuple[float, float, float]:
    if not isinstance(vec, (list, tuple)) or len(vec) != 3:
        raise ValueError(f"'{field_name}' must be a 3-element vector, got {vec!r}")
    if any(isinstance(item, bool) for item in vec):
        raise ValueError(f"'{field_name}' vector elements must be finite numbers, got {vec!r}")
    try:
        arr = np.asarray(vec, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{field_name}' must be a 3-element numeric vector, got {vec!r}") from exc
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"'{field_name}' must contain only finite numbers, got {vec!r}")
    norm = float(np.linalg.norm(arr))
    if norm < 1e-9:
        raise ValueError(f"'{field_name}' cannot be the zero vector")
    arr = arr / norm
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _load_structured_file(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {file_path}")
    if not file_path.is_file():
        raise ValueError(f"Configuration path is not a regular file: {file_path}")
    with file_path.open("rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ValueError(f"Configuration path is not a regular file: {file_path}")
        raw_bytes = handle.read(MAX_CONFIG_BYTES + 1)
    if len(raw_bytes) > MAX_CONFIG_BYTES:
        raise ValueError(
            f"Configuration file '{file_path}' exceeds maximum size of {MAX_CONFIG_BYTES} bytes"
        )
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Configuration file '{file_path}' is not valid UTF-8") from exc
    try:
        data = (
            json.loads(text, parse_constant=_reject_json_constant)
            if file_path.suffix.lower() == ".json"
            else yaml.load(text, Loader=_BoundedSafeLoader)  # nosec B506
        )
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        raise ValueError(f"Malformed configuration file '{file_path}': {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level mapping in {file_path}, got {type(data).__name__}")
    return data


@dataclass(frozen=True)
class SolarArraySpec:
    """Solar array peak capacity, cell conversion efficiency, and body-frame normal."""

    max_power_w: float = 200.0
    efficiency: float = 0.25
    panel_normal_B: tuple[float, float, float] = (0.0, 0.0, 1.0)


@dataclass(frozen=True)
class GeometrySpec:
    """Body-frame boresight unit vectors for spacecraft payload instruments."""

    camera_boresight_B: tuple[float, float, float] = (1.0, 0.0, 0.0)
    antenna_boresight_B: tuple[float, float, float] = (0.0, 1.0, 0.0)


@dataclass(frozen=True)
class BatterySpec:
    """Battery energy capacity, minimum survival SoC limit, and default initial SoC."""

    capacity_wh: float = 500.0
    min_soc_pct: float = 30.0
    default_initial_soc_pct: float = 80.0

    @property
    def capacity_j(self) -> float:
        """Total battery storage capacity in Joules."""
        return self.capacity_wh * 3600.0


@dataclass(frozen=True)
class ComponentSpec:
    """Hardware subsystem definition mapping discrete operating modes to power draw (W)."""

    name: str
    modes: dict[str, float]
    default_mode: str
    eclipse_mode: str | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "modes", dict(self.modes))

    def power_for_mode(self, mode: str) -> float:
        """Return power draw in Watts for ``mode``, raising ValueError if undefined."""
        if mode not in self.modes:
            valid = ", ".join(sorted(self.modes.keys()))
            raise ValueError(
                f"Component '{self.name}' has no mode '{mode}'. Valid modes: [{valid}]"
            )
        return float(self.modes[mode])


@dataclass(frozen=True)
class ActivityTemplate:
    """Reusable attitude and component-mode profile referenced by scheduled events."""

    name: str
    pointing: str = "sun"
    boresight: str = "panel"
    component_modes: dict[str, str] = field(default_factory=dict)
    off_sun_deg: float = 0.0
    description: str = ""
    color: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "component_modes", dict(self.component_modes))


@dataclass(frozen=True)
class SpacecraftConfig:  # pylint: disable=too-many-instance-attributes
    """Complete spacecraft bus geometry, power hardware, and reusable activity definitions."""

    name: str
    mass_kg: float
    solar_array: SolarArraySpec
    geometry: GeometrySpec
    battery: BatterySpec
    components: dict[str, ComponentSpec]
    activities: dict[str, ActivityTemplate]
    description: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "components", dict(self.components))
        object.__setattr__(self, "activities", dict(self.activities))

    def validate(self) -> None:
        """Validate physical bounds and cross-references across components and activities."""
        if not math.isfinite(self.mass_kg) or self.mass_kg <= 0:
            raise ValueError(f"mass_kg must be positive and finite, got {self.mass_kg}")
        if not math.isfinite(self.solar_array.max_power_w) or self.solar_array.max_power_w < 0:
            raise ValueError("solar_array.max_power_w must be finite and >= 0")
        if not math.isfinite(self.solar_array.efficiency) or not 0.0 < self.solar_array.efficiency <= 1.0:
            raise ValueError("solar_array.efficiency must be in (0, 1]")
        _unit_vector(self.solar_array.panel_normal_B, "solar_array.panel_normal_B")
        _unit_vector(self.geometry.camera_boresight_B, "geometry.camera_boresight_B")
        _unit_vector(self.geometry.antenna_boresight_B, "geometry.antenna_boresight_B")
        if not math.isfinite(self.battery.capacity_wh) or self.battery.capacity_wh <= 0:
            raise ValueError("battery.capacity_wh must be finite and > 0")
        if not math.isfinite(self.battery.min_soc_pct) or not 0.0 <= self.battery.min_soc_pct <= 100.0:
            raise ValueError("battery.min_soc_pct must be in [0, 100]")
        if (
            not math.isfinite(self.battery.default_initial_soc_pct)
            or not 0.0 <= self.battery.default_initial_soc_pct <= 100.0
        ):
            raise ValueError("battery.default_initial_soc_pct must be in [0, 100]")

        for comp in self.components.values():
            self._validate_component(comp)
        for act in self.activities.values():
            self.validate_activity(act)

    @staticmethod
    def _validate_component(comp: ComponentSpec) -> None:
        if comp.default_mode not in comp.modes:
            raise ValueError(
                f"Component '{comp.name}' default_mode '{comp.default_mode}' not in {list(comp.modes)}"
            )
        if comp.eclipse_mode is not None and comp.eclipse_mode not in comp.modes:
            raise ValueError(
                f"Component '{comp.name}' eclipse_mode '{comp.eclipse_mode}' not in {list(comp.modes)}"
            )
        for mode_name, watts in comp.modes.items():
            if not math.isfinite(watts) or watts < 0:
                raise ValueError(
                    f"Component '{comp.name}' mode '{mode_name}' has invalid or negative power draw {watts} W"
                )

    def validate_activity(self, act: ActivityTemplate) -> None:
        """Validate pointing, boresight, and component modes of one activity."""
        if act.pointing not in VALID_POINTING_MODES:
            raise ValueError(
                f"Activity '{act.name}' pointing '{act.pointing}' must be one of {sorted(VALID_POINTING_MODES)}"
            )
        if act.boresight not in VALID_BORESIGHTS:
            raise ValueError(
                f"Activity '{act.name}' boresight '{act.boresight}' must be one of {sorted(VALID_BORESIGHTS)}"
            )
        if not math.isfinite(act.off_sun_deg):
            raise ValueError(f"Activity '{act.name}' off_sun_deg must be finite, got {act.off_sun_deg}")
        if act.color is not None:
            try:
                normalize_color_value(act.color)
            except ValueError as exc:
                raise ValueError(f"Activity '{act.name}' invalid color {act.color!r}: {exc}") from exc
        for comp_name, mode_name in act.component_modes.items():
            if comp_name not in self.components:
                raise ValueError(
                    f"Activity '{act.name}' references unknown component '{comp_name}'"
                )
            self.components[comp_name].power_for_mode(mode_name)


@dataclass(frozen=True)
class OrbitSpec:
    """Circular orbit geometry, simulation duration, starting phase, and timestep."""

    altitude_km: float = 500.0
    inclination_deg: float = 0.0
    raan_deg: float = 0.0
    num_orbits: float = 1.0
    start_at: str = "dawn"
    initial_true_anomaly_deg: float = 0.0
    time_step_sec: float = 5.0


@dataclass(frozen=True)
class ScheduledEvent:  # pylint: disable=too-many-instance-attributes
    """Timed mission activity block with optional pointing, target, and mode overrides."""

    activity: str
    start_sec: float
    duration_sec: float
    orbit: str | int | list[int] = "all"
    pointing: str | None = None
    boresight: str | None = None
    off_sun_deg: float | None = None
    target_lon_deg: float | None = None
    target_lat_deg: float = 0.0
    component_modes: dict[str, str] = field(default_factory=dict)
    label: str = ""
    color: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "component_modes", dict(self.component_modes))
        if isinstance(self.orbit, list):
            object.__setattr__(self, "orbit", list(self.orbit))

    @property
    def end_sec(self) -> float:
        """End offset in seconds (``start_sec + duration_sec``)."""
        return self.start_sec + self.duration_sec


@dataclass(frozen=True)
class ScenarioConfig:  # pylint: disable=too-many-instance-attributes
    """Complete mission scenario specification, simulation flags, and activity timeline."""

    name: str
    description: str
    orbit: OrbitSpec
    default_activity: str = "charging"
    default_component_modes: dict[str, str] = field(default_factory=dict)
    initial_soc_pct: float | None = None
    normalize_solar_distance: bool = True
    auto_eclipse_heaters: bool = True
    activities: dict[str, ActivityTemplate] = field(default_factory=dict)
    events: list[ScheduledEvent] = field(default_factory=list)

    def __post_init__(self) -> None:
        object.__setattr__(self, "default_component_modes", dict(self.default_component_modes))
        object.__setattr__(self, "activities", dict(self.activities))
        object.__setattr__(self, "events", list(self.events))

    def _validate_orbit_fields(self) -> None:
        orb = self.orbit
        for field_name, val in (
            ("altitude_km", orb.altitude_km),
            ("inclination_deg", orb.inclination_deg),
            ("raan_deg", orb.raan_deg),
            ("num_orbits", orb.num_orbits),
            ("initial_true_anomaly_deg", orb.initial_true_anomaly_deg),
            ("time_step_sec", orb.time_step_sec),
        ):
            if not math.isfinite(val):
                raise ValueError(f"orbit.{field_name} must be finite, got {val}")
        if not 80.0 < orb.altitude_km <= MAX_ALTITUDE_KM:
            raise ValueError(
                f"orbit.altitude_km must be in (80, {MAX_ALTITUDE_KM:g}] km, got {orb.altitude_km}"
            )
        if orb.num_orbits <= 0.0:
            raise ValueError(f"orbit.num_orbits must be > 0, got {orb.num_orbits}")
        if orb.num_orbits > MAX_ORBITS:
            raise ValueError(
                f"orbit.num_orbits ({orb.num_orbits}) exceeds safety limit of {MAX_ORBITS:g}"
            )
        if orb.time_step_sec < MIN_TIME_STEP_SEC:
            raise ValueError(
                f"orbit.time_step_sec must be >= {MIN_TIME_STEP_SEC} s, got {orb.time_step_sec}"
            )
        if orb.start_at not in VALID_START_AT:
            raise ValueError(f"orbit.start_at must be one of {sorted(VALID_START_AT)}")

    def _validate_scalar_fields(self, spacecraft: SpacecraftConfig, max_steps: int) -> tuple[float, float]:
        self._validate_orbit_fields()
        if self.initial_soc_pct is not None and (
            not math.isfinite(self.initial_soc_pct) or not 0.0 <= self.initial_soc_pct <= 100.0
        ):
            raise ValueError(f"initial_soc_pct must be in [0, 100], got {self.initial_soc_pct}")

        _, _, _, period_sec, _ = compute_orbit_parameters(altitude_km=self.orbit.altitude_km)
        total_duration_sec = self.orbit.num_orbits * period_sec
        est_steps = total_duration_sec / self.orbit.time_step_sec
        if not math.isfinite(est_steps) or est_steps > max_steps:
            raise ValueError(
                f"Simulation step count ({est_steps:,.0f}) exceeds safety limit of {max_steps:,} steps "
                "(reduce num_orbits or increase time_step_sec)."
            )

        merged_activities = {**spacecraft.activities, **self.activities}
        for act in self.activities.values():
            spacecraft.validate_activity(act)

        if self.default_activity not in merged_activities:
            raise ValueError(
                f"Scenario default_activity '{self.default_activity}' not found in activities"
            )
        for comp_name, mode_name in self.default_component_modes.items():
            if comp_name not in spacecraft.components:
                raise ValueError(f"Unknown component '{comp_name}' in default_component_modes")
            spacecraft.components[comp_name].power_for_mode(mode_name)
        return period_sec, total_duration_sec

    @staticmethod
    def _validate_single_event(
        idx: int,
        ev: ScheduledEvent,
        spacecraft: SpacecraftConfig,
        merged_activities: dict[str, ActivityTemplate],
    ) -> None:
        if ev.activity not in merged_activities:
            raise ValueError(
                f"Event #{idx + 1} references unknown activity '{ev.activity}'. "
                f"Available: {sorted(merged_activities.keys())}"
            )
        if not math.isfinite(ev.duration_sec) or ev.duration_sec <= 0:
            raise ValueError(f"Event #{idx + 1} duration must be > 0 and finite")
        if not math.isfinite(ev.start_sec) or ev.start_sec < 0:
            raise ValueError(f"Event #{idx + 1} start time must be >= 0 and finite")
        for opt_name, opt_val in (
            ("off_sun_deg", ev.off_sun_deg),
            ("target_lon_deg", ev.target_lon_deg),
            ("target_lat_deg", ev.target_lat_deg),
        ):
            if opt_val is not None and not math.isfinite(opt_val):
                raise ValueError(f"Event #{idx + 1} {opt_name} must be finite, got {opt_val}")
        if ev.pointing is not None and ev.pointing not in VALID_POINTING_MODES:
            raise ValueError(f"Event #{idx + 1} invalid pointing '{ev.pointing}'")
        if ev.boresight is not None and ev.boresight not in VALID_BORESIGHTS:
            raise ValueError(
                f"Event #{idx + 1} invalid boresight '{ev.boresight}'; must be one of {sorted(VALID_BORESIGHTS)}"
            )
        if ev.color is not None:
            try:
                normalize_color_value(ev.color)
            except ValueError as exc:
                raise ValueError(f"Event #{idx + 1} invalid color {ev.color!r}: {exc}") from exc
        for comp_name, mode_name in ev.component_modes.items():
            if comp_name not in spacecraft.components:
                raise ValueError(f"Event #{idx + 1} unknown component '{comp_name}'")
            spacecraft.components[comp_name].power_for_mode(mode_name)

    def _collect_event_intervals(
        self,
        spacecraft: SpacecraftConfig,
        period_sec: float,
        total_duration_sec: float,
    ) -> list[tuple[float, float, str]]:
        if len(self.events) > MAX_EVENTS:
            raise ValueError(
                f"Scheduled event count ({len(self.events)}) exceeds safety limit of {MAX_EVENTS}"
            )
        merged_activities = {**spacecraft.activities, **self.activities}
        max_orbits = max(1, int(np.ceil(self.orbit.num_orbits - 1e-9)))
        intervals: list[tuple[float, float, str]] = []
        for idx, ev in enumerate(self.events):
            self._validate_single_event(idx, ev, spacecraft, merged_activities)
            ev_name = ev.label or ev.activity
            try:
                ev_intervals = iter_event_intervals(ev, period_sec, total_duration_sec, max_orbits)
            except ValueError as exc:
                raise ValueError(f"Event #{idx + 1} {exc}") from exc
            if len(intervals) + len(ev_intervals) > MAX_EXPANDED_EVENTS:
                raise ValueError(
                    f"Expanded event interval count exceeds safety limit of {MAX_EXPANDED_EVENTS}"
                )
            for t_start, t_end in ev_intervals:
                intervals.append((t_start, t_end, ev_name))
        intervals.sort(key=lambda item: (item[0], item[1]))
        return intervals

    def validate_against(
        self,
        spacecraft: SpacecraftConfig,
        *,
        max_steps: int = MAX_SIMULATION_STEPS,
    ) -> None:
        """Validate scenario parameters, event definitions, and non-overlapping timelines."""
        period_sec, total_duration_sec = self._validate_scalar_fields(spacecraft, max_steps)
        intervals = self._collect_event_intervals(spacecraft, period_sec, total_duration_sec)
        for i in range(1, len(intervals)):
            prev_start, prev_end, prev_name = intervals[i - 1]
            curr_start, curr_end, curr_name = intervals[i]
            if prev_end > curr_start + 1e-6:
                raise ValueError(
                    f"Overlapping scheduled events detected: '{prev_name}' "
                    f"[{prev_start / 60.0:.2f}–{prev_end / 60.0:.2f} min] overlaps with "
                    f"'{curr_name}' [{curr_start / 60.0:.2f}–{curr_end / 60.0:.2f} min]."
                )


def _mode_str(val: Any) -> str:
    """Normalize YAML 1.1 boolean keys/values ('off' -> False, 'on' -> True) back to strings."""
    if val is False:
        return "off"
    if val is True:
        return "on"
    return str(val)


def _parse_activity(name: str, raw: Any) -> ActivityTemplate:
    raw_map = _opt_mapping(raw, f"activities.{name}")
    comp_modes = _opt_mapping(raw_map.get("component_modes"), f"activities.{name}.component_modes")
    return ActivityTemplate(
        name=name,
        pointing=_mode_str(raw_map.get("pointing", "sun")),
        boresight=_mode_str(raw_map.get("boresight", "panel")),
        component_modes={_mode_str(k): _mode_str(v) for k, v in comp_modes.items()},
        off_sun_deg=_finite_float(raw_map.get("off_sun_deg", 0.0), f"activities.{name}.off_sun_deg"),
        description=str(raw_map.get("description", "")),
        color=normalize_color_value(raw_map.get("color")),
    )


def _parse_components(raw_components: dict[str, Any]) -> dict[str, ComponentSpec]:
    components: dict[str, ComponentSpec] = {}
    for component_name, raw_component in raw_components.items():
        comp_map = _opt_mapping(raw_component, f"components.{component_name}")
        raw_modes = _opt_mapping(comp_map.get("modes"), f"components.{component_name}.modes")
        modes = {
            _mode_str(mode_key): _finite_float(watts, f"components.{component_name}.modes.{mode_key}")
            for mode_key, watts in raw_modes.items()
        }
        if not modes:
            raise ValueError(f"Component '{component_name}' must define at least one mode")
        default_mode = _mode_str(comp_map.get("default_mode", next(iter(modes.keys()))))
        eclipse_mode = comp_map.get("eclipse_mode")
        components[_mode_str(component_name)] = ComponentSpec(
            name=_mode_str(component_name),
            modes=modes,
            default_mode=default_mode,
            eclipse_mode=_mode_str(eclipse_mode) if eclipse_mode is not None else None,
            notes=str(comp_map.get("notes", "")),
        )
    return components


def load_spacecraft(path: str | Path) -> SpacecraftConfig:
    """Load, normalize, and validate a SpacecraftConfig from a YAML or JSON file."""
    raw = _load_structured_file(path)
    raw_solar_array = _opt_mapping(raw.get("solar_array"), "solar_array")
    solar_array = SolarArraySpec(
        max_power_w=_finite_float(raw_solar_array.get("max_power_w", 200.0), "solar_array.max_power_w"),
        efficiency=_finite_float(raw_solar_array.get("efficiency", 0.25), "solar_array.efficiency"),
        panel_normal_B=_unit_vector(
            raw_solar_array.get("panel_normal_B", [0.0, 0.0, 1.0]), "solar_array.panel_normal_B"
        ),
    )

    raw_geometry = _opt_mapping(raw.get("geometry"), "geometry")
    default_geometry = GeometrySpec()
    geometry = GeometrySpec(
        camera_boresight_B=_unit_vector(
            raw_geometry.get("camera_boresight_B", default_geometry.camera_boresight_B),
            "geometry.camera_boresight_B",
        ),
        antenna_boresight_B=_unit_vector(
            raw_geometry.get("antenna_boresight_B", default_geometry.antenna_boresight_B),
            "geometry.antenna_boresight_B",
        ),
    )

    raw_battery = _opt_mapping(raw.get("battery"), "battery")
    battery = BatterySpec(
        capacity_wh=_finite_float(raw_battery.get("capacity_wh", 500.0), "battery.capacity_wh"),
        min_soc_pct=_finite_float(raw_battery.get("min_soc_pct", 30.0), "battery.min_soc_pct"),
        default_initial_soc_pct=_finite_float(
            raw_battery.get("default_initial_soc_pct", 80.0), "battery.default_initial_soc_pct"
        ),
    )

    raw_activities = _opt_mapping(raw.get("activities"), "activities")
    activities = {
        str(name): _parse_activity(str(name), raw_activity)
        for name, raw_activity in raw_activities.items()
    }
    if "charging" not in activities:
        activities["charging"] = ActivityTemplate(name="charging", pointing="sun", boresight="panel")

    spacecraft = SpacecraftConfig(
        name=str(raw.get("name", "Spacecraft")),
        mass_kg=_finite_float(raw.get("mass_kg", 100.0), "mass_kg"),
        solar_array=solar_array,
        geometry=geometry,
        battery=battery,
        components=_parse_components(_opt_mapping(raw.get("components"), "components")),
        activities=activities,
        description=str(raw.get("description", "")),
    )
    spacecraft.validate()
    return spacecraft


def _parse_time_seconds(raw: dict[str, Any], sec_key: str, min_key: str, idx: int) -> float | None:
    if sec_key in raw and raw[sec_key] is not None:
        return _finite_float(raw[sec_key], f"events[{idx}].{sec_key}")
    if min_key in raw and raw[min_key] is not None:
        return _finite_float(raw[min_key], f"events[{idx}].{min_key}") * 60.0
    return None


def _parse_orbit_selector(raw_orbit: Any, idx: int) -> str | int | list[int]:
    if isinstance(raw_orbit, list):
        if any(isinstance(x, bool) for x in raw_orbit):
            raise ValueError(
                f"Event #{idx + 1} invalid orbit selector {raw_orbit!r}; booleans are not valid orbit numbers"
            )
        if any(not isinstance(x, int) for x in raw_orbit):
            raise ValueError(
                f"Event #{idx + 1} invalid orbit selector {raw_orbit!r}; orbit numbers must be integers"
            )
        return [int(x) for x in raw_orbit]
    if isinstance(raw_orbit, int) and not isinstance(raw_orbit, bool):
        return int(raw_orbit)
    return str(raw_orbit)


def _parse_events(raw_events: list[Any]) -> list[ScheduledEvent]:
    if len(raw_events) > MAX_EVENTS:
        raise ValueError(
            f"Scheduled event count ({len(raw_events)}) exceeds safety limit of {MAX_EVENTS}"
        )
    events: list[ScheduledEvent] = []
    for idx, item in enumerate(raw_events):
        if not isinstance(item, dict):
            raise ValueError(f"Event #{idx + 1} must be a mapping, got {type(item).__name__}")
        raw_act = item.get("activity")
        if raw_act is None or not str(raw_act).strip():
            raise ValueError(f"Event #{idx + 1} must specify 'activity'")
        start_sec = _parse_time_seconds(item, "start_sec", "start_min", idx)
        if start_sec is None:
            raise ValueError(f"Event #{idx + 1} must specify 'start_min' or 'start_sec'")
        duration_sec = _parse_time_seconds(item, "duration_sec", "duration_min", idx)
        if duration_sec is None:
            end_sec = _parse_time_seconds(item, "end_sec", "end_min", idx)
            if end_sec is None:
                raise ValueError(
                    f"Event #{idx + 1} must specify 'duration_min', 'duration_sec', 'end_min', or 'end_sec'"
                )
            duration_sec = end_sec - start_sec

        comp_modes = _opt_mapping(item.get("component_modes"), f"events[{idx}].component_modes")
        events.append(
            ScheduledEvent(
                activity=str(raw_act),
                start_sec=start_sec,
                duration_sec=duration_sec,
                orbit=_parse_orbit_selector(item.get("orbit", "all"), idx),
                pointing=str(item["pointing"]) if item.get("pointing") is not None else None,
                boresight=str(item["boresight"]) if item.get("boresight") is not None else None,
                off_sun_deg=(
                    _finite_float(item["off_sun_deg"], f"events[{idx}].off_sun_deg")
                    if item.get("off_sun_deg") is not None
                    else None
                ),
                target_lon_deg=(
                    _finite_float(item["target_lon_deg"], f"events[{idx}].target_lon_deg")
                    if item.get("target_lon_deg") is not None
                    else None
                ),
                target_lat_deg=_finite_float(item.get("target_lat_deg", 0.0), f"events[{idx}].target_lat_deg"),
                component_modes={_mode_str(k): _mode_str(v) for k, v in comp_modes.items()},
                label=str(item.get("label", raw_act)),
                color=normalize_color_value(item.get("color")),
            )
        )
    return events


def load_scenario(path: str | Path) -> ScenarioConfig:
    """Load and parse a ScenarioConfig from a YAML or JSON mission file."""
    raw = _load_structured_file(path)
    raw_orbit = _opt_mapping(raw.get("orbit"), "orbit")
    orbit = OrbitSpec(
        altitude_km=_finite_float(raw_orbit.get("altitude_km", 500.0), "orbit.altitude_km"),
        inclination_deg=_finite_float(raw_orbit.get("inclination_deg", 0.0), "orbit.inclination_deg"),
        raan_deg=_finite_float(raw_orbit.get("raan_deg", 0.0), "orbit.raan_deg"),
        num_orbits=_finite_float(raw_orbit.get("num_orbits", 1.0), "orbit.num_orbits"),
        start_at=str(raw_orbit.get("start_at", "dawn")),
        initial_true_anomaly_deg=_finite_float(
            raw_orbit.get("initial_true_anomaly_deg", 0.0), "orbit.initial_true_anomaly_deg"
        ),
        time_step_sec=_finite_float(raw_orbit.get("time_step_sec", 5.0), "orbit.time_step_sec"),
    )
    raw_activities = _opt_mapping(raw.get("activities"), "activities")
    activities = {
        str(name): _parse_activity(str(name), raw_activity)
        for name, raw_activity in raw_activities.items()
    }
    raw_default_modes = _opt_mapping(raw.get("default_component_modes"), "default_component_modes")
    initial_soc = raw.get("initial_soc_pct")

    return ScenarioConfig(
        name=str(raw.get("name", Path(path).stem)),
        description=str(raw.get("description", "")),
        orbit=orbit,
        default_activity=str(raw.get("default_activity", "charging")),
        default_component_modes={_mode_str(k): _mode_str(v) for k, v in raw_default_modes.items()},
        initial_soc_pct=_finite_float(initial_soc, "initial_soc_pct") if initial_soc is not None else None,
        normalize_solar_distance=bool(raw.get("normalize_solar_distance", True)),
        auto_eclipse_heaters=bool(raw.get("auto_eclipse_heaters", True)),
        activities=activities,
        events=_parse_events(_opt_list(raw.get("events"), "events")),
    )
