"""Configuration schemas and YAML/JSON loaders for spacecraft and mission scenarios."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .constants import MU_EARTH_M3_S2, REQ_EARTH_KM, iter_event_intervals

VALID_POINTING_MODES = {"sun", "nadir", "ground_target", "off_sun", "slew"}
VALID_BORESIGHTS = {"panel", "camera", "antenna"}
VALID_SOLAR_MODES = {"cosine_3d", "fixed_fraction", "zero_off_sun"}
VALID_START_AT = {"dawn", "noon", "angle"}
MAX_CONFIG_BYTES = 5 * 1024 * 1024
MAX_SIMULATION_STEPS = 200_000


def _unit_vector(vec: list[float] | tuple[float, ...], field_name: str) -> tuple[float, float, float]:
    if len(vec) != 3:
        raise ValueError(f"'{field_name}' must be a 3-element vector, got {vec!r}")
    arr = np.asarray(vec, dtype=float)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-9:
        raise ValueError(f"'{field_name}' cannot be the zero vector")
    arr = arr / norm
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _load_structured_file(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {file_path}")
    file_size = file_path.stat().st_size
    if file_size > MAX_CONFIG_BYTES:
        raise ValueError(
            f"Configuration file '{file_path}' exceeds maximum size of {MAX_CONFIG_BYTES} bytes ({file_size} bytes)"
        )
    text = file_path.read_text(encoding="utf-8")
    data = json.loads(text) if file_path.suffix.lower() == ".json" else yaml.safe_load(text)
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
    solar_fraction: float = 1.0
    off_sun_deg: float = 0.0
    description: str = ""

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
        if self.mass_kg <= 0:
            raise ValueError(f"mass_kg must be positive, got {self.mass_kg}")
        if self.solar_array.max_power_w < 0:
            raise ValueError("solar_array.max_power_w must be >= 0")
        if not 0.0 < self.solar_array.efficiency <= 1.0:
            raise ValueError("solar_array.efficiency must be in (0, 1]")
        if self.battery.capacity_wh <= 0:
            raise ValueError("battery.capacity_wh must be > 0")
        if not 0.0 <= self.battery.min_soc_pct <= 100.0:
            raise ValueError("battery.min_soc_pct must be in [0, 100]")
        if not 0.0 <= self.battery.default_initial_soc_pct <= 100.0:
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
            if watts < 0:
                raise ValueError(
                    f"Component '{comp.name}' mode '{mode_name}' has negative power draw {watts} W"
                )

    def validate_activity(self, act: ActivityTemplate) -> None:
        """Validate pointing, boresight, solar_fraction, and component modes of one activity."""
        if act.pointing not in VALID_POINTING_MODES:
            raise ValueError(
                f"Activity '{act.name}' pointing '{act.pointing}' must be one of {sorted(VALID_POINTING_MODES)}"
            )
        if act.boresight not in VALID_BORESIGHTS:
            raise ValueError(
                f"Activity '{act.name}' boresight '{act.boresight}' must be one of {sorted(VALID_BORESIGHTS)}"
            )
        if not 0.0 <= act.solar_fraction <= 1.0:
            raise ValueError(
                f"Activity '{act.name}' solar_fraction must be in [0, 1], got {act.solar_fraction}"
            )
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
    solar_fraction: float | None = None
    target_lon_deg: float | None = None
    target_lat_deg: float = 0.0
    component_modes: dict[str, str] = field(default_factory=dict)
    label: str = ""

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
    solar_mode: str = "cosine_3d"
    normalize_solar_distance: bool = True
    auto_eclipse_heaters: bool = True
    halt_on_breach: bool = False
    auto_slew: bool = False
    auto_slew_duration_sec: float = 60.0
    activities: dict[str, ActivityTemplate] = field(default_factory=dict)
    events: list[ScheduledEvent] = field(default_factory=list)

    def __post_init__(self) -> None:
        object.__setattr__(self, "default_component_modes", dict(self.default_component_modes))
        object.__setattr__(self, "activities", dict(self.activities))
        object.__setattr__(self, "events", list(self.events))

    def _validate_scalar_fields(self, spacecraft: SpacecraftConfig, max_steps: int) -> tuple[float, float]:
        if self.orbit.altitude_km <= 80.0:
            raise ValueError(f"orbit.altitude_km must be > 80 km, got {self.orbit.altitude_km}")
        if self.orbit.num_orbits <= 0.0:
            raise ValueError(f"orbit.num_orbits must be > 0, got {self.orbit.num_orbits}")
        if self.orbit.time_step_sec <= 0.0:
            raise ValueError(f"orbit.time_step_sec must be > 0, got {self.orbit.time_step_sec}")
        if self.orbit.start_at not in VALID_START_AT:
            raise ValueError(f"orbit.start_at must be one of {sorted(VALID_START_AT)}")
        if self.solar_mode not in VALID_SOLAR_MODES:
            raise ValueError(f"solar_mode must be one of {sorted(VALID_SOLAR_MODES)}")
        if self.initial_soc_pct is not None and not 0.0 <= self.initial_soc_pct <= 100.0:
            raise ValueError(f"initial_soc_pct must be in [0, 100], got {self.initial_soc_pct}")
        if self.auto_slew_duration_sec <= 0.0:
            raise ValueError(
                f"auto_slew_duration_sec must be > 0, got {self.auto_slew_duration_sec}"
            )

        r_orb_m = (REQ_EARTH_KM + self.orbit.altitude_km) * 1000.0
        period_sec = float(2.0 * np.pi * np.sqrt((r_orb_m**3) / MU_EARTH_M3_S2))
        total_duration_sec = self.orbit.num_orbits * period_sec
        est_steps = total_duration_sec / self.orbit.time_step_sec
        if est_steps > max_steps:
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
        if ev.duration_sec <= 0:
            raise ValueError(f"Event #{idx + 1} duration must be > 0")
        if ev.start_sec < 0:
            raise ValueError(f"Event #{idx + 1} start time must be >= 0")
        if ev.pointing is not None and ev.pointing not in VALID_POINTING_MODES:
            raise ValueError(f"Event #{idx + 1} invalid pointing '{ev.pointing}'")
        if ev.boresight is not None and ev.boresight not in VALID_BORESIGHTS:
            raise ValueError(
                f"Event #{idx + 1} invalid boresight '{ev.boresight}'; must be one of {sorted(VALID_BORESIGHTS)}"
            )
        if ev.solar_fraction is not None and not 0.0 <= ev.solar_fraction <= 1.0:
            raise ValueError(
                f"Event #{idx + 1} solar_fraction must be in [0, 1], got {ev.solar_fraction}"
            )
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


def _parse_activity(name: str, raw: dict[str, Any]) -> ActivityTemplate:
    return ActivityTemplate(
        name=name,
        pointing=_mode_str(raw.get("pointing", "sun")),
        boresight=_mode_str(raw.get("boresight", "panel")),
        component_modes={_mode_str(k): _mode_str(v) for k, v in raw.get("component_modes", {}).items()},
        solar_fraction=float(raw.get("solar_fraction", 1.0)),
        off_sun_deg=float(raw.get("off_sun_deg", 0.0)),
        description=str(raw.get("description", "")),
    )


def _parse_components(raw_components: dict[str, Any]) -> dict[str, ComponentSpec]:
    components: dict[str, ComponentSpec] = {}
    for component_name, raw_component in raw_components.items():
        modes = {_mode_str(mode_key): float(watts) for mode_key, watts in raw_component.get("modes", {}).items()}
        if not modes:
            raise ValueError(f"Component '{component_name}' must define at least one mode")
        default_mode = _mode_str(raw_component.get("default_mode", next(iter(modes.keys()))))
        eclipse_mode = raw_component.get("eclipse_mode")
        components[_mode_str(component_name)] = ComponentSpec(
            name=_mode_str(component_name),
            modes=modes,
            default_mode=default_mode,
            eclipse_mode=_mode_str(eclipse_mode) if eclipse_mode is not None else None,
            notes=str(raw_component.get("notes", "")),
        )
    return components


def load_spacecraft(path: str | Path) -> SpacecraftConfig:
    """Load, normalize, and validate a SpacecraftConfig from a YAML or JSON file."""
    raw = _load_structured_file(path)
    raw_solar_array = raw.get("solar_array", {})
    solar_array = SolarArraySpec(
        max_power_w=float(raw_solar_array.get("max_power_w", 200.0)),
        efficiency=float(raw_solar_array.get("efficiency", 0.25)),
        panel_normal_B=_unit_vector(
            raw_solar_array.get("panel_normal_B", [0.0, 0.0, 1.0]), "solar_array.panel_normal_B"
        ),
    )

    raw_geometry = raw.get("geometry", {})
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

    raw_battery = raw.get("battery", {})
    battery = BatterySpec(
        capacity_wh=float(raw_battery.get("capacity_wh", 500.0)),
        min_soc_pct=float(raw_battery.get("min_soc_pct", 30.0)),
        default_initial_soc_pct=float(raw_battery.get("default_initial_soc_pct", 80.0)),
    )

    activities = {
        str(name): _parse_activity(str(name), raw_activity)
        for name, raw_activity in raw.get("activities", {}).items()
    }
    if "charging" not in activities:
        activities["charging"] = ActivityTemplate(name="charging", pointing="sun", boresight="panel")

    spacecraft = SpacecraftConfig(
        name=str(raw.get("name", "Spacecraft")),
        mass_kg=float(raw.get("mass_kg", 100.0)),
        solar_array=solar_array,
        geometry=geometry,
        battery=battery,
        components=_parse_components(raw.get("components", {})),
        activities=activities,
        description=str(raw.get("description", "")),
    )
    spacecraft.validate()
    return spacecraft


def _parse_time_seconds(raw: dict[str, Any], sec_key: str, min_key: str) -> float | None:
    if sec_key in raw and raw[sec_key] is not None:
        return float(raw[sec_key])
    if min_key in raw and raw[min_key] is not None:
        return float(raw[min_key]) * 60.0
    return None


def _parse_events(raw_events: list[dict[str, Any]]) -> list[ScheduledEvent]:
    events: list[ScheduledEvent] = []
    for idx, raw_event in enumerate(raw_events):
        start_sec = _parse_time_seconds(raw_event, "start_sec", "start_min")
        if start_sec is None:
            raise ValueError(f"Event #{idx + 1} must specify 'start_min' or 'start_sec'")
        duration_sec = _parse_time_seconds(raw_event, "duration_sec", "duration_min")
        if duration_sec is None:
            end_sec = _parse_time_seconds(raw_event, "end_sec", "end_min")
            if end_sec is None:
                raise ValueError(
                    f"Event #{idx + 1} must specify 'duration_min', 'duration_sec', 'end_min', or 'end_sec'"
                )
            duration_sec = end_sec - start_sec

        raw_orbit = raw_event.get("orbit", "all")
        if isinstance(raw_orbit, list):
            if any(isinstance(x, bool) for x in raw_orbit):
                raise ValueError(
                    f"Event #{idx + 1} invalid orbit selector {raw_orbit!r}; booleans are not valid orbit numbers"
                )
            orbit_selector: str | int | list[int] = [int(x) for x in raw_orbit]
        elif isinstance(raw_orbit, int) and not isinstance(raw_orbit, bool):
            orbit_selector = int(raw_orbit)
        else:
            orbit_selector = str(raw_orbit)

        events.append(
            ScheduledEvent(
                activity=str(raw_event["activity"]),
                start_sec=start_sec,
                duration_sec=duration_sec,
                orbit=orbit_selector,
                pointing=str(raw_event["pointing"]) if "pointing" in raw_event else None,
                boresight=str(raw_event["boresight"]) if "boresight" in raw_event else None,
                off_sun_deg=float(raw_event["off_sun_deg"]) if "off_sun_deg" in raw_event else None,
                solar_fraction=float(raw_event["solar_fraction"]) if "solar_fraction" in raw_event else None,
                target_lon_deg=float(raw_event["target_lon_deg"]) if "target_lon_deg" in raw_event else None,
                target_lat_deg=float(raw_event.get("target_lat_deg", 0.0)),
                component_modes={
                    _mode_str(k): _mode_str(v) for k, v in raw_event.get("component_modes", {}).items()
                },
                label=str(raw_event.get("label", raw_event["activity"])),
            )
        )
    return events


def load_scenario(path: str | Path) -> ScenarioConfig:
    """Load and parse a ScenarioConfig from a YAML or JSON mission file."""
    raw = _load_structured_file(path)
    raw_orbit = raw.get("orbit", {})
    orbit = OrbitSpec(
        altitude_km=float(raw_orbit.get("altitude_km", 500.0)),
        inclination_deg=float(raw_orbit.get("inclination_deg", 0.0)),
        raan_deg=float(raw_orbit.get("raan_deg", 0.0)),
        num_orbits=float(raw_orbit.get("num_orbits", 1.0)),
        start_at=str(raw_orbit.get("start_at", "dawn")),
        initial_true_anomaly_deg=float(raw_orbit.get("initial_true_anomaly_deg", 0.0)),
        time_step_sec=float(raw_orbit.get("time_step_sec", 5.0)),
    )
    activities = {
        str(name): _parse_activity(str(name), raw_activity)
        for name, raw_activity in raw.get("activities", {}).items()
    }
    initial_soc = raw.get("initial_soc_pct")
    auto_slew_duration_sec = _parse_time_seconds(raw, "auto_slew_duration_sec", "auto_slew_duration_min")

    return ScenarioConfig(
        name=str(raw.get("name", Path(path).stem)),
        description=str(raw.get("description", "")),
        orbit=orbit,
        default_activity=str(raw.get("default_activity", "charging")),
        default_component_modes={
            _mode_str(k): _mode_str(v) for k, v in raw.get("default_component_modes", {}).items()
        },
        initial_soc_pct=float(initial_soc) if initial_soc is not None else None,
        solar_mode=str(raw.get("solar_mode", "cosine_3d")),
        normalize_solar_distance=bool(raw.get("normalize_solar_distance", True)),
        auto_eclipse_heaters=bool(raw.get("auto_eclipse_heaters", True)),
        halt_on_breach=bool(raw.get("halt_on_breach", False)),
        auto_slew=bool(raw.get("auto_slew", False)),
        auto_slew_duration_sec=float(auto_slew_duration_sec) if auto_slew_duration_sec is not None else 60.0,
        activities=activities,
        events=_parse_events(raw.get("events", [])),
    )
