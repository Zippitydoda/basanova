"""B.A.S.A. Nova — Spacecraft electrical power system modeling built with Basilisk (BSK)."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .models import (
    ActivityTemplate,
    BatterySpec,
    ComponentSpec,
    OrbitSpec,
    ScenarioConfig,
    ScheduledEvent,
    SolarArraySpec,
    SpacecraftConfig,
    load_scenario,
    load_spacecraft,
)
from .results import (
    SimulationOverrides,
    SimulationResult,
    SimulationSummary,
)

if TYPE_CHECKING:
    from .capacity import (
        CapacitySweepConfig,
        CapacitySweepResult,
        PassSweepPoint,
        PassTimingSpec,
        run_pass_capacity_sweep,
    )
    from .simulation import run_simulation
    from .verification import HandCalcBenchmark, verify_constant_load_single_orbit

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "CapacitySweepConfig": (".capacity", "CapacitySweepConfig"),
    "CapacitySweepResult": (".capacity", "CapacitySweepResult"),
    "HandCalcBenchmark": (".verification", "HandCalcBenchmark"),
    "PassSweepPoint": (".capacity", "PassSweepPoint"),
    "PassTimingSpec": (".capacity", "PassTimingSpec"),
    "run_pass_capacity_sweep": (".capacity", "run_pass_capacity_sweep"),
    "run_simulation": (".simulation", "run_simulation"),
    "verify_constant_load_single_orbit": (".verification", "verify_constant_load_single_orbit"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(import_module(module_name, __name__), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)


__all__ = [
    "ActivityTemplate",
    "BatterySpec",
    "CapacitySweepConfig",
    "CapacitySweepResult",
    "ComponentSpec",
    "HandCalcBenchmark",
    "OrbitSpec",
    "PassSweepPoint",
    "PassTimingSpec",
    "ScenarioConfig",
    "ScheduledEvent",
    "SimulationOverrides",
    "SimulationResult",
    "SimulationSummary",
    "SolarArraySpec",
    "SpacecraftConfig",
    "load_scenario",
    "load_spacecraft",
    "run_pass_capacity_sweep",
    "run_simulation",
    "verify_constant_load_single_orbit",
]
