"""Shared pytest fixtures and directory-based test markers."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from spacecraft_power.models import ScenarioConfig, SpacecraftConfig, load_scenario, load_spacecraft

ROOT_DIR = Path(__file__).resolve().parent.parent
SPACECRAFT_YAML = ROOT_DIR / "configs" / "spacecraft.yaml"
SCENARIOS_DIR = ROOT_DIR / "configs" / "scenarios"


@pytest.fixture(scope="session")
def project_root() -> Path:
    """Return the repository root path for locating configs and entry points."""
    return ROOT_DIR


@pytest.fixture(scope="session")
def spacecraft_yaml() -> Path:
    """Return the path to the default spacecraft YAML definition."""
    return SPACECRAFT_YAML


@pytest.fixture(scope="session")
def scenarios_dir() -> Path:
    """Return the directory containing starter mission scenario YAML files."""
    return SCENARIOS_DIR


@pytest.fixture(scope="session")
def spacecraft_cfg() -> SpacecraftConfig:
    """Load and cache the baseline spacecraft configuration once per test session."""
    return load_spacecraft(SPACECRAFT_YAML)


@pytest.fixture(scope="session")
def load_preset() -> Callable[[str], ScenarioConfig]:
    """Return a helper function that loads a starter scenario YAML by preset name."""

    def _loader(name: str) -> ScenarioConfig:
        filename = name if name.endswith(".yaml") else f"{name}.yaml"
        return load_scenario(SCENARIOS_DIR / filename)

    return _loader


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Automatically tag tests with unit / physics / integration markers by directory."""
    for item in items:
        parts = Path(str(item.fspath)).parts
        for tier in ("unit", "physics", "integration"):
            if tier in parts:
                # Enables `pytest -m "not integration"` without manual per-test decorators
                item.add_marker(getattr(pytest.mark, tier))
                break
