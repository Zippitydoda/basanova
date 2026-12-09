"""Wheel-safe path resolution for spacecraft and mission scenario configuration directories."""

from __future__ import annotations

import os
from pathlib import Path

CONFIG_DIR_ENV = "SPACECRAFT_POWER_CONFIG_DIR"


def resolve_configs_dir() -> Path:
    """Locate the ``configs`` directory cleanly across editable, wheel, and custom deployments."""
    env_override = os.environ.get(CONFIG_DIR_ENV)
    if env_override:
        env_path = Path(env_override).expanduser().resolve()
        if env_path.is_dir():
            return env_path
        raise FileNotFoundError(
            f"{CONFIG_DIR_ENV} points to non-existent directory: {env_path}"
        )

    cwd_configs = Path.cwd() / "configs"
    if cwd_configs.is_dir():
        return cwd_configs

    repo_configs = Path(__file__).resolve().parent.parent.parent / "configs"
    if repo_configs.is_dir():
        return repo_configs

    raise FileNotFoundError(
        "Unable to locate the 'configs' directory. Run from the repository root or set "
        f"{CONFIG_DIR_ENV} to your configs directory."
    )


def default_spacecraft_path() -> Path:
    """Return the path to the default spacecraft YAML definition."""
    return resolve_configs_dir() / "spacecraft.yaml"


def scenarios_dir() -> Path:
    """Return the directory containing mission scenario configuration files."""
    return resolve_configs_dir() / "scenarios"
