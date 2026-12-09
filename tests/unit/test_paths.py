"""Unit tests for wheel-safe configuration directory resolution in basanova.paths."""

from __future__ import annotations

from pathlib import Path

import pytest

from basanova.paths import CONFIG_DIR_ENV, default_spacecraft_path, resolve_configs_dir, scenarios_dir


def test_resolve_configs_dir_env_override_and_missing_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify BASANOVA_CONFIG_DIR overrides discovery when valid and raises FileNotFoundError when missing."""
    custom_cfg = tmp_path / "my_configs"
    custom_cfg.mkdir()
    monkeypatch.setenv(CONFIG_DIR_ENV, str(custom_cfg))

    assert resolve_configs_dir() == custom_cfg.resolve()
    assert default_spacecraft_path() == custom_cfg.resolve() / "spacecraft.yaml"
    assert scenarios_dir() == custom_cfg.resolve() / "scenarios"

    # Non-existent env target must fail loudly rather than silently falling back
    monkeypatch.setenv(CONFIG_DIR_ENV, str(tmp_path / "does_not_exist"))
    with pytest.raises(FileNotFoundError, match=CONFIG_DIR_ENV):
        resolve_configs_dir()


def test_resolve_configs_dir_cwd_and_repo_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    project_root: Path,
) -> None:
    """Verify cwd/configs takes precedence and repo-root configs/ is used when invoked outside the repo."""
    monkeypatch.delenv(CONFIG_DIR_ENV, raising=False)

    # When cwd has its own configs/ folder, resolve_configs_dir uses cwd/configs
    local_configs = tmp_path / "configs"
    local_configs.mkdir()
    monkeypatch.chdir(tmp_path)
    assert resolve_configs_dir() == local_configs

    # When cwd has no configs/ folder, resolve_configs_dir falls back to the repository configs/ directory
    empty_cwd = tmp_path / "elsewhere"
    empty_cwd.mkdir()
    monkeypatch.chdir(empty_cwd)
    assert resolve_configs_dir() == (project_root / "configs").resolve()
