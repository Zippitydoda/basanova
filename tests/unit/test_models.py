"""Unit tests for spacecraft/scenario configuration schemas, loaders, and validation guards."""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from basanova.models import (
    MAX_CONFIG_BYTES,
    MAX_EVENTS,
    MAX_EXPANDED_EVENTS,
    MAX_YAML_ALIASES,
    ActivityTemplate,
    ComponentSpec,
    ScenarioConfig,
    ScheduledEvent,
    SpacecraftConfig,
    load_scenario,
    load_spacecraft,
)


def test_overlapping_events_rejected_while_adjacent_allowed(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Ensure adjacent (end == start) events pass validation while same-orbit and cross-orbit overlaps fail.

    Explicitly constructs adjacent windows instead of relying solely on external YAML fixtures,
    and checks both intra-orbit and cross-selector ('all' vs 'absolute') overlap detection.
    """
    easy = load_preset("easy")
    # Adjacent events (end == next start) must be accepted cleanly without false positives
    adjacent = dataclasses.replace(
        easy,
        events=[
            ScheduledEvent(activity="imaging", start_sec=600.0, duration_sec=300.0, orbit=1, label="First"),
            ScheduledEvent(activity="downlinking", start_sec=900.0, duration_sec=240.0, orbit=1, label="Second"),
        ],
    )
    adjacent.validate_against(spacecraft_cfg)

    # Same-orbit overlap: [600, 900] overlaps [720, 960]
    overlapping = dataclasses.replace(
        easy,
        events=[
            ScheduledEvent(activity="imaging", start_sec=600.0, duration_sec=300.0, orbit=1, label="A"),
            ScheduledEvent(activity="downlinking", start_sec=720.0, duration_sec=240.0, orbit=1, label="B"),
        ],
    )
    with pytest.raises(ValueError, match="Overlapping"):
        overlapping.validate_against(spacecraft_cfg)

    # Cross-selector overlap: orbit="all" on orbit 1 [600, 900] overlaps orbit="absolute" [800, 1000]
    cross_overlap = dataclasses.replace(
        easy,
        events=[
            ScheduledEvent(activity="imaging", start_sec=600.0, duration_sec=300.0, orbit="all", label="Recurring"),
            ScheduledEvent(activity="downlinking", start_sec=800.0, duration_sec=200.0, orbit="absolute", label="Abs"),
        ],
    )
    with pytest.raises(ValueError, match="Overlapping"):
        cross_overlap.validate_against(spacecraft_cfg)


def test_max_steps_dos_guard(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Reject simulations whose step count exceeds max_steps while allowing runs under the limit."""
    basic = load_preset("basic")
    # 1 orbit at 500 km (~5677 s) with dt=5 s is ~1,135 steps: well within limit=2,000, rejected by limit=500
    one_orbit = dataclasses.replace(basic, orbit=dataclasses.replace(basic.orbit, num_orbits=1.0, time_step_sec=5.0))
    one_orbit.validate_against(spacecraft_cfg, max_steps=2000)
    with pytest.raises(ValueError, match="exceeds safety limit"):
        one_orbit.validate_against(spacecraft_cfg, max_steps=500)

    # Default MAX_SIMULATION_STEPS (200,000) guard blocks extreme step counts
    huge_orbit = dataclasses.replace(basic.orbit, num_orbits=10000.0, time_step_sec=0.01)
    huge_scen = dataclasses.replace(basic, orbit=huge_orbit)
    with pytest.raises(ValueError, match="exceeds safety limit"):
        huge_scen.validate_against(spacecraft_cfg)


@pytest.mark.parametrize(
    ("mutator", "match_pattern"),
    [
        (lambda sc: dataclasses.replace(sc, mass_kg=0.0), "mass_kg"),
        (
            lambda sc: dataclasses.replace(
                sc, solar_array=dataclasses.replace(sc.solar_array, max_power_w=-1.0)
            ),
            "max_power_w",
        ),
        (
            lambda sc: dataclasses.replace(
                sc, solar_array=dataclasses.replace(sc.solar_array, efficiency=0.0)
            ),
            "efficiency",
        ),
        (
            lambda sc: dataclasses.replace(
                sc, solar_array=dataclasses.replace(sc.solar_array, efficiency=1.5)
            ),
            "efficiency",
        ),
        (
            lambda sc: dataclasses.replace(
                sc, battery=dataclasses.replace(sc.battery, capacity_wh=0.0)
            ),
            "capacity_wh",
        ),
        (
            lambda sc: dataclasses.replace(
                sc, battery=dataclasses.replace(sc.battery, min_soc_pct=105.0)
            ),
            "min_soc_pct",
        ),
        (
            lambda sc: dataclasses.replace(
                sc, battery=dataclasses.replace(sc.battery, default_initial_soc_pct=-5.0)
            ),
            "default_initial_soc_pct",
        ),
    ],
)
def test_spacecraft_validate_rejects_invalid_bus_bounds(
    spacecraft_cfg: SpacecraftConfig,
    mutator: Callable[[SpacecraftConfig], SpacecraftConfig],
    match_pattern: str,
) -> None:
    """Verify SpacecraftConfig.validate() rejects out-of-range mass, solar, and battery parameters."""
    bad_sc = mutator(spacecraft_cfg)
    with pytest.raises(ValueError, match=match_pattern):
        bad_sc.validate()


def test_spacecraft_validate_rejects_invalid_components_and_activities(
    spacecraft_cfg: SpacecraftConfig,
) -> None:
    """Verify SpacecraftConfig.validate() enforces component mode cross-references and activity schemas."""
    # Component default_mode missing from modes map
    bad_default = ComponentSpec(name="bad", modes={"low": 5.0}, default_mode="missing")
    with pytest.raises(ValueError, match="default_mode"):
        dataclasses.replace(spacecraft_cfg, components={**spacecraft_cfg.components, "bad": bad_default}).validate()

    # Component eclipse_mode missing from modes map
    bad_eclipse = ComponentSpec(name="bad", modes={"off": 0.0}, default_mode="off", eclipse_mode="ghost")
    with pytest.raises(ValueError, match="eclipse_mode"):
        dataclasses.replace(spacecraft_cfg, components={**spacecraft_cfg.components, "bad": bad_eclipse}).validate()

    # Negative component wattage violates physical sink bounds
    neg_power = ComponentSpec(name="bad", modes={"low": -2.0}, default_mode="low")
    with pytest.raises(ValueError, match="negative power draw"):
        dataclasses.replace(spacecraft_cfg, components={**spacecraft_cfg.components, "bad": neg_power}).validate()

    # Activity invalid pointing, boresight, unknown component, and unknown mode
    bad_activities = [
        (ActivityTemplate(name="x", pointing="invalid"), "pointing"),
        (ActivityTemplate(name="x", boresight="thruster"), "boresight"),
        (ActivityTemplate(name="x", component_modes={"nonexistent": "low"}), "unknown component"),
        (ActivityTemplate(name="x", component_modes={"camera": "turbo"}), "has no mode"),
    ]
    for bad_act, pattern in bad_activities:
        sc_bad_act = dataclasses.replace(spacecraft_cfg, activities={**spacecraft_cfg.activities, "x": bad_act})
        with pytest.raises(ValueError, match=pattern):
            sc_bad_act.validate()


@pytest.mark.parametrize(
    ("mutator", "match_pattern"),
    [
        (lambda s: dataclasses.replace(s, orbit=dataclasses.replace(s.orbit, altitude_km=80.0)), "altitude_km"),
        (lambda s: dataclasses.replace(s, orbit=dataclasses.replace(s.orbit, num_orbits=0.0)), "num_orbits"),
        (lambda s: dataclasses.replace(s, orbit=dataclasses.replace(s.orbit, time_step_sec=-1.0)), "time_step_sec"),
        (lambda s: dataclasses.replace(s, orbit=dataclasses.replace(s.orbit, start_at="midnight")), "start_at"),
        (lambda s: dataclasses.replace(s, initial_soc_pct=120.0), "initial_soc_pct"),
        (lambda s: dataclasses.replace(s, default_activity="unknown_act"), "default_activity"),
        (lambda s: dataclasses.replace(s, default_component_modes={"ghost": "on"}), "Unknown component"),
        (lambda s: dataclasses.replace(s, default_component_modes={"camera": "turbo"}), "has no mode"),
    ],
)
def test_scenario_validate_rejects_invalid_scalar_fields(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
    mutator: Callable[[ScenarioConfig], ScenarioConfig],
    match_pattern: str,
) -> None:
    """Verify ScenarioConfig.validate_against() rejects invalid orbit, solar, SoC, and default-mode settings."""
    basic = load_preset("basic")
    with pytest.raises(ValueError, match=match_pattern):
        mutator(basic).validate_against(spacecraft_cfg)


@pytest.mark.parametrize(
    ("bad_event", "match_pattern"),
    [
        (ScheduledEvent(activity="nonexistent", start_sec=60.0, duration_sec=60.0), "unknown activity"),
        (ScheduledEvent(activity="imaging", start_sec=60.0, duration_sec=0.0), "duration must be > 0"),
        (ScheduledEvent(activity="imaging", start_sec=-10.0, duration_sec=60.0), "start time must be >= 0"),
        (ScheduledEvent(activity="imaging", start_sec=60.0, duration_sec=60.0, pointing="bad"), "invalid pointing"),
        (ScheduledEvent(activity="imaging", start_sec=60.0, duration_sec=60.0, boresight="bad"), "invalid boresight"),
        (
            ScheduledEvent(activity="imaging", start_sec=60.0, duration_sec=60.0, component_modes={"ghost": "on"}),
            "unknown component",
        ),
        (
            ScheduledEvent(activity="imaging", start_sec=60.0, duration_sec=60.0, component_modes={"camera": "turbo"}),
            "has no mode",
        ),
    ],
)
def test_scenario_validate_rejects_invalid_event_fields(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
    bad_event: ScheduledEvent,
    match_pattern: str,
) -> None:
    """Verify ScenarioConfig.validate_against() rejects malformed per-event fields and mode overrides."""
    basic = load_preset("basic")
    with pytest.raises(ValueError, match=match_pattern):
        dataclasses.replace(basic, events=[bad_event]).validate_against(spacecraft_cfg)


def test_load_spacecraft_json_normalization_and_loader_guards(tmp_path: Path) -> None:
    """Verify JSON loading, unit-vector normalization, YAML 1.1 boolean keys, auto-charging, and file guards."""
    # Valid JSON config with unnormalized vectors, YAML-style bool mode keys, and omitted 'charging' activity
    sc_payload: dict[str, Any] = {
        "name": "JsonSat-1",
        "mass_kg": 50.0,
        "solar_array": {"max_power_w": 120.0, "efficiency": 0.3, "panel_normal_B": [0.0, 0.0, 5.0]},
        "geometry": {"camera_boresight_B": [3.0, 4.0, 0.0], "antenna_boresight_B": [0.0, 2.0, 0.0]},
        "battery": {"capacity_wh": 250.0, "min_soc_pct": 20.0, "default_initial_soc_pct": 75.0},
        "components": {
            "bus": {"modes": {"off": 0.0, "on": 12.0}, "default_mode": "on"},
        },
        "activities": {},
    }
    json_path = tmp_path / "sat.json"
    json_path.write_text(json.dumps(sc_payload), encoding="utf-8")
    loaded = load_spacecraft(json_path)

    # Vectors must be normalized to unit length and default 'charging' activity auto-populated
    assert loaded.name == "JsonSat-1"
    assert loaded.solar_array.panel_normal_B == pytest.approx((0.0, 0.0, 1.0))
    assert loaded.geometry.camera_boresight_B == pytest.approx((0.6, 0.8, 0.0))
    assert "charging" in loaded.activities
    assert loaded.battery.capacity_j == pytest.approx(250.0 * 3600.0)

    # YAML 1.1 unquoted `on`/`off` keys must be normalized back to strings "on"/"off"
    yaml_bool_path = tmp_path / "bool_modes.yaml"
    yaml_bool_path.write_text(
        "name: BoolSat\n"
        "components:\n"
        "  heater:\n"
        "    default_mode: off\n"
        "    eclipse_mode: on\n"
        "    modes:\n"
        "      off: 0.0\n"
        "      on: 8.0\n",
        encoding="utf-8",
    )
    bool_sc = load_spacecraft(yaml_bool_path)
    assert bool_sc.components["heater"].default_mode == "off"
    assert bool_sc.components["heater"].eclipse_mode == "on"
    assert bool_sc.components["heater"].power_for_mode("on") == 8.0

    # Zero vector and wrong-length vector must be rejected by _unit_vector
    bad_vec_path = tmp_path / "zero_vec.json"
    sc_payload["solar_array"]["panel_normal_B"] = [0.0, 0.0, 0.0]
    bad_vec_path.write_text(json.dumps(sc_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="zero vector"):
        load_spacecraft(bad_vec_path)

    short_vec_path = tmp_path / "short_vec.json"
    sc_payload["solar_array"]["panel_normal_B"] = [1.0, 0.0]
    short_vec_path.write_text(json.dumps(sc_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="3-element vector"):
        load_spacecraft(short_vec_path)

    # Empty component modes, non-dict root, missing file, and oversized config DoS guard
    empty_modes_path = tmp_path / "empty_modes.yaml"
    empty_modes_path.write_text("name: Bad\ncomponents:\n  bus:\n    modes: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="at least one mode"):
        load_spacecraft(empty_modes_path)

    list_root_path = tmp_path / "list_root.yaml"
    list_root_path.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="top-level mapping"):
        load_spacecraft(list_root_path)

    with pytest.raises(FileNotFoundError):
        load_spacecraft(tmp_path / "missing_spacecraft.yaml")

    huge_path = tmp_path / "too_large.yaml"
    huge_path.write_bytes(b"a" * (MAX_CONFIG_BYTES + 1))
    with pytest.raises(ValueError, match="exceeds maximum size"):
        load_spacecraft(huge_path)


def test_load_scenario_end_time_syntax_and_malformed_events(
    spacecraft_cfg: SpacecraftConfig,
    tmp_path: Path,
) -> None:
    """Verify end_min/end_sec event parsing, missing-field errors, and rejection of boolean orbit selectors."""
    # end_min and end_sec syntax should compute duration_sec = end_sec - start_sec
    scen_path = tmp_path / "end_syntax.yaml"
    scen_path.write_text(
        "name: EndSyntax\n"
        "events:\n"
        "  - activity: imaging\n"
        "    start_min: 10.0\n"
        "    end_min: 15.0\n"
        "    orbit: [1, 2]\n"
        "  - activity: downlinking\n"
        "    start_sec: 1200.0\n"
        "    end_sec: 1500.0\n"
        "    orbit: 1\n",
        encoding="utf-8",
    )
    scen = load_scenario(scen_path)
    assert scen.events[0].start_sec == 600.0
    assert scen.events[0].duration_sec == 300.0
    assert scen.events[0].orbit == [1, 2]
    assert scen.events[1].duration_sec == 300.0
    assert scen.events[1].orbit == 1
    scen.validate_against(spacecraft_cfg)

    # Missing start time or missing duration/end must fail loudly
    no_start = tmp_path / "no_start.yaml"
    no_start.write_text("events:\n  - activity: imaging\n    duration_min: 5.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="start_min"):
        load_scenario(no_start)

    no_dur = tmp_path / "no_dur.yaml"
    no_dur.write_text("events:\n  - activity: imaging\n    start_min: 5.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duration_min"):
        load_scenario(no_dur)

    # YAML boolean orbit selectors (orbit: true / orbit: [true]) must not silently coerce to orbit 1
    bool_orbit = tmp_path / "bool_orbit.yaml"
    bool_orbit.write_text(
        "events:\n  - activity: imaging\n    start_min: 5.0\n    duration_min: 2.0\n    orbit: true\n",
        encoding="utf-8",
    )
    loaded_bool = load_scenario(bool_orbit)
    with pytest.raises(ValueError, match="Invalid orbit selector"):
        loaded_bool.validate_against(spacecraft_cfg)

    bool_list_orbit = tmp_path / "bool_list_orbit.yaml"
    bool_list_orbit.write_text(
        "events:\n  - activity: imaging\n    start_min: 5.0\n    duration_min: 2.0\n    orbit: [true]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="booleans"):
        load_scenario(bool_list_orbit)


def test_security_rejects_non_finite_values_and_extreme_dos_bounds(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
    tmp_path: Path,
) -> None:
    """Reject NaN/inf inputs, sub-millisecond time steps, unbounded num_orbits, and excessive event counts."""
    nan_json = tmp_path / "nan_scen.json"
    nan_json.write_text('{"orbit": {"altitude_km": NaN}}', encoding="utf-8")
    with pytest.raises(ValueError, match="Non-finite JSON constant"):
        load_scenario(nan_json)

    inf_yaml = tmp_path / "inf_scen.yaml"
    inf_yaml.write_text("orbit:\n  altitude_km: .inf\n", encoding="utf-8")
    with pytest.raises(ValueError, match="finite number"):
        load_scenario(inf_yaml)

    nan_sc = dataclasses.replace(spacecraft_cfg, mass_kg=float("nan"))
    with pytest.raises(ValueError, match="mass_kg"):
        nan_sc.validate()

    nan_vec_sc = dataclasses.replace(
        spacecraft_cfg,
        solar_array=dataclasses.replace(spacecraft_cfg.solar_array, panel_normal_B=(float("nan"), 0.0, 1.0)),
    )
    with pytest.raises(ValueError, match="finite"):
        nan_vec_sc.validate()

    basic = load_preset("basic")
    sub_ns_scen = dataclasses.replace(
        basic,
        orbit=dataclasses.replace(basic.orbit, num_orbits=1e-9, time_step_sec=1e-10),
    )
    with pytest.raises(ValueError, match="time_step_sec"):
        sub_ns_scen.validate_against(spacecraft_cfg)

    huge_orbits = dataclasses.replace(
        basic,
        orbit=dataclasses.replace(basic.orbit, num_orbits=1e8, time_step_sec=1e8),
    )
    with pytest.raises(ValueError, match="exceeds safety limit"):
        huge_orbits.validate_against(spacecraft_cfg)

    many_events = [
        ScheduledEvent(activity="imaging", start_sec=float(i), duration_sec=0.5, orbit=1)
        for i in range(MAX_EVENTS + 1)
    ]
    with pytest.raises(ValueError, match="exceeds safety limit"):
        dataclasses.replace(basic, events=many_events).validate_against(spacecraft_cfg)

    exp_events = [
        ScheduledEvent(activity="imaging", start_sec=float(i) * 2.0, duration_sec=1.0, orbit="all")
        for i in range(25)
    ]
    with pytest.raises(ValueError, match="exceeds safety limit"):
        dataclasses.replace(
            basic,
            orbit=dataclasses.replace(basic.orbit, num_orbits=MAX_EXPANDED_EVENTS // 20, time_step_sec=1000.0),
            events=exp_events,
        ).validate_against(spacecraft_cfg)


def test_security_rejects_yaml_alias_bombs_non_regular_paths_and_malformed_types(
    tmp_path: Path,
) -> None:
    """Reject YAML alias expansion bombs, non-regular files, and malformed schema container types."""
    alias_lines = ["name: Bomb", "a: &a [1, 1]", "b:"]
    alias_lines.extend("  - *a" for _ in range(MAX_YAML_ALIASES + 5))
    bomb_yaml = tmp_path / "bomb.yaml"
    bomb_yaml.write_text("\n".join(alias_lines), encoding="utf-8")
    with pytest.raises(ValueError, match="alias count"):
        load_scenario(bomb_yaml)

    subdir = tmp_path / "dir_not_file.yaml"
    subdir.mkdir()
    with pytest.raises(ValueError, match="regular file"):
        load_spacecraft(subdir)

    bad_container = tmp_path / "bad_container.yaml"
    bad_container.write_text("name: Bad\nsolar_array: [1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected mapping"):
        load_spacecraft(bad_container)

    missing_activity = tmp_path / "missing_activity.yaml"
    missing_activity.write_text("events:\n  - start_min: 5.0\n    duration_min: 1.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must specify 'activity'"):
        load_scenario(missing_activity)


def test_activity_and_event_color_loading_and_validation(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
    tmp_path: Path,
) -> None:
    """Verify activity/event color normalization on YAML load and validation guards for invalid colors."""
    sc_yaml = tmp_path / "colored_sc.yaml"
    sc_yaml.write_text(
        "name: ColorSat\n"
        "components:\n"
        "  bus:\n"
        "    default_mode: on\n"
        "    modes:\n"
        "      on: 10.0\n"
        "activities:\n"
        "  charging:\n"
        "    pointing: sun\n"
        "    color: Auto\n"
        "  scan:\n"
        "    pointing: nadir\n"
        "    color: Cyan\n"
        "  beacon:\n"
        "    pointing: nadir\n"
        "    color: '#EC4899'\n",
        encoding="utf-8",
    )
    loaded_sc = load_spacecraft(sc_yaml)
    assert loaded_sc.activities["charging"].color is None
    assert loaded_sc.activities["scan"].color == "#06b6d4"
    assert loaded_sc.activities["beacon"].color == "#ec4899"

    scen_yaml = tmp_path / "colored_scen.yaml"
    scen_yaml.write_text(
        "name: ColorScen\n"
        "activities:\n"
        "  custom_act:\n"
        "    pointing: nadir\n"
        "    color: Teal\n"
        "events:\n"
        "  - activity: imaging\n"
        "    start_min: 5.0\n"
        "    duration_min: 2.0\n"
        "    color: Magenta\n"
        "  - activity: custom_act\n"
        "    start_min: 10.0\n"
        "    duration_min: 2.0\n"
        "    color: ''\n",
        encoding="utf-8",
    )
    loaded_scen = load_scenario(scen_yaml)
    assert loaded_scen.activities["custom_act"].color == "#14b8a6"
    assert loaded_scen.events[0].color == "#ec4899"
    assert loaded_scen.events[1].color is None
    loaded_scen.validate_against(spacecraft_cfg)

    bad_sc = dataclasses.replace(
        spacecraft_cfg,
        activities={**spacecraft_cfg.activities, "bad": ActivityTemplate(name="bad", color="not-a-color")},
    )
    with pytest.raises(ValueError, match="invalid color"):
        bad_sc.validate()

    basic = load_preset("basic")
    bad_ev = ScheduledEvent(activity="imaging", start_sec=60.0, duration_sec=60.0, color="#123")
    with pytest.raises(ValueError, match="invalid color"):
        dataclasses.replace(basic, events=[bad_ev]).validate_against(spacecraft_cfg)

    bad_yaml = tmp_path / "bad_color.yaml"
    bad_yaml.write_text(
        "events:\n  - activity: imaging\n    start_min: 5.0\n    duration_min: 2.0\n    color: nope\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid color"):
        load_scenario(bad_yaml)
