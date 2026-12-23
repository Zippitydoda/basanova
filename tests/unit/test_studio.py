"""Unit and physics-equivalence tests for the Component & Macro Studio schema and compiler."""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
import json
import math
from pathlib import Path

import pytest
import yaml

from basanova.models import OrbitSpec, ScenarioConfig, SpacecraftConfig, load_scenario, load_spacecraft
from basanova.simulation import run_simulation
from basanova.studio_compiler import (
    StudioValidationError,
    compile_studio_workspace,
    compute_orbit_lighting_bands,
    export_basanova_yaml,
    export_flight_seq,
    export_studio_json,
    validate_studio_workspace,
)
from basanova.studio_models import (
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
from basanova.studio_seed import build_studio_workspace
from basanova.telemetry_utils import activity_color


def test_studio_workspace_round_trip_and_type_guards(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify JSON dict round-trip plus strict rejection of bool-as-numeric and non-finite inputs."""
    workspace = build_studio_workspace(spacecraft_cfg, load_preset("easy"))
    round_tripped = StudioWorkspace.from_dict(workspace.to_dict())
    assert round_tripped == workspace

    with pytest.raises(ValueError, match="finite number"):
        CommandParameterSpec.from_dict({"name": "rpm", "type": "float", "default": True})
    with pytest.raises(ValueError, match="finite number"):
        CommandPowerEffect.from_dict({"baseWatts": float("nan")})
    with pytest.raises(ValueError, match="integer"):
        StudioComponentSpec.from_dict(
            {"id": "c1", "name": "Bad", "subsystem": "ADCS", "apid": True}
        )


def test_easy_preset_groups_into_multi_step_pass_macros(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify easy.yaml seeds two cohesive multi-step RTS pass macros with non-zero delays plus EnterSunSafe."""
    ws = build_studio_workspace(spacecraft_cfg, load_preset("easy"))
    names = [m.name for m in ws.macros]
    assert names == ["ImagingPass", "DownlinkPass", "EnterSunSafe"]
    assert len(ws.placements) == 2
    assert any(step.delay_sec > 0.0 for step in ws.macros[0].steps)
    assert any(step.delay_sec > 0.0 for step in ws.macros[1].steps)


def test_validation_detects_missing_refs_cycles_bounds_and_conflicts() -> None:
    """Verify hard errors and non-fatal conflict warnings across studio validation rules."""
    comp = StudioComponentSpec(
        id="rw",
        name="RW",
        subsystem="ADCS",
        apid=201,
        idle_watts=2.0,
        commands=(
            CommandSpec(
                id="spin",
                name="Spin",
                parameters=(
                    CommandParameterSpec(name="rpm", param_type="float", min_val=-6000.0, max_val=6000.0, default=0.0),
                    CommandParameterSpec(name="mode", param_type="enum", enum_values=("a", "b"), default="a"),
                ),
                power_effect=CommandPowerEffect(base_watts=5.0),
                pointing_effect=CommandPointingEffect(pointing="sun", boresight="panel"),
            ),
        ),
    )
    ws = StudioWorkspace(
        components=(comp,),
        macros=(
            MacroSpec(
                id="m_a",
                name="A",
                steps=(
                    MacroStepSpec(step_id="s1", kind="macro", sub_macro_id="m_b"),
                    MacroStepSpec(step_id="s2", kind="command", component_id="gone", command_id="x"),
                    MacroStepSpec(step_id="s3", kind="command", component_id="rw", command_id="missing_cmd"),
                    MacroStepSpec(step_id="s4", kind="macro", sub_macro_id="missing_macro"),
                    MacroStepSpec(
                        step_id="s5",
                        kind="command",
                        component_id="rw",
                        command_id="spin",
                        args={"rpm": 9000.0, "mode": "bad"},
                    ),
                ),
            ),
            MacroSpec(
                id="m_b",
                name="B",
                steps=(MacroStepSpec(step_id="sb1", kind="macro", sub_macro_id="m_a"),),
            ),
        ),
    )
    codes = {item.code for item in validate_studio_workspace(ws)}
    assert {"CIRCULAR_MACRO", "MISSING_COMPONENT", "MISSING_COMMAND", "MISSING_SUB_MACRO"} <= codes
    assert {"ARG_OUT_OF_RANGE", "INVALID_ENUM"} <= codes

    # Simultaneous target conflict warning across two distinct placements
    ws_conflict = StudioWorkspace(
        components=(comp,),
        macros=(
            MacroSpec(
                id="m1",
                name="One",
                steps=(MacroStepSpec(step_id="s1", component_id="rw", command_id="spin", args={"rpm": 100.0}),),
            ),
        ),
        placements=(
            TimelinePlacementSpec(placement_id="p1", macro_id="m1", orbit=1, start_sec=120.0),
            TimelinePlacementSpec(placement_id="p2", macro_id="m1", orbit=1, start_sec=120.0),
        ),
    )
    issues = validate_studio_workspace(ws_conflict, orbit=OrbitSpec(altitude_km=500.0, num_orbits=1.0))
    assert not [item for item in issues if item.severity == "error"]
    assert any(item.code == "SIMULTANEOUS_TARGET_CONFLICT" and item.severity == "warning" for item in issues)


def test_compile_hybrid_latching_linear_scaling_and_empty_pool(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify latching vs bounded auto-revert, linear wattage scaling, +0s steps, and empty pool fallback."""
    base_scen = load_preset("basic")
    ws = build_studio_workspace(spacecraft_cfg, base_scen)
    macro = MacroSpec(
        id="macro_test",
        name="WheelBurst",
        steps=(
            MacroStepSpec("st1", 0.0, "command", "reaction_wheels", "set_wheel_speed", {"rpm": 3000.0}),
            MacroStepSpec("st2", 0.0, "command", "camera", "capture_imagery", {"duration_sec": 120.0}),
        ),
    )
    ws_mod = dataclasses.replace(
        ws,
        macros=(*ws.macros, macro),
        placements=(TimelinePlacementSpec(placement_id="p1", macro_id="macro_test", orbit=1, start_sec=60.0),),
    )
    sc_out, scen_out, _ = compile_studio_workspace(ws_mod, spacecraft_cfg, base_scen)
    assert len(scen_out.events) == 2
    ev0, ev1 = scen_out.events
    assert math.isclose(ev0.duration_sec, 120.0)
    rw_comp = sc_out.components["reaction_wheels"]
    cam_comp = sc_out.components["camera"]
    assert math.isclose(rw_comp.power_for_mode(ev0.component_modes["reaction_wheels"]), 21.0)
    assert math.isclose(cam_comp.power_for_mode(ev0.component_modes["camera"]), 60.0)
    assert "camera" not in ev1.component_modes
    assert math.isclose(rw_comp.power_for_mode(ev1.component_modes["reaction_wheels"]), 21.0)

    sc_empty, scen_empty, _ = compile_studio_workspace(
        StudioWorkspace(components=(), macros=(), placements=()),
        spacecraft_cfg,
        base_scen,
    )
    assert "_bus_idle" in sc_empty.components
    assert scen_empty.events == []

    with pytest.raises(StudioValidationError):
        compile_studio_workspace(
            dataclasses.replace(
                ws,
                placements=(TimelinePlacementSpec("bad", "missing_macro", orbit=1, start_sec=0.0),),
            ),
            spacecraft_cfg,
            base_scen,
        )


def test_overlapping_macros_freeze_midpoint_ground_target(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify slicing a ground_target pass by another subsystem macro keeps identical midpoint lon/lat."""
    base_scen = load_preset("basic")
    ws = build_studio_workspace(spacecraft_cfg, base_scen)
    m_track = MacroSpec(
        id="m_track",
        name="TrackPass",
        steps=(
            MacroStepSpec(
                "t1",
                component_id="reaction_wheels",
                command_id="track_ground_target",
                args={"boresight": "camera", "duration_sec": 600.0, "use_custom_coords": False},
            ),
        ),
    )
    m_radio = MacroSpec(
        id="m_radio",
        name="CommsPulse",
        steps=(
            MacroStepSpec("r1", component_id="radio", command_id="transmit_downlink", args={"duration_sec": 120.0}),
        ),
    )
    ws_overlap = dataclasses.replace(
        ws,
        macros=(*ws.macros, m_track, m_radio),
        placements=(
            TimelinePlacementSpec(placement_id="p_track", macro_id="m_track", orbit=1, start_sec=300.0),
            TimelinePlacementSpec(placement_id="p_radio", macro_id="m_radio", orbit=1, start_sec=500.0),
        ),
    )
    _, scen_out, _ = compile_studio_workspace(ws_overlap, spacecraft_cfg, base_scen)
    assert len(scen_out.events) == 3
    lons = [ev.target_lon_deg for ev in scen_out.events]
    lats = [ev.target_lat_deg for ev in scen_out.events]
    assert all(lon is not None for lon in lons)
    assert math.isclose(lons[0], lons[1]) and math.isclose(lons[1], lons[2])  # type: ignore[arg-type]
    assert math.isclose(lats[0], lats[1]) and math.isclose(lats[1], lats[2])
    assert scen_out.events[1].activity == "TrackPass + CommsPulse"


def test_mixed_repeat_and_cross_orbit_absolute_placement(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify 'all' resets per orbit while an 'absolute' command on another channel persists across orbits."""
    base_scen = dataclasses.replace(
        load_preset("basic"),
        orbit=dataclasses.replace(load_preset("basic").orbit, num_orbits=2.0),
    )
    ws = build_studio_workspace(spacecraft_cfg, base_scen)
    m_cam = MacroSpec(
        id="m_cam",
        name="LatchCam",
        steps=(MacroStepSpec("s1", component_id="camera", command_id="set_mode", args={"mode": "low"}),),
    )
    m_radio = MacroSpec(
        id="m_radio",
        name="LatchRadio",
        steps=(MacroStepSpec("s2", component_id="radio", command_id="set_mode", args={"mode": "high"}),),
    )
    ws_mixed = dataclasses.replace(
        ws,
        macros=(*ws.macros, m_cam, m_radio),
        placements=(
            TimelinePlacementSpec(placement_id="p_cam", macro_id="m_cam", orbit="all", start_sec=600.0),
            TimelinePlacementSpec(placement_id="p_rad", macro_id="m_radio", orbit="absolute", start_sec=300.0),
        ),
    )
    _, scen_out, _ = compile_studio_workspace(ws_mixed, spacecraft_cfg, base_scen)
    # Radio must stay continuously latched at every slice from t=300s to end of orbit 2
    assert math.isclose(scen_out.events[0].start_sec, 300.0)
    assert all("radio" in ev.component_modes for ev in scen_out.events)
    # Camera must drop off during the start of orbit 2 before re-firing at P + 600s
    orbit2_gap = [ev for ev in scen_out.events if "camera" not in ev.component_modes and ev.start_sec > 5000.0]
    assert len(orbit2_gap) == 1


@pytest.mark.parametrize("preset_name", ["basic", "easy", "on_the_edge", "too_much"])
def test_preset_round_trip_matches_baseline_basilisk_physics(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
    preset_name: str,
) -> None:
    """Verify every starter preset round-trips through StudioWorkspace with zero physics drift."""
    scen = load_preset(preset_name)
    base_res = run_simulation(spacecraft_cfg, scen)

    ws = build_studio_workspace(spacecraft_cfg, scen)
    sc_compiled, scen_compiled, issues = compile_studio_workspace(ws, spacecraft_cfg, scen)
    assert not [i for i in issues if i.severity == "error"]
    studio_res = run_simulation(sc_compiled, scen_compiled)

    assert studio_res.summary.healthy == base_res.summary.healthy
    assert abs(studio_res.summary.min_soc_pct - base_res.summary.min_soc_pct) < 1e-6
    assert abs(studio_res.summary.final_soc_pct - base_res.summary.final_soc_pct) < 1e-6
    assert abs(studio_res.summary.total_energy_generated_wh - base_res.summary.total_energy_generated_wh) < 1e-6
    assert abs(studio_res.summary.total_energy_consumed_wh - base_res.summary.total_energy_consumed_wh) < 1e-6


def test_exporters_reloadable_yaml_lighting_bands_and_dynamic_color(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
    tmp_path: Path,
) -> None:
    """Verify JSON/.seq/reloadable YAML exporters, sunlit/eclipse bands, and deterministic dynamic colors."""
    scen = load_preset("easy")
    ws = build_studio_workspace(spacecraft_cfg, scen)
    sc_out, scen_out, _ = compile_studio_workspace(ws, spacecraft_cfg, scen)

    assert StudioWorkspace.from_dict(json.loads(export_studio_json(ws))) == ws

    seq_txt = export_flight_seq(ws, 5676.0, scen.orbit.num_orbits)
    assert "## RTS MACROS" in seq_txt and "## ATS TIMELINE" in seq_txt and "APID" in seq_txt

    yaml_data = yaml.safe_load(export_basanova_yaml(sc_out, scen_out))
    sc_path = tmp_path / "exported_sc.yaml"
    scen_path = tmp_path / "exported_scen.yaml"
    sc_path.write_text(yaml.safe_dump(yaml_data["spacecraft"]), encoding="utf-8")
    scen_path.write_text(yaml.safe_dump(yaml_data["scenario"]), encoding="utf-8")
    reloaded_sc = load_spacecraft(sc_path)
    reloaded_scen = load_scenario(scen_path)
    reloaded_scen.validate_against(reloaded_sc)

    assert len(compute_orbit_lighting_bands(scen.orbit)["eclipseBands"]) >= 1
    assert activity_color("CustomMacroA + CustomMacroB") == activity_color("CustomMacroA + CustomMacroB")
    assert activity_color("imaging") == "#2563eb"


def test_high_orbit_periodic_folding_and_analytical_lighting_bands(
    spacecraft_cfg: SpacecraftConfig,
    load_preset: Callable[[str], ScenarioConfig],
) -> None:
    """Verify repeating multi-orbit schedules fold to orbit='all' and eclipse bands are analytical."""
    edge = load_preset("on_the_edge")
    ws = build_studio_workspace(spacecraft_cfg, edge)

    orb_250 = dataclasses.replace(edge.orbit, num_orbits=250.0, time_step_sec=30.0)
    _, scen_250, issues_250 = compile_studio_workspace(ws, spacecraft_cfg, edge, orbit=orb_250)
    assert not [item for item in issues_250 if item.severity == "error"]
    assert 0 < len(scen_250.events) < 50
    assert all(ev.orbit == "all" for ev in scen_250.events)

    edge_3 = dataclasses.replace(edge, orbit=dataclasses.replace(edge.orbit, num_orbits=3.0))
    base_3 = run_simulation(spacecraft_cfg, edge_3)
    sc_3, scen_3, _ = compile_studio_workspace(ws, spacecraft_cfg, edge_3, orbit=edge_3.orbit)
    assert all(ev.orbit == "all" for ev in scen_3.events)
    folded_3 = run_simulation(sc_3, scen_3)
    assert abs(folded_3.summary.min_soc_pct - base_3.summary.min_soc_pct) < 1e-6
    assert abs(folded_3.summary.final_soc_pct - base_3.summary.final_soc_pct) < 1e-6

    sso = OrbitSpec(altitude_km=500.0, inclination_deg=97.4, raan_deg=90.0, num_orbits=3.0)
    assert not compute_orbit_lighting_bands(sso)["eclipseBands"]
    assert len(compute_orbit_lighting_bands(OrbitSpec(altitude_km=500.0, num_orbits=3.0))["eclipseBands"]) == 3

    eq_mid = OrbitSpec(
        altitude_km=500.0,
        inclination_deg=0.0,
        raan_deg=0.0,
        num_orbits=2.0,
        start_at="custom",
        initial_true_anomaly_deg=180.0,
    )
    mid_bands = compute_orbit_lighting_bands(eq_mid)["eclipseBands"]
    assert mid_bands[0][0] == 0.0
    assert len(mid_bands) == 3
