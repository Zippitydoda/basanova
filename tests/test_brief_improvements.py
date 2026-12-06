"""Tests for the brief-driven improvements: saturation power-positive check, dead state/halt, auto-slew, and capacity sweep."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from spacecraft_power.capacity import run_pass_capacity_sweep
from spacecraft_power.cli import main as cli_main
from spacecraft_power.models import ScheduledEvent, load_scenario, load_spacecraft
from spacecraft_power.simulation import find_missing_slew_warnings, run_simulation
from spacecraft_power.visualizer import (
    build_3d_orbit_visualizer,
    build_realtime_visualizer_html,
)

ROOT = Path(__file__).resolve().parent.parent
SPACECRAFT_YAML = ROOT / "configs" / "spacecraft.yaml"
SCENARIOS_DIR = ROOT / "configs" / "scenarios"


def test_power_positive_starting_at_100_pct_soc():
    sc = load_spacecraft(SPACECRAFT_YAML)
    easy = load_scenario(SCENARIOS_DIR / "easy.yaml")

    res_1orb = run_simulation(sc, easy, initial_soc_pct=100.0, num_orbits=1.0)
    assert res_1orb.summary.healthy is True
    assert res_1orb.summary.power_positive is True

    res_5orb = run_simulation(sc, easy, initial_soc_pct=100.0, num_orbits=5.0)
    assert res_5orb.summary.healthy is True
    assert res_5orb.summary.power_positive is True

    too_much = load_scenario(SCENARIOS_DIR / "too_much.yaml")
    res_deficit = run_simulation(sc, too_much, initial_soc_pct=100.0, num_orbits=3.0)
    assert res_deficit.summary.power_positive is False


def test_dead_visual_state_and_halt_on_breach():
    sc = load_spacecraft(SPACECRAFT_YAML)
    too_much = load_scenario(SCENARIOS_DIR / "too_much.yaml")

    res_continue = run_simulation(sc, too_much, halt_on_breach=False)
    assert res_continue.summary.first_breach_time_min is not None
    breach_t = res_continue.summary.first_breach_time_min

    pre_idx = int(np.where(res_continue.time_min < breach_t - 5.0)[0][0])
    post_idx = int(np.where(res_continue.time_min > breach_t + 5.0)[0][0])

    fig_pre = build_3d_orbit_visualizer(res_continue, step_idx=pre_idx, animate=False)
    assert "DEAD (LOW BATTERY)" not in fig_pre.data[-3].text[0]

    fig_post = build_3d_orbit_visualizer(res_continue, step_idx=post_idx, animate=False)
    assert "DEAD (LOW BATTERY)" in fig_post.data[-3].text[0]
    assert "DEAD" in fig_post.layout.annotations[0].text

    html_doc = build_realtime_visualizer_html(res_continue, include_plotlyjs=False)
    assert '"dead":1' in html_doc

    # With halt_on_breach=True, loads drop to 0 W and SoC flatlines once breached
    res_halt = run_simulation(sc, too_much, halt_on_breach=True)
    assert res_halt.summary.limit_broken is True
    assert res_halt.summary.first_breach_time_min is not None
    post_halt_mask = res_halt.time_min > res_halt.summary.first_breach_time_min + 1.0
    assert np.any(post_halt_mask)
    assert np.allclose(res_halt.total_load_w[post_halt_mask], 0.0, atol=1e-6)
    assert np.allclose(res_halt.solar_power_w[post_halt_mask], 0.0, atol=1e-6)
    post_socs = res_halt.battery_soc_pct[post_halt_mask]
    assert float(np.max(post_socs) - np.min(post_socs)) < 0.25


def test_auto_slew_insertion_and_missing_slew_warnings():
    sc = load_spacecraft(SPACECRAFT_YAML)
    for preset in ("easy.yaml", "on_the_edge.yaml", "too_much.yaml"):
        assert find_missing_slew_warnings(sc, load_scenario(SCENARIOS_DIR / preset)) == []

    basic = load_scenario(SCENARIOS_DIR / "basic.yaml")
    no_slew_scen = dataclasses.replace(
        basic,
        events=[
            ScheduledEvent(
                activity="imaging",
                start_sec=600.0,
                duration_sec=300.0,
                orbit=1,
                label="Unslewed Imaging",
            )
        ],
    )
    warnings = find_missing_slew_warnings(sc, no_slew_scen)
    assert len(warnings) == 2

    auto_scen = dataclasses.replace(no_slew_scen, auto_slew=True, auto_slew_duration_sec=60.0)
    assert find_missing_slew_warnings(sc, auto_scen) == []

    res_auto = run_simulation(sc, auto_scen)
    slew_events = [ev for ev in res_auto.resolved_events if ev.pointing == "slew"]
    assert len(slew_events) == 2
    assert "slew_slow" in res_auto.activity_series


def test_pass_capacity_sweep_and_cli():
    sc = load_spacecraft(SPACECRAFT_YAML)
    sweep = run_pass_capacity_sweep(sc, altitude_km=500.0, num_orbits=2.0, max_passes=5)

    assert sweep.quiet_orbit_recovers is True
    assert sweep.max_sustainable_passes == 4
    assert any(not pt.power_positive for pt in sweep.points)

    sweep_edge = run_pass_capacity_sweep(
        sc,
        altitude_km=500.0,
        solar_mode="zero_off_sun",
        initial_soc_pct=45.0,
        num_orbits=2.0,
        max_passes=5,
    )
    assert sweep_edge.quiet_orbit_recovers is True
    assert sweep_edge.first_failing_passes is not None
    assert sweep_edge.first_failing_passes > sweep_edge.max_sustainable_passes

    rc = cli_main(
        [
            "--spacecraft",
            str(SPACECRAFT_YAML),
            "--capacity-sweep",
            "--max-passes",
            "4",
            "--orbits",
            "2",
        ]
    )
    assert rc == 0
