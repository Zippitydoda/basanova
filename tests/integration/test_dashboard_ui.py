"""End-to-end Streamlit UI, interactive workflow, and AST architecture/accessibility guard tests."""
# pylint: disable=too-many-lines

from __future__ import annotations

import ast
from pathlib import Path
import shutil

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from basanova.dashboard import (
    ANALYSIS_CAPACITY,
    ANALYSIS_COMPARE,
    ANALYSIS_VERIFY,
    VISUAL_TELEMETRY,
)
from basanova.dashboard.state import (
    cached_load_scenario,
    cached_load_spacecraft,
    cached_realtime_viz_html,
    cached_run_simulation,
    detect_orbit_type,
    discover_presets,
)
from basanova.dashboard_helpers import (
    BusOverrides,
    apply_bus_overrides,
    config_cache_key,
    dataframe_to_events,
    spacecraft_to_yaml,
)
from basanova.paths import default_spacecraft_path
from basanova.telemetry_utils import AUTO_COLOR_LABEL


def _metric_value_by_label(at: AppTest, label: str) -> str:
    """Return the rendered string value of the first st.metric matching ``label``."""
    for metric in at.metric:
        if metric.label == label:
            return str(metric.value)
    raise AssertionError(f"Metric with label {label!r} not found in {[m.label for m in at.metric]}")


def _parse_wh_metric(metric_text: str) -> float:
    """Parse a rendered Wh metric string (e.g. '596.3 Wh') into a float."""
    return float(metric_text.replace("Wh", "").strip())


def _click_button_by_label(at: AppTest, label: str) -> None:
    """Click the first rendered button whose visible label matches ``label`` and rerun."""
    for button in at.button:
        if button.label == label:
            button.click().run()
            return
    raise AssertionError(f"Button with label {label!r} not found in {[b.label for b in at.button]}")


def _audit_ast_call(py_path: Path, node: ast.Call, counts: dict[str, int]) -> None:
    """Validate Streamlit widget kwargs and increment architecture counters for one AST Call."""
    kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
    assert "unsafe_allow_html" not in kw_names, f"unsafe_allow_html used in {py_path.name}:{node.lineno}"
    assert "use_container_width" not in kw_names, f"use_container_width used in {py_path.name}:{node.lineno}"

    if not isinstance(node.func, ast.Attribute):
        return
    attr = node.func.attr
    if attr in {"html", "iframe"} and isinstance(node.func.value, ast.Attribute):
        assert node.func.value.attr != "v1", f"Deprecated components.v1 used in {py_path.name}"
    if attr == "iframe":
        counts["iframe"] += 1
    if attr == "expander":
        on_change_kw = next((kw for kw in node.keywords if kw.arg == "on_change"), None)
        if on_change_kw and isinstance(on_change_kw.value, ast.Constant) and on_change_kw.value.value == "rerun":
            counts["lazy_expander"] += 1
    if attr in {"plotly_chart", "dataframe", "data_editor", "iframe"}:
        counts["alt"] += 1
        assert "alt" in kw_names, f"Missing alt= on st.{attr} in {py_path.name}:{node.lineno}"
    if attr in {"selectbox", "multiselect"}:
        counts["select"] += 1
        filter_kw = next((kw for kw in node.keywords if kw.arg == "filter_mode"), None)
        assert (
            filter_kw is not None
            and isinstance(filter_kw.value, ast.Constant)
            and filter_kw.value.value is None
        ), f"Expected filter_mode=None on {attr} in {py_path.name}:{node.lineno}"


def test_modern_streamlit_architecture_and_accessibility_guards(project_root: Path) -> None:
    """AST-verify every dashboard chart/table/iframe supplies alt=, uses dynamic tabs, and avoids deprecated APIs."""
    source_files = [
        project_root / "app.py",
        *sorted((project_root / "src" / "basanova" / "dashboard").rglob("*.py")),
    ]
    counts = {"iframe": 0, "fragment": 0, "lazy_expander": 0, "alt": 0, "select": 0}

    for py_path in source_files:
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and any(
                isinstance(dec, ast.Attribute) and dec.attr == "fragment" for dec in node.decorator_list
            ):
                counts["fragment"] += 1
            elif isinstance(node, ast.Call):
                _audit_ast_call(py_path, node, counts)

    assert counts["iframe"] >= 1, "Expected isolated st.iframe usage in dashboard"
    assert counts["fragment"] >= 1, "Expected @st.fragment isolation in dashboard"
    assert counts["lazy_expander"] >= 1, "Expected st.expander(..., on_change='rerun') lazy expanders in dashboard"
    assert counts["alt"] >= 6
    assert counts["select"] >= 3


def test_streamlit_app_renders_and_compares_runs(project_root: Path) -> None:
    """Verify initial HEALTHY render, duplicate-label pinning, clearing, and empty info banner."""
    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception
    assert _metric_value_by_label(at, "Mission verdict") == "HEALTHY"
    assert len(at.success) >= 1

    # Pin the same run twice to confirm duplicate label disambiguation ("... (2)")
    at.button(key="save_run_btn").click().run()
    assert not at.exception
    assert len(at.session_state["pinned_runs"]) == 1
    at.button(key="save_run_btn").click().run()
    assert not at.exception
    assert len(at.session_state["pinned_runs"]) == 2
    assert at.session_state["pinned_runs"][1][0].endswith("(2)")

    # Open Analysis & verification drawer -> Compare runs and exercise Clear -> empty info banner
    at.session_state["analysis_verify_exp"] = True
    at.session_state["analysis_view"] = ANALYSIS_COMPARE
    at.run()
    assert not at.exception

    at.button(key="clear_pinned_runs_btn").click().run()
    assert not at.exception
    assert len(at.session_state["pinned_runs"]) == 0
    assert any("Save run to comparison" in info.value for info in at.info)


def test_slider_reactivity_and_sidebar_callbacks(project_root: Path) -> None:
    """Verify Canvas HTML cache helper, live slider-to-KPI reactivity, and sidebar preset/orbit callbacks.

    Confirms changing max_solar_w actually changes simulated Solar generated (Wh) rather than only checking
    that Streamlit stored the slider value in session_state.
    """
    base_sc = cached_load_spacecraft(str(default_spacecraft_path()))
    presets = discover_presets()
    first_key = next(iter(presets))
    scen = cached_load_scenario(str(presets[first_key]))
    res = cached_run_simulation(base_sc, scen)

    viz_html = cached_realtime_viz_html(res, config_cache_key(base_sc, scen))
    assert "canvas3d" in viz_html
    assert "requestAnimationFrame" in viz_html

    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=35)
    at.run()
    assert not at.exception
    baseline_solar_wh = _parse_wh_metric(_metric_value_by_label(at, "Solar generated"))

    # Increasing max_solar_w from 200 W to 300 W must strictly increase Solar generated (Wh)
    at.slider(key="max_solar_w").set_value(300.0).run()
    assert not at.exception
    assert at.session_state["max_solar_w"] == 300.0
    boosted_solar_wh = _parse_wh_metric(_metric_value_by_label(at, "Solar generated"))
    assert boosted_solar_wh > baseline_solar_wh * 1.35

    # Updating battery_wh slider persists in session_state and simulates cleanly
    at.slider(key="battery_wh").set_value(750.0).run()
    assert not at.exception
    assert at.session_state["battery_wh"] == 750.0

    # Exercise sidebar callbacks: switch preset to 'too_much' (DEAD verdict), Quiet orbit (HEALTHY), Reset, Orbit plane
    at.selectbox(key="preset_selector").select("too_much").run()
    assert not at.exception
    assert _metric_value_by_label(at, "Mission verdict") == "DEAD"
    assert len(at.error) >= 1

    at.button(key="quiet_orbit_btn").click().run()
    assert not at.exception
    assert len(at.session_state["events_df"]) == 0
    assert _metric_value_by_label(at, "Mission verdict") == "HEALTHY"

    at.button(key="reset_preset_btn").click().run()
    assert not at.exception
    assert len(at.session_state["events_df"]) > 0

    at.selectbox(key="orbit_type").select("sso_dawn_dusk").run()
    assert not at.exception
    assert at.session_state["inclination_deg"] == 97.4
    assert at.session_state["raan_deg"] == 90.0

    # Moving either Inclination or RAAN away from a preset switches orbit_type to 'custom'
    at.slider(key="inclination_deg").set_value(63.5).run()
    assert not at.exception
    assert at.session_state["orbit_type"] == "custom"

    at.selectbox(key="orbit_type").select("iss").run()
    assert not at.exception
    assert at.session_state["inclination_deg"] == 51.6
    assert at.session_state["raan_deg"] == 0.0

    at.slider(key="raan_deg").set_value(45.0).run()
    assert not at.exception
    assert at.session_state["orbit_type"] == "custom"


def test_vertical_sections_and_analysis_drawer_interactions(project_root: Path) -> None:
    """Verify vertical Telemetry/Schedule sections and the collapsible Analysis & verification drawer."""
    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=40)
    at.run()
    assert not at.exception

    # 1. Telemetry section: switch workspace to Telemetry & power and verify Plotly telemetry chart renders
    at.session_state["active_visual_view"] = VISUAL_TELEMETRY
    at.run()
    assert not at.exception
    assert len(at.get("plotly_chart")) >= 1

    # 2. Mission schedule section: submit the schedule edit form cleanly on the main page
    _click_button_by_label(at, "Apply schedule edits")
    assert not at.exception

    # 3. Open Analysis & verification -> Capacity sweep: run sweep and confirm pass-timing inputs take effect
    at.session_state["analysis_verify_exp"] = True
    at.session_state["analysis_view"] = ANALYSIS_CAPACITY
    at.run()
    assert not at.exception
    at.number_input(key="cap_max_passes").set_value(2)
    _click_button_by_label(at, "Run pass capacity sweep")
    assert not at.exception
    assert "capacity_sweep_result" in at.session_state
    base_margin = at.session_state["capacity_sweep_result"].points[1].margin_wh_per_orbit
    assert len(at.dataframe) >= 1
    assert any(m.label == "1. Quiet orbit recovers?" for m in at.metric)

    at.number_input(key="cap_imaging_min").set_value(12.0)
    at.number_input(key="cap_max_passes").set_value(4)
    _click_button_by_label(at, "Run pass capacity sweep")
    assert not at.exception
    longer_margin = at.session_state["capacity_sweep_result"].points[1].margin_wh_per_orbit
    assert longer_margin < base_margin - 2.0
    assert any(
        "Orbital period limit" in (getattr(i.proto, "title", "") or i.value) or "Stopped at" in i.value
        for i in at.info
    )

    # 4. Analysis & verification -> Hand-calc verification: verify PASS banner and 4-row table
    at.session_state["analysis_view"] = ANALYSIS_VERIFY
    at.run()
    assert not at.exception
    assert any("Final SoC agrees" in s.value for s in at.success)
    assert len(at.dataframe) >= 1


def test_orbit_type_detection_and_invalid_schedule_error_boundary(project_root: Path) -> None:
    """Verify all orbit_type presets, bad schedule st.error handling, and one-click Revert recovery."""
    assert detect_orbit_type(0.0, 0.0) == "equatorial"
    assert detect_orbit_type(51.6, 0.0) == "iss"
    assert detect_orbit_type(90.0, 0.0) == "polar_noon"
    assert detect_orbit_type(97.4, 90.0) == "sso_dawn_dusk"
    assert detect_orbit_type(63.4, 45.0) == "custom"

    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=35)
    at.run()
    assert not at.exception

    bad_df = at.session_state["events_df"].copy()
    bad_df.loc[0, "orbit"] = "1, bad"
    at.session_state["events_df"] = bad_df
    at.run()
    assert not at.exception
    assert any(
        "Configuration error" in (getattr(err.proto, "title", "") or err.value)
        for err in at.error
    )

    # Clicking "Revert schedule to preset" must clear the error boundary and recover cleanly
    at.button(key="revert_schedule_btn").click().run()
    assert not at.exception
    assert not at.error
    assert _metric_value_by_label(at, "Mission verdict") == "HEALTHY"


def test_custom_out_of_range_scenario_expands_slider_bounds(
    project_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify loading a YAML outside default slider ranges expands bounds and resets on starter presets."""
    cfg_dir = tmp_path / "configs"
    scen_dir = cfg_dir / "scenarios"
    scen_dir.mkdir(parents=True)
    shutil.copy2(project_root / "configs" / "spacecraft.yaml", cfg_dir / "spacecraft.yaml")
    shutil.copy2(project_root / "configs" / "scenarios" / "easy.yaml", scen_dir / "easy.yaml")
    (scen_dir / "custom_extreme.yaml").write_text(
        "\n".join(
            [
                "name: Custom Extreme Orbit",
                "orbit:",
                "  altitude_km: 35786.0",
                "  inclination_deg: 140.0",
                "  raan_deg: 270.0",
                "  num_orbits: 15.0",
                "  start_at: dawn",
                "  time_step_sec: 600.0",
                "initial_soc_pct: 2.0",
                "events: []",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("BASANOVA_CONFIG_DIR", str(cfg_dir))

    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=35)
    at.run()
    assert not at.exception

    at.selectbox(key="preset_selector").select("custom_extreme").run()
    assert not at.exception
    assert at.session_state["raan_deg"] == 270.0
    assert at.session_state["inclination_deg"] == 140.0
    assert at.session_state["altitude_km"] == 35786.0
    assert at.session_state["num_orbits"] == 15.0
    assert at.slider(key="altitude_km").max == 35786.0

    at.selectbox(key="preset_selector").select("easy").run()
    assert not at.exception
    assert at.slider(key="altitude_km").max == 2000.0


def test_dashboard_catches_runtime_and_malformed_preset_errors(
    project_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify runtime simulation failures and malformed YAML presets render clean st.error banners."""
    import basanova.dashboard.layout as dash_layout  # pylint: disable=import-outside-toplevel

    def _boom(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("Basilisk integrator failure")

    monkeypatch.setattr(dash_layout, "cached_run_simulation", _boom)
    at_rt = AppTest.from_file(str(project_root / "app.py"), default_timeout=35)
    at_rt.run()
    assert not at_rt.exception
    assert any(
        "Simulation runtime error" in (getattr(err.proto, "title", "") or err.value)
        for err in at_rt.error
    )
    assert any(btn.key == "error_reset_preset_btn" for btn in at_rt.button)
    monkeypatch.undo()

    cfg_dir = tmp_path / "configs_bad_preset"
    scen_dir = cfg_dir / "scenarios"
    scen_dir.mkdir(parents=True)
    shutil.copy2(project_root / "configs" / "spacecraft.yaml", cfg_dir / "spacecraft.yaml")
    shutil.copy2(project_root / "configs" / "scenarios" / "easy.yaml", scen_dir / "easy.yaml")
    (scen_dir / "z_broken.yaml").write_text("name: Broken\norbit: [not, valid\n", encoding="utf-8")
    monkeypatch.setenv("BASANOVA_CONFIG_DIR", str(cfg_dir))

    at_bad = AppTest.from_file(str(project_root / "app.py"), default_timeout=35)
    at_bad.run()
    assert not at_bad.exception
    at_bad.selectbox(key="preset_selector").select("z_broken").run()
    assert not at_bad.exception
    assert any(
        "Scenario file error" in (getattr(err.proto, "title", "") or err.value)
        for err in at_bad.error
    )
    assert at_bad.session_state["active_preset"] == "easy"
    assert _metric_value_by_label(at_bad, "Mission verdict") == "HEALTHY"


def _add_lidar_component(at: AppTest) -> None:
    """Append a custom lidar_payload component (off=0W default, active=55W) via Section 3."""
    comp_df = at.session_state["comp_df"].copy()
    lidar_rows = pd.DataFrame(
        [
            {
                "component": "lidar_payload",
                "mode": "off",
                "watts": 0.0,
                "is_default": True,
                "is_eclipse": False,
                "notes": "Custom lidar",
                "_orig_component": "",
                "_orig_mode": "",
            },
            {
                "component": "lidar_payload",
                "mode": "active",
                "watts": 55.0,
                "is_default": False,
                "is_eclipse": False,
                "notes": "Custom lidar",
                "_orig_component": "",
                "_orig_mode": "",
            },
        ]
    )
    at.session_state["comp_df"] = pd.concat([comp_df, lidar_rows], ignore_index=True)
    _click_button_by_label(at, "Apply component edits")


def test_component_spec_section_order_and_crud(project_root: Path) -> None:
    """Verify 5-section order, download button, and component add/edit/rename/delete flows."""
    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=40)
    at.run()
    assert not at.exception

    subheaders = [str(sh.value) for sh in at.subheader]
    expected_sections = [
        "1. Solar array & battery sizing",
        "2. Orbit & geometry",
        "3. Spacecraft component spec",
        "4. Activity definitions",
        "5. Mission schedule",
    ]
    positions = [subheaders.index(title) for title in expected_sections]
    assert positions == sorted(positions)

    download_buttons = at.get("download_button")
    assert any(getattr(btn, "label", "") == "Download spacecraft.yaml" for btn in download_buttons)

    baseline_load_wh = _parse_wh_metric(_metric_value_by_label(at, "Total bus load"))

    # Add a new high-draw component and apply -> Total bus load must increase
    edited_df = at.session_state["comp_df"].copy()
    new_row = pd.DataFrame(
        [
            {
                "component": "lidar_payload",
                "mode": "active",
                "watts": 60.0,
                "is_default": True,
                "is_eclipse": False,
                "notes": "Custom laser altimeter",
                "_orig_component": "",
                "_orig_mode": "",
            }
        ]
    )
    at.session_state["comp_df"] = pd.concat([edited_df, new_row], ignore_index=True)
    _click_button_by_label(at, "Apply component edits")
    assert not at.exception
    assert not at.error
    assert "lidar_payload" in at.session_state["component_resolution"].components
    assert _parse_wh_metric(_metric_value_by_label(at, "Total bus load")) > baseline_load_wh + 50.0

    # Edit wattage and rename an existing component referenced by activities
    renamed_df = at.session_state["comp_df"].copy()
    renamed_df.loc[renamed_df["component"] == "lidar_payload", "watts"] = 40.0
    renamed_df.loc[renamed_df["component"] == "camera", "component"] = "imager"
    at.session_state["comp_df"] = renamed_df
    _click_button_by_label(at, "Apply component edits")
    assert not at.exception
    assert not at.error
    assert "imager" in at.session_state["component_resolution"].components
    assert "camera" not in at.session_state["component_resolution"].components

    # Delete an activity-referenced component mode -> warns via toast, still simulates cleanly
    deleted_df = at.session_state["comp_df"].copy()
    deleted_df = deleted_df[~((deleted_df["component"] == "radio") & (deleted_df["mode"] == "high"))]
    at.session_state["comp_df"] = deleted_df.reset_index(drop=True)
    _click_button_by_label(at, "Apply component edits")
    assert not at.exception
    assert not at.error
    assert len(at.toast) >= 1


def test_component_spec_validation_persistence_and_yaml_reset(project_root: Path) -> None:
    """Verify inline validation errors, persistence across preset switches/reset, and YAML reset."""
    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=40)
    at.run()
    assert not at.exception
    baseline_load_wh = _parse_wh_metric(_metric_value_by_label(at, "Total bus load"))

    _add_lidar_component(at)
    assert not at.exception
    valid_df = at.session_state["comp_df"].copy()

    # Duplicate row triggers inline st.error while keeping last valid spec active
    at.session_state["comp_df"] = pd.concat([valid_df, valid_df.iloc[[0]]], ignore_index=True)
    _click_button_by_label(at, "Apply component edits")
    assert not at.exception
    assert any(
        "Component specification error" in (getattr(err.proto, "title", "") or err.value)
        for err in at.error
    )
    assert "lidar_payload" in at.session_state["component_resolution"].components
    assert _metric_value_by_label(at, "Mission verdict") in {"HEALTHY", "DEAD"}

    # Fixing the table clears the error
    at.session_state["comp_df"] = valid_df
    _click_button_by_label(at, "Apply component edits")
    assert not at.exception
    assert "component_error" not in at.session_state

    # Component edits persist across scenario preset switch and sidebar "Reset preset"
    at.selectbox(key="preset_selector").select("too_much").run()
    assert not at.exception
    assert "lidar_payload" in at.session_state["component_resolution"].components
    assert "lidar_payload" in set(at.session_state["comp_df"]["component"])

    at.button(key="reset_preset_btn").click().run()
    assert not at.exception
    assert "lidar_payload" in at.session_state["component_resolution"].components

    # Switch back to easy and click Section 3 "Reset to YAML defaults"
    at.selectbox(key="preset_selector").select("easy").run()
    at.button(key="reset_components_btn").click().run()
    assert not at.exception
    assert at.session_state.get("component_resolution") is None
    assert "lidar_payload" not in set(at.session_state["comp_df"]["component"])
    assert abs(_parse_wh_metric(_metric_value_by_label(at, "Total bus load")) - baseline_load_wh) < 1.0


def test_activity_definitions_create_export_validation_and_persistence(project_root: Path) -> None:
    """Verify protected default activity, creating custom activities, YAML export, errors, and persistence."""
    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=45)
    at.run()
    assert not at.exception

    # Baseline default_activity ('charging') is protected from deletion
    at.selectbox(key="activity_selector").select("charging").run()
    assert at.button(key="delete_activity_btn").disabled is True

    _add_lidar_component(at)
    assert not at.exception

    # Create a new activity 'lidar_scan' via the Add activity dialog
    _click_button_by_label(at, "Add activity")
    at.text_input(key="add_act_name").set_value("lidar_scan")
    at.text_input(key="add_act_description").set_value("High-power lidar sweep")
    at.selectbox(key="add_act_pointing").select("nadir")
    at.selectbox(key="add_act_boresight").select("camera")
    at.selectbox(key="add_act_comp_mode_lidar_payload").select("active")
    at.button(key="add_act_submit_btn").click().run()
    assert not at.exception
    assert not at.error
    assert at.session_state["active_activities"]["lidar_scan"].component_modes == {
        "lidar_payload": "active"
    }

    # Exported spacecraft.yaml includes the new activity
    base_sc = cached_load_spacecraft(str(default_spacecraft_path()))
    exported_sc = apply_bus_overrides(
        base_sc,
        BusOverrides(
            components_override=at.session_state["component_resolution"].components,
            activities_override=at.session_state["active_activities"],
        ),
    )
    yaml_text = spacecraft_to_yaml(exported_sc)
    assert "lidar_scan:" in yaml_text
    assert "lidar_payload: active" in yaml_text

    # Duplicate activity name shows inline error inside dialog and preserves last valid state
    _click_button_by_label(at, "Add activity")
    at.text_input(key="add_act_name").set_value("lidar_scan")
    at.button(key="add_act_submit_btn").click().run()
    assert not at.exception
    assert any(
        "Cannot add activity" in (getattr(err.proto, "title", "") or err.value)
        for err in at.error
    )
    assert any(btn.key == "add_act_submit_btn" for btn in at.button)

    # Preset-switch and Reset preset persistence
    at.selectbox(key="preset_selector").select("too_much").run()
    assert "lidar_scan" in at.session_state["active_activities"]
    at.button(key="reset_preset_btn").click().run()
    assert "lidar_scan" in at.session_state["active_activities"]


def test_activity_definitions_rename_and_delete_schedule_sync(project_root: Path) -> None:
    """Verify activity rename updates schedule & default_activity, and delete strips scheduled rows."""
    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=45)
    at.run()
    assert not at.exception

    # Rename 'imaging' -> 'hi_res_imaging' updates Section 5 schedule rows
    assert "imaging" in set(at.session_state["events_df"]["activity"])
    at.selectbox(key="activity_selector").select("imaging").run()
    at.text_input(key="activity_name").set_value("hi_res_imaging")
    _click_button_by_label(at, "Save activity")
    assert not at.exception
    assert not at.error
    assert "hi_res_imaging" in at.session_state["active_activities"]
    assert "imaging" not in at.session_state["active_activities"]
    assert "hi_res_imaging" in set(at.session_state["events_df"]["activity"])
    assert "imaging" not in set(at.session_state["events_df"]["activity"])

    # Rename baseline default_activity ('charging' -> 'sun_charge') keeps simulation healthy and protected
    at.selectbox(key="activity_selector").select("charging").run()
    at.text_input(key="activity_name").set_value("sun_charge")
    _click_button_by_label(at, "Save activity")
    assert not at.exception
    assert not at.error
    assert "sun_charge" in at.session_state["active_activities"]
    assert at.button(key="delete_activity_btn").disabled is True
    assert _metric_value_by_label(at, "Mission verdict") == "HEALTHY"

    # Delete 'downlinking' strips referencing schedule rows and emits warning toast
    assert "downlinking" in set(at.session_state["events_df"]["activity"])
    at.selectbox(key="activity_selector").select("downlinking").run()
    assert at.button(key="delete_activity_btn").disabled is False
    at.button(key="delete_activity_btn").click().run()
    assert not at.exception
    assert "downlinking" not in at.session_state["active_activities"]
    assert "downlinking" not in set(at.session_state["events_df"]["activity"])
    assert len(at.toast) >= 1


def test_activity_definitions_cross_section_reset_reconciliation(project_root: Path) -> None:
    """Verify resetting Section 3 reconciles Section 4 activities, and resetting Section 4 reconciles Section 3."""
    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=45)
    at.run()
    assert not at.exception

    _add_lidar_component(at)
    _click_button_by_label(at, "Add activity")
    at.text_input(key="add_act_name").set_value("lidar_scan")
    at.selectbox(key="add_act_comp_mode_lidar_payload").select("active")
    at.button(key="add_act_submit_btn").click().run()
    assert not at.exception

    # Section 3 Reset to YAML defaults prunes lidar_payload from lidar_scan with toast
    at.button(key="reset_components_btn").click().run()
    assert not at.exception
    assert "lidar_scan" in at.session_state["active_activities"]
    assert at.session_state["active_activities"]["lidar_scan"].component_modes == {}
    assert len(at.toast) >= 1

    # Delete radio.high in Section 3, then Section 4 Reset activities reconciles with toast
    pruned_comp_df = at.session_state["comp_df"].copy()
    pruned_comp_df = pruned_comp_df[
        ~((pruned_comp_df["component"] == "radio") & (pruned_comp_df["mode"] == "high"))
    ].reset_index(drop=True)
    at.session_state["comp_df"] = pruned_comp_df
    _click_button_by_label(at, "Apply component edits")
    assert not at.exception

    at.button(key="reset_activities_btn").click().run()
    assert not at.exception
    assert not at.error
    assert "lidar_scan" not in at.session_state["active_activities"]
    assert "charging" in at.session_state["active_activities"]
    assert "radio" not in at.session_state["active_activities"]["downlinking"].component_modes
    assert len(at.toast) >= 1
    assert _metric_value_by_label(at, "Mission verdict") == "HEALTHY"


def test_add_component_button_placement_and_new_component_dialog(project_root: Path) -> None:
    """Verify Add component button placement, pending edit preservation, validation, and new component modal."""
    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=45)
    at.run()
    assert not at.exception

    # "Add component" button sits directly next to "Apply component edits" in Section 3's form
    button_labels = [b.label for b in at.button]
    assert "Apply component edits" in button_labels
    assert "Add component" in button_labels
    assert button_labels.index("Add component") == button_labels.index("Apply component edits") + 1

    # Invalid pending table edit blocks dialog and shows inline Section 3 error
    valid_comp_df = at.session_state["comp_df"].copy()
    at.session_state["comp_df"] = pd.concat([valid_comp_df, valid_comp_df.iloc[[0]]], ignore_index=True)
    _click_button_by_label(at, "Add component")
    assert not at.exception
    assert any(
        "Component specification error" in (getattr(err.proto, "title", "") or err.value)
        for err in at.error
    )
    assert not any(btn.key == "add_comp_submit_btn" for btn in at.button)

    # Valid pending table edit is preserved when clicking "Add component" and opening the modal
    edited_df = valid_comp_df.copy()
    edited_df.loc[(edited_df["component"] == "radio") & (edited_df["mode"] == "low"), "watts"] = 12.5
    at.session_state["comp_df"] = edited_df
    _click_button_by_label(at, "Add component")
    assert not at.exception
    assert not at.error
    assert at.session_state["component_resolution"].components["radio"].modes["low"] == 12.5
    assert any(btn.key == "add_comp_submit_btn" for btn in at.button)

    # Duplicate component name stays in dialog with inline error
    at.text_input(key="add_comp_name").set_value("camera")
    at.button(key="add_comp_submit_btn").click().run()
    assert not at.exception
    assert any(
        "Cannot add component" in (getattr(err.proto, "title", "") or err.value)
        for err in at.error
    )
    assert any(btn.key == "add_comp_submit_btn" for btn in at.button)

    # Add a brand-new component via the dialog
    at.text_input(key="add_comp_name").set_value("star_tracker_2")
    at.text_input(key="add_comp_notes").set_value("Redundant attitude sensor")
    at.button(key="add_comp_submit_btn").click().run()
    assert not at.exception
    assert not at.error
    assert not any(btn.key == "add_comp_submit_btn" for btn in at.button)
    star_tracker = at.session_state["component_resolution"].components["star_tracker_2"]
    assert star_tracker.modes == {"off": 0.0, "active": 25.0}
    assert star_tracker.default_mode == "off"
    assert star_tracker.eclipse_mode is None
    assert star_tracker.notes == "Redundant attitude sensor"


def test_add_component_dialog_add_mode_to_existing(project_root: Path) -> None:
    """Verify Add mode to existing flow in the modal, including duplicate error and default/eclipse flags."""
    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=45)
    at.run()
    assert not at.exception

    _click_button_by_label(at, "Add component")
    assert not at.exception
    at.segmented_control(key="add_comp_action").select("Add mode to existing").run()
    assert not at.exception

    # Duplicate mode name stays in dialog with inline error
    at.selectbox(key="add_mode_component").select("camera")
    at.text_input(key="add_mode_name").set_value("high")
    at.button(key="add_comp_submit_btn").click().run()
    assert not at.exception
    assert any(
        "Cannot add component" in (getattr(err.proto, "title", "") or err.value)
        for err in at.error
    )
    assert any(btn.key == "add_comp_submit_btn" for btn in at.button)

    # Add valid new mode with default and eclipse flags enabled
    at.selectbox(key="add_mode_component").select("camera")
    at.text_input(key="add_mode_name").set_value("boost")
    at.number_input(key="add_mode_watts").set_value(42.0)
    at.checkbox(key="add_mode_is_default").set_value(True)
    at.checkbox(key="add_mode_is_eclipse").set_value(True)
    at.button(key="add_comp_submit_btn").click().run()
    assert not at.exception
    assert not at.error
    assert not any(btn.key == "add_comp_submit_btn" for btn in at.button)
    updated_cam = at.session_state["component_resolution"].components["camera"]
    assert updated_cam.modes["boost"] == 42.0
    assert updated_cam.default_mode == "boost"
    assert updated_cam.eclipse_mode == "boost"
    assert _metric_value_by_label(at, "Mission verdict") in {"HEALTHY", "DEAD"}


def test_schedule_color_column_and_new_activity_auto_color(project_root: Path) -> None:
    """Verify Section 5 Color column applies to events and Section 4 auto-assigns/preserves activity color."""
    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=45)
    at.run()
    assert not at.exception

    events_df = at.session_state["events_df"].copy()
    assert "color" in events_df.columns
    assert events_df.loc[0, "color"] == AUTO_COLOR_LABEL

    events_df.loc[0, "color"] = "Cyan"
    at.session_state["events_df"] = events_df
    _click_button_by_label(at, "Apply schedule edits")
    assert not at.exception
    assert not at.error
    assert at.session_state["events_df"].loc[0, "color"] == "Cyan"
    assert "color_swatch" not in at.session_state["events_df"].columns

    rebuilt = dataframe_to_events(
        at.session_state["events_df"],
        base_events=at.session_state["base_scenario"].events,
    )
    assert rebuilt[0].color == "#06b6d4"

    # Creating a new activity auto-assigns a contrasting hex color; editing preserves it
    _click_button_by_label(at, "Add activity")
    at.text_input(key="add_act_name").set_value("custom_color_act")
    at.button(key="add_act_submit_btn").click().run()
    assert not at.exception
    assert not at.error
    assigned_color = at.session_state["active_activities"]["custom_color_act"].color
    assert isinstance(assigned_color, str) and assigned_color.startswith("#")

    at.text_input(key="activity_description").set_value("Edited description")
    _click_button_by_label(at, "Save activity")
    assert not at.exception
    assert at.session_state["active_activities"]["custom_color_act"].color == assigned_color


def test_add_activity_button_placement_selector_and_dialog(project_root: Path) -> None:
    """Verify Add activity button placement, simplified selector, validation, and auto-color creation."""
    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=45)
    at.run()
    assert not at.exception

    # "Add activity" sits directly next to "Save activity" in Section 4's form
    button_labels = [b.label for b in at.button]
    assert button_labels.index("Add activity") == button_labels.index("Save activity") + 1

    # Selector lists only existing activities (no "+ Create new activity" option)
    base_sc = cached_load_spacecraft(str(default_spacecraft_path()))
    selector_opts = list(at.selectbox(key="activity_selector").options)
    assert selector_opts == list(base_sc.activities.keys())
    assert "+ Create new activity" not in selector_opts

    # Blank and duplicate names show inline errors inside the dialog and keep it open
    _click_button_by_label(at, "Add activity")
    assert any(btn.key == "add_act_submit_btn" for btn in at.button)

    at.text_input(key="add_act_name").set_value("   ")
    at.button(key="add_act_submit_btn").click().run()
    assert any("Cannot add activity" in (getattr(e.proto, "title", "") or e.value) for e in at.error)
    assert any(btn.key == "add_act_submit_btn" for btn in at.button)

    at.text_input(key="add_act_name").set_value("imaging")
    at.button(key="add_act_submit_btn").click().run()
    assert any("Cannot add activity" in (getattr(e.proto, "title", "") or e.value) for e in at.error)
    assert any(btn.key == "add_act_submit_btn" for btn in at.button)

    # Creating a valid activity closes the dialog, assigns a contrasting color, and selects it
    at.text_input(key="add_act_name").set_value("science_burst")
    at.text_input(key="add_act_description").set_value("High-rate payload burst")
    at.selectbox(key="add_act_pointing").select("off_sun")
    at.number_input(key="add_act_off_sun_deg").set_value(25.0)
    at.button(key="add_act_submit_btn").click().run()
    assert not at.exception
    assert not at.error
    assert not any(btn.key == "add_act_submit_btn" for btn in at.button)
    created = at.session_state["active_activities"]["science_burst"]
    assert created.off_sun_deg == 25.0
    assert isinstance(created.color, str) and created.color.startswith("#")
    assert at.session_state["activity_selector"] == "science_burst"


def test_add_event_button_placement_pending_edits_and_dialog(project_root: Path) -> None:
    """Verify Add event button placement, pending edit validation/preservation, and modal event creation."""
    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=45)
    at.run()
    assert not at.exception

    # "Add event" sits directly next to "Apply schedule edits" in Section 5's form
    button_labels = [b.label for b in at.button]
    assert button_labels.index("Add event") == button_labels.index("Apply schedule edits") + 1

    # Invalid pending table edit blocks opening the modal and shows inline Schedule error
    valid_df = at.session_state["events_df"].copy()
    bad_df = valid_df.copy()
    bad_df.loc[0, "orbit"] = "bad_orbit"
    at.session_state["events_df"] = bad_df
    _click_button_by_label(at, "Add event")
    assert not at.exception
    assert any("Schedule error" in (getattr(e.proto, "title", "") or e.value) for e in at.error)
    assert not any(btn.key == "add_event_submit_btn" for btn in at.button)

    # Valid pending edit is preserved when clicking "Add event" and opening the modal
    edited_df = valid_df.copy()
    edited_df.loc[0, "label"] = "Edited pass"
    at.session_state["events_df"] = edited_df
    _click_button_by_label(at, "Add event")
    assert not at.exception
    assert not at.error
    assert at.session_state["events_df"].loc[0, "label"] == "Edited pass"
    assert any(btn.key == "add_event_submit_btn" for btn in at.button)

    # Invalid orbit inside the modal shows inline error and keeps the modal open
    at.text_input(key="add_event_orbit").set_value("not_an_orbit")
    at.button(key="add_event_submit_btn").click().run()
    assert any("Cannot add event" in (getattr(e.proto, "title", "") or e.value) for e in at.error)
    assert any(btn.key == "add_event_submit_btn" for btn in at.button)

    # Valid event submission closes dialog, updates schedule with color, and re-simulates cleanly
    initial_count = len(at.session_state["events_df"])
    at.text_input(key="add_event_orbit").set_value("1")
    at.number_input(key="add_event_start_min").set_value(45.0)
    at.number_input(key="add_event_duration_min").set_value(5.0)
    at.selectbox(key="add_event_activity").select("imaging")
    at.selectbox(key="add_event_color").select("Cyan")
    at.text_input(key="add_event_label").set_value("Modal pass")
    at.button(key="add_event_submit_btn").click().run()
    assert not at.exception
    assert not at.error
    assert not any(btn.key == "add_event_submit_btn" for btn in at.button)
    assert len(at.session_state["events_df"]) == initial_count + 1
    assert at.session_state["events_df"].iloc[-1]["color"] == "Cyan"
    assert at.session_state["events_df"].iloc[-1]["label"] == "Modal pass"
    assert _metric_value_by_label(at, "Mission verdict") in {"HEALTHY", "DEAD"}


def test_semantic_visual_subheaders_and_inline_color_swatch(project_root: Path) -> None:
    """Verify semantic visual subheaders and unified Color column without top/bottom color clutter."""
    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=45)
    at.run()
    assert not at.exception

    subheaders = [str(sh.value) for sh in at.subheader]
    markdowns = [str(md.value) for md in at.markdown]
    assert "3D orbit visualizer" in subheaders
    assert not any("4. 3D orbit visualizer" in text for text in (*subheaders, *markdowns))

    # Top Activity colors strip and bottom Color palette popover are removed
    html_blocks = [str(getattr(elem, "body", getattr(elem, "value", ""))) for elem in at.get("html")]
    assert not any('aria-label="Activity colors"' in block for block in html_blocks)
    assert not any('aria-label="Schedule event color palette"' in block for block in html_blocks)

    # Smart-follow: changing a row's activity keeps Auto when no explicit color override was set
    events_df = at.session_state["events_df"].copy()
    events_df.loc[0, "activity"] = "downlinking"
    at.session_state["events_df"] = events_df
    _click_button_by_label(at, "Apply schedule edits")
    assert not at.exception
    assert at.session_state["events_df"].loc[0, "color"] == AUTO_COLOR_LABEL

    at.session_state["active_visual_view"] = VISUAL_TELEMETRY
    at.run()
    assert not at.exception
    telem_subheaders = [str(sh.value) for sh in at.subheader]
    telem_markdowns = [str(md.value) for md in at.markdown]
    assert "Telemetry & power" in telem_subheaders
    assert not any("4. Telemetry & power" in text for text in (*telem_subheaders, *telem_markdowns))


def test_empty_schedule_state_and_confirmation_toasts(project_root: Path) -> None:
    """Verify empty schedule info banner and confirmation toasts across Sections 3, 4, and 5."""
    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=45)
    at.run()
    assert not at.exception

    at.button(key="quiet_orbit_btn").click().run()
    assert not at.exception
    assert at.session_state["events_df"].empty
    assert any("No scheduled events" in info.value for info in at.info)

    _click_button_by_label(at, "Apply schedule edits")
    assert not at.exception
    assert any("Mission schedule applied." in str(t.value) for t in at.toast)

    _click_button_by_label(at, "Add event")
    at.text_input(key="add_event_label").set_value("Toast pass")
    at.button(key="add_event_submit_btn").click().run()
    assert not at.exception
    assert any("Added 'Toast pass' to mission schedule." in str(t.value) for t in at.toast)
    assert not any("No scheduled events" in info.value for info in at.info)

    _click_button_by_label(at, "Save activity")
    assert not at.exception
    assert any("Saved activity '" in str(t.value) for t in at.toast)

    _click_button_by_label(at, "Apply component edits")
    assert not at.exception
    assert any("Component specification applied." in str(t.value) for t in at.toast)


def test_reset_components_remounts_editor_after_deleting_all_rows(project_root: Path) -> None:
    """Verify Reset to YAML defaults bumps editor key so deleted rows in the browser are restored."""
    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=45)
    at.run()
    assert not at.exception

    baseline_count = len(at.session_state["comp_df"])
    initial_version = int(at.session_state.get("component_editor_version", 0))

    # Simulate deleting every row in the editor and clicking Apply -> validation error
    at.session_state["comp_df"] = at.session_state["comp_df"].iloc[0:0].copy()
    _click_button_by_label(at, "Apply component edits")
    assert not at.exception
    assert any(
        "Component specification error" in (getattr(err.proto, "title", "") or err.value)
        for err in at.error
    )

    # Clicking Reset to YAML defaults restores all rows, clears error, and bumps editor version
    at.button(key="reset_components_btn").click().run()
    assert not at.exception
    assert not at.error
    assert len(at.session_state["comp_df"]) == baseline_count
    assert int(at.session_state["component_editor_version"]) > initial_version
    assert any("Components reset to YAML defaults." in str(t.value) for t in at.toast)


def test_delete_component_modal_deletes_mode_and_component(project_root: Path) -> None:
    """Verify Section 3 Delete component modal removes a mode and a whole component with toasts."""
    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=45)
    at.run()
    assert not at.exception

    assert at.button(key="delete_component_btn").disabled is False
    at.button(key="delete_component_btn").click().run()
    assert any(btn.key == "del_comp_submit_btn" for btn in at.button)

    # Delete a mode from radio ('high' is referenced by downlinking -> emits warning + confirmation toasts)
    at.segmented_control(key="del_comp_action").select("Delete mode").run()
    at.selectbox(key="del_mode_component").select("radio").run()
    at.selectbox(key="del_mode_name").select("high")
    at.button(key="del_comp_submit_btn").click().run()
    assert not at.exception
    assert not at.error
    assert "high" not in at.session_state["component_resolution"].components["radio"].modes
    assert any("Deleted mode 'high' from 'radio'." in str(t.value) for t in at.toast)

    # Delete an entire component ('gps_receiver')
    at.button(key="delete_component_btn").click().run()
    at.segmented_control(key="del_comp_action").select("Delete component").run()
    at.selectbox(key="del_comp_name").select("gps_receiver")
    at.button(key="del_comp_submit_btn").click().run()
    assert not at.exception
    assert not at.error
    assert "gps_receiver" not in at.session_state["component_resolution"].components
    assert any("Deleted component 'gps_receiver'." in str(t.value) for t in at.toast)


def test_delete_event_modal_deletes_selected_events_and_disables_when_empty(project_root: Path) -> None:
    """Verify Section 5 Delete event modal validates empty selection, deletes chosen events, and disables on empty."""
    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=45)
    at.run()
    assert not at.exception

    initial_count = len(at.session_state["events_df"])
    assert initial_count >= 2
    assert at.button(key="delete_event_btn").disabled is False

    at.button(key="delete_event_btn").click().run()
    assert any(btn.key == "del_event_submit_btn" for btn in at.button)

    # Empty selection shows inline error inside dialog
    at.button(key="del_event_submit_btn").click().run()
    assert any("Cannot delete event" in (getattr(e.proto, "title", "") or e.value) for e in at.error)

    # Select first event and delete it
    at.multiselect(key="del_event_indices").select(0)
    at.button(key="del_event_submit_btn").click().run()
    assert not at.exception
    assert not at.error
    assert len(at.session_state["events_df"]) == initial_count - 1
    assert any("Deleted 1 event from mission schedule." in str(t.value) for t in at.toast)

    # Clicking Quiet orbit empties schedule and disables Delete event button
    at.button(key="quiet_orbit_btn").click().run()
    assert not at.exception
    assert at.button(key="delete_event_btn").disabled is True
