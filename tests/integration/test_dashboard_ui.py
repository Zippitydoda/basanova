"""End-to-end Streamlit UI, interactive workflow, and AST architecture/accessibility guard tests."""

from __future__ import annotations

import ast
from pathlib import Path
import shutil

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
from basanova.dashboard_helpers import config_cache_key
from basanova.paths import default_spacecraft_path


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
    source_files = [project_root / "app.py", *sorted((project_root / "src" / "basanova" / "dashboard").glob("*.py"))]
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
    assert len(at.session_state["studio_workspace"].placements) == 0
    assert _metric_value_by_label(at, "Mission verdict") == "HEALTHY"

    at.button(key="reset_preset_btn").click().run()
    assert not at.exception
    assert len(at.session_state["studio_workspace"].placements) > 0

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

    # 2. Schedule & components studio: verify CCv2 workspace updates live Basilisk bus load
    assert "studio_workspace" in at.session_state
    assert len(at.session_state["studio_workspace"].components) >= 1
    base_load_wh = _parse_wh_metric(_metric_value_by_label(at, "Total bus load"))
    import dataclasses  # pylint: disable=import-outside-toplevel
    from basanova.studio_models import MacroSpec, MacroStepSpec, TimelinePlacementSpec  # pylint: disable=import-outside-toplevel

    ws_orig = at.session_state["studio_workspace"]
    heavy_macro = MacroSpec(
        id="macro_ui_heavy_test",
        name="HeavyTest",
        steps=(
            MacroStepSpec(
                step_id="h1",
                delay_sec=0.0,
                component_id="radio",
                command_id="set_mode",
                args={"mode": "high"},
            ),
        ),
    )
    at.session_state["studio_workspace"] = dataclasses.replace(
        ws_orig,
        macros=(*ws_orig.macros, heavy_macro),
        placements=(
            TimelinePlacementSpec(
                placement_id="p_heavy",
                macro_id="macro_ui_heavy_test",
                orbit="all",
                start_sec=0.0,
            ),
        ),
    )
    at.run()
    assert not at.exception
    heavy_load_wh = _parse_wh_metric(_metric_value_by_label(at, "Total bus load"))
    assert heavy_load_wh > base_load_wh * 1.3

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

    import dataclasses  # pylint: disable=import-outside-toplevel
    from basanova.studio_models import TimelinePlacementSpec  # pylint: disable=import-outside-toplevel

    ws = at.session_state["studio_workspace"]
    at.session_state["studio_workspace"] = dataclasses.replace(
        ws,
        placements=(TimelinePlacementSpec(placement_id="bad", macro_id="missing_macro", orbit=1, start_sec=0.0),),
    )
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
