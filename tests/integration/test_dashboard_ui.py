"""End-to-end Streamlit UI, interactive workflow, and AST architecture/accessibility guard tests."""

from __future__ import annotations

import ast
from pathlib import Path

from streamlit.testing.v1 import AppTest

from basanova.dashboard import (
    ANALYSIS_CAPACITY,
    ANALYSIS_COMPARE,
    ANALYSIS_VERIFY,
    VISUAL_TELEMETRY,
)
from basanova.dashboard.state import (
    _detect_orbit_type,
    cached_load_scenario,
    cached_load_spacecraft,
    cached_realtime_viz_html,
    cached_run_simulation,
    discover_presets,
    generate_vizard_binary_bytes,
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


def test_modern_streamlit_architecture_and_accessibility_guards(project_root: Path) -> None:
    """AST-verify every dashboard chart/table/iframe supplies alt=, uses dynamic tabs, and avoids deprecated APIs.

    Inspects Python AST nodes across app.py and src/basanova/dashboard/*.py rather than flat substring
    matching so missing alt= on any individual widget or deprecated keyword args cannot slip past.
    """
    source_files = [project_root / "app.py", *sorted((project_root / "src" / "basanova" / "dashboard").glob("*.py"))]
    alt_required_cmds = {"plotly_chart", "dataframe", "data_editor", "iframe"}

    found_iframe = False
    found_fragment = False
    found_lazy_expander = False
    checked_alt_calls = 0
    checked_select_calls = 0

    for py_path in source_files:
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                for dec in node.decorator_list:
                    if isinstance(dec, ast.Attribute) and dec.attr == "fragment":
                        found_fragment = True
            if not isinstance(node, ast.Call):
                continue

            kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
            # Disallow deprecated/unsafe keyword arguments anywhere in the dashboard package
            assert "unsafe_allow_html" not in kw_names, f"unsafe_allow_html used in {py_path.name}:{node.lineno}"
            assert "use_container_width" not in kw_names, f"use_container_width used in {py_path.name}:{node.lineno}"

            if isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                # Disallow deprecated st.components.v1 embeds
                if attr in {"html", "iframe"} and isinstance(node.func.value, ast.Attribute):
                    assert node.func.value.attr != "v1", f"Deprecated components.v1 used in {py_path.name}"
                if attr == "iframe":
                    found_iframe = True
                if attr == "expander":
                    on_change_kw = next((kw for kw in node.keywords if kw.arg == "on_change"), None)
                    if (
                        on_change_kw is not None
                        and isinstance(on_change_kw.value, ast.Constant)
                        and on_change_kw.value.value == "rerun"
                    ):
                        found_lazy_expander = True
                # Every author-content display call must specify a keyword-only alt= description
                if attr in alt_required_cmds:
                    checked_alt_calls += 1
                    assert "alt" in kw_names, f"Missing alt= on st.{attr} in {py_path.name}:{node.lineno}"
                # Disallow free-text typing in dropdown menus
                if attr in {"selectbox", "multiselect"}:
                    checked_select_calls += 1
                    filter_kw = next((kw for kw in node.keywords if kw.arg == "filter_mode"), None)
                    assert (
                        filter_kw is not None
                        and isinstance(filter_kw.value, ast.Constant)
                        and filter_kw.value.value is None
                    ), f"Expected filter_mode=None on {attr} in {py_path.name}:{node.lineno}"

    assert found_iframe, "Expected isolated st.iframe usage in dashboard"
    assert found_fragment, "Expected @st.fragment isolation in dashboard"
    assert found_lazy_expander, "Expected st.expander(..., on_change='rerun') lazy expanders in dashboard"
    assert checked_alt_calls >= 6
    assert checked_select_calls >= 4


def test_streamlit_app_renders_and_compares_runs(project_root: Path) -> None:
    """Verify initial HEALTHY render, duplicate-label pinning, clearing, solar-model compare, and 4-preset load."""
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

    # Open Analysis & verification drawer -> Compare runs and exercise Clear -> empty info banner -> Compare 3 -> Load 4
    at.session_state["analysis_verify_exp"] = True
    at.session_state["analysis_view"] = ANALYSIS_COMPARE
    at.run()
    assert not at.exception

    at.button(key="clear_pinned_runs_btn").click().run()
    assert not at.exception
    assert len(at.session_state["pinned_runs"]) == 0
    assert any("Save run to comparison" in info.value for info in at.info)

    at.button(key="compare_solar_models_btn").click().run()
    assert not at.exception
    assert len(at.session_state["pinned_runs"]) == 3

    at.button(key="load_starter_scenarios_btn").click().run()
    assert not at.exception
    assert len(at.session_state["pinned_runs"]) == 4


def test_deferred_export_generators_slider_reactivity_and_sidebar_callbacks(project_root: Path) -> None:
    """Verify export helpers, true slider-to-KPI reactivity (auto & batch mode), and sidebar preset/orbit callbacks.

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

    vizard_bytes = generate_vizard_binary_bytes(base_sc, scen, first_key)
    assert len(vizard_bytes) > 10_000

    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=35)
    at.run()
    assert not at.exception
    baseline_solar_wh = _parse_wh_metric(_metric_value_by_label(at, "Solar generated"))

    # Auto-update mode: increasing max_solar_w from 200 W to 300 W must strictly increase Solar generated (Wh)
    at.slider(key="max_solar_w").set_value(300.0).run()
    assert not at.exception
    assert at.session_state["max_solar_w"] == 300.0
    boosted_solar_wh = _parse_wh_metric(_metric_value_by_label(at, "Solar generated"))
    assert boosted_solar_wh > baseline_solar_wh * 1.35

    # Batch mode: turn off auto-update, stage higher solar + battery, then apply via button
    at.toggle(key="auto_update_sim").set_value(False).run()
    assert not at.exception
    at.slider(key="max_solar_w").set_value(450.0)
    at.slider(key="battery_wh").set_value(750.0)
    at.button(key="apply_sidebar_btn").click().run()
    assert not at.exception
    assert at.session_state["battery_wh"] == 750.0
    batch_solar_wh = _parse_wh_metric(_metric_value_by_label(at, "Solar generated"))
    assert batch_solar_wh > boosted_solar_wh * 1.35

    # Exercise sidebar callbacks: switch preset to 'too_much' (DEAD verdict), Quiet orbit (HEALTHY), Reset, Orbit plane
    at.toggle(key="auto_update_sim").set_value(True).run()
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

    # 1. Telemetry section: switch workspace to Telemetry & power and open the component breakdown expander
    at.session_state["active_visual_view"] = VISUAL_TELEMETRY
    at.session_state["telemetry_breakdown_exp"] = True
    at.run()
    assert not at.exception
    assert len(at.dataframe) >= 1

    # 2. Schedule & components section: submit the edit form cleanly on the main page
    _click_button_by_label(at, "Apply schedule and component edits")
    assert not at.exception

    # 3. Open Analysis & verification -> Capacity sweep: shrink max_passes to 2 for speed and run sweep
    at.session_state["analysis_verify_exp"] = True
    at.session_state["analysis_view"] = ANALYSIS_CAPACITY
    at.run()
    assert not at.exception
    at.number_input(key="cap_max_passes").set_value(2)
    _click_button_by_label(at, "Run pass capacity sweep")
    assert not at.exception
    assert "capacity_sweep_result" in at.session_state
    assert len(at.dataframe) >= 1
    assert any(m.label == "1. Quiet orbit recovers?" for m in at.metric)

    # 4. Analysis & verification -> Hand-calc verification: verify PASS banner and 4-row table
    at.session_state["analysis_view"] = ANALYSIS_VERIFY
    at.run()
    assert not at.exception
    assert any("Final SoC agrees" in s.value for s in at.success)
    assert len(at.dataframe) >= 1


def test_orbit_type_detection_and_invalid_schedule_error_boundary(project_root: Path) -> None:
    """Verify all orbit_type presets, bad schedule st.error handling, and one-click Revert recovery."""
    assert _detect_orbit_type(0.0, 0.0) == "equatorial"
    assert _detect_orbit_type(51.6, 0.0) == "iss"
    assert _detect_orbit_type(90.0, 0.0) == "polar_noon"
    assert _detect_orbit_type(97.4, 90.0) == "sso_dawn_dusk"
    assert _detect_orbit_type(63.4, 45.0) == "custom"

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
