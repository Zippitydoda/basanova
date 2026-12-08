"""End-to-end Streamlit UI and architecture guard tests."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from spacecraft_power.dashboard import (
    TAB_CAPACITY,
    TAB_COMPARE,
    TAB_EDITOR,
    TAB_TELEMETRY,
    TAB_VERIFY,
)
from spacecraft_power.dashboard.state import (
    _detect_orbit_type,
    cached_load_scenario,
    cached_load_spacecraft,
    cached_realtime_viz_html,
    cached_run_simulation,
    discover_presets,
    generate_vizard_binary_bytes,
)
from spacecraft_power.dashboard_helpers import config_cache_key
from spacecraft_power.paths import default_spacecraft_path


def _dashboard_sources(project_root: Path) -> str:
    dash_dir = project_root / "src" / "spacecraft_power" / "dashboard"
    return "\n".join(p.read_text(encoding="utf-8") for p in sorted(dash_dir.glob("*.py")))


def test_modern_streamlit_architecture_and_accessibility_guards(project_root: Path) -> None:
    """Verify dashboard uses isolated st.iframe, fragments, dynamic tabs, alt text, and no unsafe HTML."""
    dashboard_src = _dashboard_sources(project_root)
    assert "st.iframe" in dashboard_src
    assert "@st.fragment" in dashboard_src
    assert 'on_change="rerun"' in dashboard_src
    assert "alt=" in dashboard_src
    assert "unsafe_allow_html" not in dashboard_src
    assert "use_container_width" not in dashboard_src


def test_streamlit_app_renders_and_compares_runs(project_root: Path) -> None:
    """Verify initial dashboard render, run pinning, and loading all 4 starter scenarios for comparison."""
    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception

    at.button(key="save_run_btn").click().run()
    assert not at.exception
    assert len(at.session_state["pinned_runs"]) == 1

    # Switch to Compare runs tab (dynamic tabs only render active tab body)
    at.session_state["active_tab"] = TAB_COMPARE
    at.run()
    assert not at.exception

    at.button(key="load_starter_scenarios_btn").click().run()
    assert not at.exception
    assert len(at.session_state["pinned_runs"]) == 4


def test_deferred_export_generators_and_slider_reactivity(project_root: Path) -> None:
    """Verify standalone HTML and Basilisk Vizard binary export helpers and slider updates."""
    base_sc = cached_load_spacecraft(str(default_spacecraft_path()))
    presets = discover_presets()
    first_key = next(iter(presets))
    scen = cached_load_scenario(str(presets[first_key]))
    res = cached_run_simulation(base_sc, scen)

    viz_html = cached_realtime_viz_html(res, config_cache_key(base_sc, scen))
    assert "Plotly.restyle" in viz_html

    vizard_bytes = generate_vizard_binary_bytes(base_sc, scen, first_key)
    assert len(vizard_bytes) > 10_000

    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=35)
    at.run()
    assert not at.exception

    at.slider(key="max_solar_w").set_value(300.0).run()
    assert not at.exception
    assert at.session_state["max_solar_w"] == 300.0

    # Batch mode: turn off auto-update, change slider (on_change="ignore"), and apply via button
    at.toggle(key="auto_update_sim").set_value(False).run()
    assert not at.exception
    at.slider(key="battery_wh").set_value(750.0)
    at.button(key="apply_sidebar_btn").click().run()
    assert not at.exception
    assert at.session_state["battery_wh"] == 750.0


def test_dynamic_tabs_render_telemetry_editor_capacity_and_verify(project_root: Path) -> None:
    """Verify every dynamic tab renders cleanly on demand without exceptions."""
    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=35)
    at.run()
    assert not at.exception

    for tab_label in (TAB_TELEMETRY, TAB_EDITOR, TAB_CAPACITY, TAB_VERIFY):
        at.session_state["active_tab"] = tab_label
        at.run()
        assert not at.exception


def test_orbit_type_detection_and_invalid_schedule_error_boundary(project_root: Path) -> None:
    """Verify inclined presets detect orbit_type cleanly and bad orbit edits render st.error without crashing."""
    assert _detect_orbit_type(0.0, 0.0) == "equatorial"
    assert _detect_orbit_type(51.6, 0.0) == "iss"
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
