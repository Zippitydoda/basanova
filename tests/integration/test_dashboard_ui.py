"""End-to-end Streamlit UI and architecture guard tests."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from spacecraft_power.dashboard.state import _detect_orbit_type


def _dashboard_sources(project_root: Path) -> str:
    dash_dir = project_root / "src" / "spacecraft_power" / "dashboard"
    return "\n".join(p.read_text(encoding="utf-8") for p in sorted(dash_dir.glob("*.py")))


def test_no_unsafe_html_and_vizard_invalidated_on_param_change(project_root: Path) -> None:
    """Ensure changing sidebar sliders invalidates cached Vizard binary downloads."""
    dashboard_src = _dashboard_sources(project_root)
    assert "unsafe_allow_html" not in dashboard_src

    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=35)
    at.run()
    assert not at.exception

    viz_buttons = [b for b in at.button if "Generate Basilisk Vizard Binary" in b.label]
    viz_buttons[0].click().run()
    assert not at.exception
    assert "vizard_bin_bytes" in at.session_state

    # Changing solar power invalidates vizard_bin_bytes so users cannot download stale telemetry
    solar_sliders = [s for s in at.slider if "Solar Array Max Power" in s.label]
    assert len(solar_sliders) == 1
    solar_sliders[0].set_value(300.0).run()
    assert not at.exception
    assert "vizard_bin_bytes" not in at.session_state


def test_streamlit_app_renders_and_compares_runs(project_root: Path) -> None:
    """Verify initial dashboard render, run pinning, and loading all 4 starter scenarios for comparison."""
    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception

    pin_buttons = [b for b in at.button if "Save Run to Comparison" in b.label]
    assert len(pin_buttons) == 1
    pin_buttons[0].click().run()
    assert not at.exception
    assert len(at.session_state["pinned_runs"]) == 1

    load_all_buttons = [b for b in at.button if "Load All 4 Starter Scenarios" in b.label]
    assert len(load_all_buttons) == 1
    load_all_buttons[0].click().run()
    assert not at.exception
    assert len(at.session_state["pinned_runs"]) == 4


def test_streamlit_stage3_visualizer_and_vizard_button(project_root: Path) -> None:
    """Verify the Stage 3 Vizard export button generates valid binary bytes in session state."""
    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=35)
    at.run()
    assert not at.exception

    viz_buttons = [b for b in at.button if "Generate Basilisk Vizard Binary" in b.label]
    assert len(viz_buttons) == 1
    viz_buttons[0].click().run()
    assert not at.exception
    assert len(at.session_state["vizard_bin_bytes"]) > 10_000


def test_streamlit_prepare_standalone_html_and_architecture_guards(project_root: Path) -> None:
    """Verify dashboard uses isolated st.iframe (no @st.fragment or unsafe_allow_html) and prepares HTML."""
    dashboard_src = _dashboard_sources(project_root)
    assert "st.iframe" in dashboard_src
    assert "@st.fragment" not in dashboard_src
    assert "unsafe_allow_html" not in dashboard_src

    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=35)
    at.run()
    assert not at.exception

    prep_buttons = [b for b in at.button if "Prepare Standalone 3D Visualizer" in b.label]
    assert len(prep_buttons) == 1
    prep_buttons[0].click().run()
    assert not at.exception
    assert b"Plotly.restyle" in at.session_state["viz_html_bytes"]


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
    assert any("Configuration Error" in err.value for err in at.error)
