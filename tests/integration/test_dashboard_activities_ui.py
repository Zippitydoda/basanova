"""Integration tests for Section 4 (Activity definitions) CRUD, schedule sync, and modals."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from basanova.dashboard.state import cached_load_spacecraft
from basanova.dashboard_helpers import BusOverrides, apply_bus_overrides, spacecraft_to_yaml
from basanova.paths import default_spacecraft_path

from ._dashboard_test_utils import (
    add_lidar_component,
    click_button_by_label,
    metric_value_by_label,
)


def test_activity_definitions_create_export_validation_and_persistence(project_root: Path) -> None:
    """Verify protected default activity, creating custom activities, YAML export, errors, and persistence."""
    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=45)
    at.run()
    assert not at.exception

    # Baseline default_activity ('charging') is protected from deletion
    at.selectbox(key="activity_selector").select("charging").run()
    assert at.button(key="delete_activity_btn").disabled is True

    add_lidar_component(at)
    assert not at.exception

    # Create a new activity 'lidar_scan' via the Add activity dialog
    click_button_by_label(at, "Add activity")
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
    click_button_by_label(at, "Add activity")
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
    click_button_by_label(at, "Save activity")
    assert not at.exception
    assert not at.error
    assert "hi_res_imaging" in at.session_state["active_activities"]
    assert "imaging" not in at.session_state["active_activities"]
    assert "hi_res_imaging" in set(at.session_state["events_df"]["activity"])
    assert "imaging" not in set(at.session_state["events_df"]["activity"])

    # Rename baseline default_activity ('charging' -> 'sun_charge') keeps simulation healthy and protected
    at.selectbox(key="activity_selector").select("charging").run()
    at.text_input(key="activity_name").set_value("sun_charge")
    click_button_by_label(at, "Save activity")
    assert not at.exception
    assert not at.error
    assert "sun_charge" in at.session_state["active_activities"]
    assert at.button(key="delete_activity_btn").disabled is True
    assert metric_value_by_label(at, "Mission verdict") == "HEALTHY"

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

    add_lidar_component(at)
    click_button_by_label(at, "Add activity")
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
    click_button_by_label(at, "Apply component edits")
    assert not at.exception

    at.button(key="reset_activities_btn").click().run()
    assert not at.exception
    assert not at.error
    assert "lidar_scan" not in at.session_state["active_activities"]
    assert "charging" in at.session_state["active_activities"]
    assert "radio" not in at.session_state["active_activities"]["downlinking"].component_modes
    assert len(at.toast) >= 1
    assert metric_value_by_label(at, "Mission verdict") == "HEALTHY"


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
    click_button_by_label(at, "Add activity")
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
