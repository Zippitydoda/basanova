"""Integration tests for Section 3 (Spacecraft component spec) CRUD, modals, and reset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from ._dashboard_test_utils import (
    add_lidar_component,
    click_button_by_label,
    metric_value_by_label,
    parse_wh_metric,
)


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

    baseline_load_wh = parse_wh_metric(metric_value_by_label(at, "Total bus load"))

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
    click_button_by_label(at, "Apply component edits")
    assert not at.exception
    assert not at.error
    assert "lidar_payload" in at.session_state["component_resolution"].components
    assert parse_wh_metric(metric_value_by_label(at, "Total bus load")) > baseline_load_wh + 50.0

    # Edit wattage and rename an existing component referenced by activities
    renamed_df = at.session_state["comp_df"].copy()
    renamed_df.loc[renamed_df["component"] == "lidar_payload", "watts"] = 40.0
    renamed_df.loc[renamed_df["component"] == "camera", "component"] = "imager"
    at.session_state["comp_df"] = renamed_df
    click_button_by_label(at, "Apply component edits")
    assert not at.exception
    assert not at.error
    assert "imager" in at.session_state["component_resolution"].components
    assert "camera" not in at.session_state["component_resolution"].components

    # Delete an activity-referenced component mode -> warns via toast, still simulates cleanly
    deleted_df = at.session_state["comp_df"].copy()
    deleted_df = deleted_df[~((deleted_df["component"] == "radio") & (deleted_df["mode"] == "high"))]
    at.session_state["comp_df"] = deleted_df.reset_index(drop=True)
    click_button_by_label(at, "Apply component edits")
    assert not at.exception
    assert not at.error
    assert len(at.toast) >= 1


def test_component_spec_validation_persistence_and_yaml_reset(project_root: Path) -> None:
    """Verify inline validation errors, persistence across preset switches/reset, and YAML reset."""
    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=40)
    at.run()
    assert not at.exception
    baseline_load_wh = parse_wh_metric(metric_value_by_label(at, "Total bus load"))

    add_lidar_component(at)
    assert not at.exception
    valid_df = at.session_state["comp_df"].copy()

    # Duplicate row triggers inline st.error while keeping last valid spec active
    at.session_state["comp_df"] = pd.concat([valid_df, valid_df.iloc[[0]]], ignore_index=True)
    click_button_by_label(at, "Apply component edits")
    assert not at.exception
    assert any(
        "Component specification error" in (getattr(err.proto, "title", "") or err.value)
        for err in at.error
    )
    assert "lidar_payload" in at.session_state["component_resolution"].components
    assert metric_value_by_label(at, "Mission verdict") in {"HEALTHY", "DEAD"}

    # Fixing the table clears the error
    at.session_state["comp_df"] = valid_df
    click_button_by_label(at, "Apply component edits")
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
    assert abs(parse_wh_metric(metric_value_by_label(at, "Total bus load")) - baseline_load_wh) < 1.0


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
    click_button_by_label(at, "Add component")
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
    click_button_by_label(at, "Add component")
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

    click_button_by_label(at, "Add component")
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
    assert metric_value_by_label(at, "Mission verdict") in {"HEALTHY", "DEAD"}


def test_reset_components_remounts_editor_after_deleting_all_rows(project_root: Path) -> None:
    """Verify Reset to YAML defaults bumps editor key so deleted rows in the browser are restored."""
    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=45)
    at.run()
    assert not at.exception

    baseline_count = len(at.session_state["comp_df"])
    initial_version = int(at.session_state.get("component_editor_version", 0))

    # Simulate deleting every row in the editor and clicking Apply -> validation error
    at.session_state["comp_df"] = at.session_state["comp_df"].iloc[0:0].copy()
    click_button_by_label(at, "Apply component edits")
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
