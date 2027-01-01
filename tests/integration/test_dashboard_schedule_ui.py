"""Integration tests for Section 5 (Mission schedule) Color column, modals, and empty state."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from basanova.dashboard import VISUAL_TELEMETRY
from basanova.dashboard_helpers import dataframe_to_events
from basanova.telemetry_utils import AUTO_COLOR_LABEL

from ._dashboard_test_utils import click_button_by_label, metric_value_by_label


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
    click_button_by_label(at, "Apply schedule edits")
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
    click_button_by_label(at, "Add activity")
    at.text_input(key="add_act_name").set_value("custom_color_act")
    at.button(key="add_act_submit_btn").click().run()
    assert not at.exception
    assert not at.error
    assigned_color = at.session_state["active_activities"]["custom_color_act"].color
    assert isinstance(assigned_color, str) and assigned_color.startswith("#")

    at.text_input(key="activity_description").set_value("Edited description")
    click_button_by_label(at, "Save activity")
    assert not at.exception
    assert at.session_state["active_activities"]["custom_color_act"].color == assigned_color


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
    click_button_by_label(at, "Add event")
    assert not at.exception
    assert any("Schedule error" in (getattr(e.proto, "title", "") or e.value) for e in at.error)
    assert not any(btn.key == "add_event_submit_btn" for btn in at.button)

    # Valid pending edit is preserved when clicking "Add event" and opening the modal
    edited_df = valid_df.copy()
    edited_df.loc[0, "label"] = "Edited pass"
    at.session_state["events_df"] = edited_df
    click_button_by_label(at, "Add event")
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
    assert metric_value_by_label(at, "Mission verdict") in {"HEALTHY", "DEAD"}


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
    click_button_by_label(at, "Apply schedule edits")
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

    click_button_by_label(at, "Apply schedule edits")
    assert not at.exception
    assert any("Mission schedule applied." in str(t.value) for t in at.toast)

    click_button_by_label(at, "Add event")
    at.text_input(key="add_event_label").set_value("Toast pass")
    at.button(key="add_event_submit_btn").click().run()
    assert not at.exception
    assert any("Added 'Toast pass' to mission schedule." in str(t.value) for t in at.toast)
    assert not any("No scheduled events" in info.value for info in at.info)

    click_button_by_label(at, "Save activity")
    assert not at.exception
    assert any("Saved activity '" in str(t.value) for t in at.toast)

    click_button_by_label(at, "Apply component edits")
    assert not at.exception
    assert any("Component specification applied." in str(t.value) for t in at.toast)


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
