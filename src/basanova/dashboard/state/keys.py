"""Canonical Streamlit session-state/widget keys, orbit presets, and slider bound defaults."""

from __future__ import annotations

MAX_PINNED_RUNS = 12
MAX_PIN_LABEL_CHARS = 120
DEFAULT_COMPONENT_MODE_OPTION = ""

ORBIT_TYPE_PRESETS: dict[str, tuple[float, float]] = {
    "equatorial": (0.0, 0.0),
    "iss": (51.6, 0.0),
    "polar_noon": (90.0, 0.0),
    "sso_dawn_dusk": (97.4, 90.0),
}


def detect_orbit_type(inclination_deg: float, raan_deg: float) -> str:
    """Return matching orbit plane preset key for ``(inclination_deg, raan_deg)`` or ``'custom'``."""
    for preset_key, (preset_inc, preset_raan) in ORBIT_TYPE_PRESETS.items():
        if abs(inclination_deg - preset_inc) < 1e-3 and abs(raan_deg - preset_raan) < 1e-3:
            return preset_key
    return "custom"


class StateKeys:  # pylint: disable=too-few-public-methods
    """Canonical Streamlit session-state and widget keys for the dashboard."""

    ACTIVE_PRESET = "active_preset"
    PRESET_SELECTOR = "preset_selector"
    BASE_SCENARIO = "base_scenario"
    ALTITUDE_KM = "altitude_km"
    INCLINATION_DEG = "inclination_deg"
    RAAN_DEG = "raan_deg"
    LAST_ORBIT_ANGLES = "last_orbit_angles"
    ORBIT_TYPE = "orbit_type"
    NUM_ORBITS = "num_orbits"
    INITIAL_SOC = "initial_soc"
    MAX_SOLAR_W = "max_solar_w"
    BATTERY_WH = "battery_wh"
    MIN_SOC_LIMIT = "min_soc_limit"
    PRESET_BOUNDS = "preset_bounds"
    EVENTS_DF = "events_df"
    SCHEDULE_ERROR = "schedule_error"
    CLEAR_SCHEDULE_EDITOR = "clear_schedule_editor"
    SCHEDULE_EDITOR_VERSION = "schedule_editor_version"
    COMP_DF = "comp_df"
    COMPONENT_RESOLUTION = "component_resolution"
    COMPONENT_ERROR = "component_error"
    COMPONENT_WARNINGS = "component_warnings"
    CLEAR_COMPONENT_EDITOR = "clear_component_editor"
    COMPONENT_EDITOR_VERSION = "component_editor_version"
    ACTIVE_ACTIVITIES = "active_activities"
    ACTIVITY_ERROR = "activity_error"
    ACTIVITY_WARNINGS = "activity_warnings"
    ACTIVITY_SELECTOR = "activity_selector"
    PENDING_ACTIVITY_SELECTOR = "pending_activity_selector"
    ACTIVITY_EDITOR_SYNC_KEY = "activity_editor_sync_key"
    ACTIVITY_VERSION = "activity_version"
    ACTIVITY_DEFAULT_RENAMES = "activity_default_renames"
    ACTIVITY_SUMMARY_DF = "activity_summary_df"
    ACTIVITY_FORM = "activity_definitions_form"
    ACTIVITY_NAME = "activity_name"
    ACTIVITY_POINTING = "activity_pointing"
    ACTIVITY_BORESIGHT = "activity_boresight"
    ACTIVITY_OFF_SUN_DEG = "activity_off_sun_deg"
    ACTIVITY_DESCRIPTION = "activity_description"
    ACTIVITY_COMP_MODE_PREFIX = "activity_comp_mode_"
    ADD_ACT_NAME = "add_act_name"
    ADD_ACT_DESCRIPTION = "add_act_description"
    ADD_ACT_POINTING = "add_act_pointing"
    ADD_ACT_BORESIGHT = "add_act_boresight"
    ADD_ACT_OFF_SUN_DEG = "add_act_off_sun_deg"
    ADD_ACT_COMP_MODE_PREFIX = "add_act_comp_mode_"
    ADD_ACT_SUBMIT_BTN = "add_act_submit_btn"
    DELETE_ACTIVITY_BTN = "delete_activity_btn"
    RESET_ACTIVITIES_BTN = "reset_activities_btn"
    PINNED_RUNS = "pinned_runs"
    COMPARE_DISPLAYED_RUNS = "compare_displayed_runs"
    PIN_LABEL_SOURCE = "pin_label_source"
    PIN_RUN_LABEL = "pin_run_label"
    CAPACITY_SWEEP_KEY = "capacity_sweep_key"
    CAPACITY_SWEEP_RESULT = "capacity_sweep_result"
    ACTIVE_VISUAL_VIEW = "active_visual_view"
    ANALYSIS_VERIFY_EXP = "analysis_verify_exp"
    ANALYSIS_VIEW = "analysis_view"
    SCHEDULE_EDITOR = "schedule_editor"
    ADD_EVENT_ORBIT = "add_event_orbit"
    ADD_EVENT_START_MIN = "add_event_start_min"
    ADD_EVENT_DURATION_MIN = "add_event_duration_min"
    ADD_EVENT_ACTIVITY = "add_event_activity"
    ADD_EVENT_COLOR = "add_event_color"
    ADD_EVENT_LABEL = "add_event_label"
    ADD_EVENT_SUBMIT_BTN = "add_event_submit_btn"
    DELETE_EVENT_BTN = "delete_event_btn"
    DEL_EVENT_INDICES = "del_event_indices"
    DEL_EVENT_SUBMIT_BTN = "del_event_submit_btn"
    COMPONENT_EDITOR = "component_editor"
    DELETE_COMPONENT_BTN = "delete_component_btn"
    DEL_COMP_ACTION = "del_comp_action"
    DEL_COMP_NAME = "del_comp_name"
    DEL_MODE_COMPONENT = "del_mode_component"
    DEL_MODE_NAME = "del_mode_name"
    DEL_COMP_SUBMIT_BTN = "del_comp_submit_btn"
    ADD_COMP_ACTION = "add_comp_action"
    ADD_COMP_NAME = "add_comp_name"
    ADD_COMP_NOTES = "add_comp_notes"
    ADD_COMP_MODES_EDITOR = "add_comp_modes_editor"
    ADD_MODE_COMPONENT = "add_mode_component"
    ADD_MODE_NAME = "add_mode_name"
    ADD_MODE_WATTS = "add_mode_watts"
    ADD_MODE_IS_DEFAULT = "add_mode_is_default"
    ADD_MODE_IS_ECLIPSE = "add_mode_is_eclipse"
    ADD_COMP_SUBMIT_BTN = "add_comp_submit_btn"
    RESET_PRESET_BTN = "reset_preset_btn"
    RESET_COMPONENTS_BTN = "reset_components_btn"
    DOWNLOAD_SPACECRAFT_YAML_BTN = "download_spacecraft_yaml_btn"
    ERROR_RESET_PRESET_BTN = "error_reset_preset_btn"
    PRESET_LOAD_ERROR = "preset_load_error"
    TOAST_NOTICES = "toast_notices"
    QUIET_ORBIT_BTN = "quiet_orbit_btn"
    SAVE_RUN_BTN = "save_run_btn"
    REVERT_SCHEDULE_BTN = "revert_schedule_btn"
    CLEAR_PINNED_RUNS_BTN = "clear_pinned_runs_btn"
    CAP_IMAGING_MIN = "cap_imaging_min"
    CAP_PROCESSING_MIN = "cap_processing_min"
    CAP_DOWNLINK_MIN = "cap_downlink_min"
    CAP_MAX_PASSES = "cap_max_passes"
    VERIFY_LOAD_W = "verify_load_w"
    VERIFY_INIT_SOC = "verify_init_soc"
    COMPONENT_FORM = "component_spec_form"
    SCHEDULE_FORM = "mission_schedule_form"
    CAPACITY_FORM = "capacity_sweep_form"
    TELEMETRY_CHART = "telemetry_chart"
    COMPARE_SUMMARY_DF = "compare_summary_df"
    COMPARE_CHART = "compare_chart"
    CAPACITY_SWEEP_DF = "capacity_sweep_df"
    CAPACITY_SWEEP_CHART = "capacity_sweep_chart"
    VERIFY_DF = "verify_df"
    VERIFY_CHART = "verify_chart"


DEFAULT_SLIDER_BOUNDS: dict[str, tuple[float, float]] = {
    StateKeys.MAX_SOLAR_W: (50.0, 600.0),
    StateKeys.BATTERY_WH: (100.0, 1500.0),
    StateKeys.INITIAL_SOC: (0.0, 100.0),
    StateKeys.MIN_SOC_LIMIT: (0.0, 95.0),
    StateKeys.ALTITUDE_KM: (200.0, 2000.0),
    StateKeys.NUM_ORBITS: (1.0, 12.0),
    StateKeys.INCLINATION_DEG: (0.0, 180.0),
    StateKeys.RAAN_DEG: (0.0, 360.0),
}
