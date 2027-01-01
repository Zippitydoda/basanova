"""Mission-level Streamlit session-state facade (presets, orbit, schedule, notices, and runs)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from ...capacity import CapacitySweepResult
from ...dashboard_helpers import components_to_dataframe, events_to_dataframe
from ...models import ScenarioConfig, SpacecraftConfig
from ...results import SimulationResult
from ..cache import cached_load_scenario
from .keys import (
    DEFAULT_SLIDER_BOUNDS,
    MAX_PIN_LABEL_CHARS,
    MAX_PINNED_RUNS,
    ORBIT_TYPE_PRESETS,
    StateKeys,
    detect_orbit_type,
)


class DashboardState:  # pylint: disable=too-many-public-methods
    """Typed facade encapsulating all mission-level Streamlit session_state reads and mutations."""

    @property
    def active_preset(self) -> str:
        """Return currently loaded starter preset key."""
        return str(st.session_state[StateKeys.ACTIVE_PRESET])

    @property
    def base_scenario(self) -> ScenarioConfig:
        """Return the base ScenarioConfig backing editor overrides."""
        scenario: ScenarioConfig = st.session_state[StateKeys.BASE_SCENARIO]
        return scenario

    @property
    def events_df(self) -> pd.DataFrame:
        """Return editable scheduled-events DataFrame."""
        df: pd.DataFrame = st.session_state[StateKeys.EVENTS_DF]
        return df

    @property
    def comp_df(self) -> pd.DataFrame:
        """Return editable component-specification DataFrame."""
        df: pd.DataFrame = st.session_state[StateKeys.COMP_DF]
        return df

    @property
    def pinned_runs(self) -> list[tuple[str, SimulationResult]]:
        """Return list of saved ``(label, SimulationResult)`` comparison runs."""
        runs: list[tuple[str, SimulationResult]] = st.session_state[StateKeys.PINNED_RUNS]
        return runs

    def init_if_needed(self, base_spacecraft: SpacecraftConfig, presets: dict[str, Path]) -> None:
        """Initialize required session_state entries on first render."""
        st.session_state.setdefault(StateKeys.PINNED_RUNS, [])
        if StateKeys.ACTIVE_PRESET in st.session_state:
            return
        if not presets:
            raise OSError("No scenario YAML files found in configs/scenarios/.")

        first_error: tuple[str, Exception] | None = None
        for preset_key, preset_path in presets.items():
            try:
                self.load_preset(preset_key, preset_path, base_spacecraft)
                if first_error is not None:
                    st.session_state[StateKeys.PRESET_LOAD_ERROR] = first_error[0]
                return
            except (ValueError, OSError) as exc:
                if first_error is None:
                    first_error = (f"Could not load scenario '{preset_path.name}': {exc}", exc)
        assert first_error is not None
        raise first_error[1]

    def pop_preset_error(self) -> str | None:
        """Return and clear any pending preset-load error message."""
        err: str | None = st.session_state.pop(StateKeys.PRESET_LOAD_ERROR, None)
        return err

    def push_notice(self, message: str) -> None:
        """Queue a confirmation toast message that survives ``st.rerun()``."""
        notices: list[str] = list(st.session_state.get(StateKeys.TOAST_NOTICES, []))
        notices.append(message)
        st.session_state[StateKeys.TOAST_NOTICES] = notices

    def pop_notices(self) -> list[str]:
        """Return and clear any queued confirmation toast messages."""
        notices: list[str] = st.session_state.pop(StateKeys.TOAST_NOTICES, [])
        return notices

    def load_preset(self, preset_key: str, path: Path, base_spacecraft: SpacecraftConfig) -> None:
        """Populate session_state from a selected scenario YAML file."""
        scenario = cached_load_scenario(str(path))
        inc_deg = float(scenario.orbit.inclination_deg)
        raan_deg = float(scenario.orbit.raan_deg) % 360.0
        if abs(raan_deg - 360.0) < 1e-9:
            raan_deg = 0.0
        st.session_state[StateKeys.ACTIVE_PRESET] = preset_key
        st.session_state[StateKeys.PRESET_SELECTOR] = preset_key
        st.session_state[StateKeys.BASE_SCENARIO] = scenario
        st.session_state[StateKeys.ALTITUDE_KM] = float(scenario.orbit.altitude_km)
        st.session_state[StateKeys.INCLINATION_DEG] = inc_deg
        st.session_state[StateKeys.RAAN_DEG] = raan_deg
        st.session_state[StateKeys.LAST_ORBIT_ANGLES] = (inc_deg, raan_deg)
        st.session_state[StateKeys.ORBIT_TYPE] = detect_orbit_type(inc_deg, raan_deg)
        st.session_state[StateKeys.NUM_ORBITS] = float(scenario.orbit.num_orbits)
        st.session_state[StateKeys.INITIAL_SOC] = (
            float(scenario.initial_soc_pct)
            if scenario.initial_soc_pct is not None
            else float(base_spacecraft.battery.default_initial_soc_pct)
        )
        st.session_state[StateKeys.MAX_SOLAR_W] = float(base_spacecraft.solar_array.max_power_w)
        st.session_state[StateKeys.BATTERY_WH] = float(base_spacecraft.battery.capacity_wh)
        st.session_state[StateKeys.MIN_SOC_LIMIT] = float(base_spacecraft.battery.min_soc_pct)
        st.session_state[StateKeys.PRESET_BOUNDS] = {
            key: (min(d_lo, float(st.session_state[key])), max(d_hi, float(st.session_state[key])))
            for key, (d_lo, d_hi) in DEFAULT_SLIDER_BOUNDS.items()
        }
        st.session_state[StateKeys.EVENTS_DF] = events_to_dataframe(scenario.events)
        st.session_state.pop(StateKeys.SCHEDULE_ERROR, None)
        st.session_state[StateKeys.CLEAR_SCHEDULE_EDITOR] = True
        if StateKeys.COMP_DF not in st.session_state:
            st.session_state[StateKeys.COMP_DF] = components_to_dataframe(base_spacecraft)
        st.session_state.pop(StateKeys.PRESET_LOAD_ERROR, None)

    def slider_bounds(self, key: str) -> tuple[float, float]:
        """Return ``(min_value, max_value)`` expanded to fit both preset and current session value."""
        preset_bounds: dict[str, tuple[float, float]] = st.session_state.get(StateKeys.PRESET_BOUNDS, {})
        lo, hi = preset_bounds.get(key, DEFAULT_SLIDER_BOUNDS[key])
        if key in st.session_state:
            cur = float(st.session_state[key])
            lo = min(lo, cur)
            hi = max(hi, cur)
        return float(lo), float(hi)

    def select_preset(
        self,
        base_spacecraft: SpacecraftConfig,
        presets: dict[str, Path],
        *,
        use_selector: bool = False,
    ) -> None:
        """Reload either the dropdown-selected preset or the currently active preset."""
        target = str(
            st.session_state[StateKeys.PRESET_SELECTOR] if use_selector else self.active_preset
        )
        if target in presets:
            try:
                self.load_preset(target, presets[target], base_spacecraft)
            except (ValueError, OSError) as exc:
                st.session_state[StateKeys.PRESET_LOAD_ERROR] = (
                    f"Could not load scenario '{presets[target].name}': {exc}"
                )
                if StateKeys.ACTIVE_PRESET in st.session_state:
                    st.session_state[StateKeys.PRESET_SELECTOR] = self.active_preset

    @property
    def schedule_error(self) -> str | None:
        """Return the current inline validation error for Section 5, if any."""
        err: str | None = st.session_state.get(StateKeys.SCHEDULE_ERROR)
        return err

    def set_schedule_error(self, message: str | None) -> None:
        """Record or clear the inline validation error for Section 5."""
        if message is None:
            st.session_state.pop(StateKeys.SCHEDULE_ERROR, None)
        else:
            st.session_state[StateKeys.SCHEDULE_ERROR] = message

    @property
    def schedule_editor_key(self) -> str:
        """Return the versioned widget key for Section 5's schedule data_editor."""
        version = int(st.session_state.get(StateKeys.SCHEDULE_EDITOR_VERSION, 0))
        return StateKeys.SCHEDULE_EDITOR if version == 0 else f"{StateKeys.SCHEDULE_EDITOR}_{version}"

    def prepare_schedule_editor(self) -> None:
        """Force a clean schedule data-editor remount if a programmatic update/reset occurred."""
        if st.session_state.pop(StateKeys.CLEAR_SCHEDULE_EDITOR, False):
            st.session_state.pop(self.schedule_editor_key, None)
            version = int(st.session_state.get(StateKeys.SCHEDULE_EDITOR_VERSION, 0)) + 1
            st.session_state[StateKeys.SCHEDULE_EDITOR_VERSION] = version

    def update_schedule(
        self,
        events_df: Any,
        comp_df: Any | None = None,
        *,
        rerun: bool = False,
    ) -> None:
        """Replace schedule (and optionally component) tables in session_state."""
        st.session_state[StateKeys.EVENTS_DF] = events_df
        st.session_state.pop(StateKeys.SCHEDULE_ERROR, None)
        st.session_state[StateKeys.CLEAR_SCHEDULE_EDITOR] = True
        if comp_df is not None:
            st.session_state[StateKeys.COMP_DF] = comp_df
        if rerun:
            st.rerun()

    def apply_orbit_preset(self) -> None:
        """Apply inclination and RAAN from the selected orbit plane preset."""
        choice = st.session_state[StateKeys.ORBIT_TYPE]
        if choice in ORBIT_TYPE_PRESETS:
            inc_deg, raan_deg = ORBIT_TYPE_PRESETS[choice]
            st.session_state[StateKeys.INCLINATION_DEG] = inc_deg
            st.session_state[StateKeys.RAAN_DEG] = raan_deg
            st.session_state[StateKeys.LAST_ORBIT_ANGLES] = (float(inc_deg), float(raan_deg))

    def sync_orbit_type_from_angles(self) -> None:
        """Switch orbit plane preset to matching preset or 'custom' when sliders move."""
        current_angles = (
            float(st.session_state[StateKeys.INCLINATION_DEG]),
            float(st.session_state[StateKeys.RAAN_DEG]),
        )
        last_angles = st.session_state.get(StateKeys.LAST_ORBIT_ANGLES)
        if last_angles is None:
            st.session_state[StateKeys.LAST_ORBIT_ANGLES] = current_angles
        elif (
            abs(current_angles[0] - last_angles[0]) > 1e-6
            or abs(current_angles[1] - last_angles[1]) > 1e-6
        ):
            st.session_state[StateKeys.LAST_ORBIT_ANGLES] = current_angles
            st.session_state[StateKeys.ORBIT_TYPE] = detect_orbit_type(current_angles[0], current_angles[1])

    def sync_default_pin_label(self, default_label: str) -> None:
        """Update auto-populated pin run label whenever active simulation settings change."""
        if st.session_state.get(StateKeys.PIN_LABEL_SOURCE) != default_label:
            st.session_state[StateKeys.PIN_LABEL_SOURCE] = default_label
            st.session_state[StateKeys.PIN_RUN_LABEL] = default_label

    def pin_run(self, run_label: str, default_label: str, result: SimulationResult) -> str | None:
        """Append ``result`` under a unique label unless at MAX_PINNED_RUNS; return final label or None."""
        if len(self.pinned_runs) >= MAX_PINNED_RUNS:
            return None
        existing_names = {label for label, _ in self.pinned_runs}
        base_label = run_label.strip()[:MAX_PIN_LABEL_CHARS] or default_label[:MAX_PIN_LABEL_CHARS]
        final_label = base_label
        suffix = 2
        while final_label in existing_names:
            final_label = f"{base_label} ({suffix})"
            suffix += 1
        self.pinned_runs.append((final_label, result))
        st.session_state.pop(StateKeys.COMPARE_DISPLAYED_RUNS, None)
        return final_label

    def clear_pinned_runs(self) -> None:
        """Clear all pinned comparison runs and displayed filter state."""
        st.session_state[StateKeys.PINNED_RUNS] = []
        st.session_state.pop(StateKeys.COMPARE_DISPLAYED_RUNS, None)

    def capacity_sweep_state(
        self,
        cache_key: str,
        result: CapacitySweepResult | None = None,
    ) -> CapacitySweepResult | None:
        """Invalidate stale capacity sweeps on key change and optionally store a new result."""
        if st.session_state.get(StateKeys.CAPACITY_SWEEP_KEY) != cache_key:
            st.session_state.pop(StateKeys.CAPACITY_SWEEP_RESULT, None)
        if result is not None:
            st.session_state[StateKeys.CAPACITY_SWEEP_RESULT] = result
            st.session_state[StateKeys.CAPACITY_SWEEP_KEY] = cache_key
        stored: CapacitySweepResult | None = st.session_state.get(StateKeys.CAPACITY_SWEEP_RESULT)
        return stored


DASHBOARD_STATE = DashboardState()
