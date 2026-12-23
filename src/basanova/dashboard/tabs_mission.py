"""Dashboard sections for live schedule/component editing and multi-run comparison."""

from __future__ import annotations

import streamlit as st

from .._studio_component import mount_studio_component
from ..dashboard_helpers import comparison_summary_df, config_cache_key
from ..studio_compiler import compute_orbit_lighting_bands
from .cache import cached_comparison_figure
from .state import DASHBOARD_STATE, OrbitSidebarSettings, StateKeys


def render_schedule_section(orbit_cfg: OrbitSidebarSettings | None = None) -> None:
    """Render Section 3 (Three-Pane Component & Macro Studio) powered by CCv2."""
    base_scenario = DASHBOARD_STATE.base_scenario
    active_orbit = (
        orbit_cfg.to_orbit_spec(
            start_at=base_scenario.orbit.start_at,
            initial_true_anomaly_deg=base_scenario.orbit.initial_true_anomaly_deg,
            time_step_sec=base_scenario.orbit.time_step_sec,
        )
        if orbit_cfg is not None
        else base_scenario.orbit
    )
    orbit_context = compute_orbit_lighting_bands(active_orbit)
    with st.container(border=True):
        st.subheader("3. Spacecraft component & macro studio", icon=":material/account_tree:", anchor=False)
        st.caption(
            "Manage subsystem components and typed commands, author RTS macros with live nesting, "
            "and schedule them onto the mission ATS timeline. Click Apply & Simulate (or Ctrl+Enter) "
            "to run Basilisk."
        )
        mount_studio_component(
            key=StateKeys.STUDIO_COMPONENT,
            data={
                "presetKey": DASHBOARD_STATE.active_preset,
                "presetRevision": DASHBOARD_STATE.studio_revision,
                "workspace": DASHBOARD_STATE.studio_workspace.to_dict(),
                "orbitContext": orbit_context,
            },
            on_apply_ts_change=DASHBOARD_STATE.handle_studio_component_apply,
            on_workspace_json_change=lambda: None,
        )


def _render_compare_results() -> None:
    pinned_runs = DASHBOARD_STATE.pinned_runs
    all_labels = [label for label, _ in pinned_runs]
    filter_cols = st.columns([4, 1], vertical_alignment="bottom")
    chosen_labels = filter_cols[0].multiselect(
        "Displayed runs",
        options=all_labels,
        default=all_labels,
        filter_mode=None,
        key=StateKeys.COMPARE_DISPLAYED_RUNS,
    )
    filter_cols[1].button(
        "Clear all pinned runs",
        icon=":material/delete_sweep:",
        width="stretch",
        key=StateKeys.CLEAR_PINNED_RUNS_BTN,
        on_click=DASHBOARD_STATE.clear_pinned_runs,
    )

    filtered_runs = [(label, result) for label, result in pinned_runs if label in chosen_labels]
    if filtered_runs:
        compare_key = "|".join(
            f"{label}:{config_cache_key(result.spacecraft, result.scenario)}" for label, result in filtered_runs
        )
        with st.container(border=True):
            st.markdown("**Run summary table**")
            st.dataframe(
                comparison_summary_df(filtered_runs),
                hide_index=True,
                key=StateKeys.COMPARE_SUMMARY_DF,
                column_config={
                    "Min SoC (%)": st.column_config.ProgressColumn(
                        "Min SoC", min_value=0.0, max_value=100.0, format="%.1f%%"
                    ),
                    "Final SoC (%)": st.column_config.ProgressColumn(
                        "Final SoC", min_value=0.0, max_value=100.0, format="%.1f%%"
                    ),
                },
                alt=f"Side-by-side power and SoC summary across {len(filtered_runs)} pinned runs",
            )
        with st.container(border=True):
            st.markdown("**Overlaid battery & solar comparison**")
            st.plotly_chart(
                cached_comparison_figure(filtered_runs, compare_key, "orbits"),
                key=StateKeys.COMPARE_CHART,
                alt=f"Overlaid battery SoC and solar generation comparison across {len(filtered_runs)} pinned runs",
            )


@st.fragment
def render_compare_tab() -> None:
    """Render pinned-runs summary table and overlaid multi-run comparison plots."""
    if not DASHBOARD_STATE.pinned_runs:
        st.info(
            "Adjust parameters and click **Save run to comparison** in the sidebar to compare "
            "multiple runs side by side.",
            title="No runs pinned yet",
            icon=":material/bookmarks:",
        )
        return

    _render_compare_results()
