"""Stage 2 & Stage 3 Interactive Streamlit Dashboard + 3D Orbit Visualizer."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from .capacity import CapacitySweepResult, run_pass_capacity_sweep
from .dashboard_helpers import (
    apply_bus_overrides,
    build_updated_scenario,
    comparison_summary_df,
    component_energy_breakdown_df,
    components_to_dataframe,
    dataframe_to_component_overrides,
    dataframe_to_events,
    events_to_dataframe,
    scenario_to_yaml_string,
)
from .models import OrbitSpec, ScenarioConfig, SpacecraftConfig, load_scenario, load_spacecraft
from .plotly_charts import (
    build_capacity_sweep_figure,
    build_comparison_figure,
    build_telemetry_figure,
)
from .simulation import (
    SimulationResult,
    compute_orbit_parameters,
    find_missing_slew_warnings,
    run_simulation,
)
from .telemetry_utils import result_to_csv_bytes
from .verification import verify_constant_load_single_orbit
from .visualizer import build_realtime_visualizer_html

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_SPACECRAFT_PATH = ROOT_DIR / "configs" / "spacecraft.yaml"
SCENARIOS_DIR = ROOT_DIR / "configs" / "scenarios"

PRESET_ORDER = ["easy", "on_the_edge", "too_much", "basic"]
MAX_PINNED_RUNS = 12

ORBIT_TYPE_PRESETS: dict[str, tuple[float, float]] = {
    "equatorial": (0.0, 0.0),
    "iss": (51.6, 0.0),
    "polar_noon": (90.0, 0.0),
    "sso_dawn_dusk": (97.4, 90.0),
}


@dataclass(frozen=True)
class OrbitSidebarSettings:
    """Orbit parameters selected in the dashboard sidebar."""

    altitude_km: float
    inclination_deg: float
    raan_deg: float
    num_orbits: float
    start_at: str
    time_step_sec: float


@dataclass(frozen=True)
class SimModeSettings:
    """Solar, thermal, slew, and fault-handling modes selected in the sidebar."""

    solar_mode: str
    auto_heaters: bool
    halt_on_breach: bool
    auto_slew: bool


@dataclass(frozen=True)
class BusSizingSettings:
    """Solar array and battery sizing parameters selected in the sidebar."""

    max_solar_w: float
    battery_wh: float
    initial_soc: float
    min_soc_limit: float


@dataclass(frozen=True)
class SidebarConfig:
    """Grouped sidebar selections for the active simulation."""

    selected_preset: str
    orbit: OrbitSidebarSettings
    modes: SimModeSettings
    bus: BusSizingSettings


@dataclass(frozen=True)
class OrbitSummaryInfo:
    """Derived orbital period and sunlight/eclipse durations in minutes."""

    period_min: float
    sun_min: float
    ecl_min: float


@st.cache_data(show_spinner=False)
def _cached_load_spacecraft(path_str: str) -> SpacecraftConfig:
    return load_spacecraft(path_str)


@st.cache_data(show_spinner=False)
def _cached_load_scenario(path_str: str) -> ScenarioConfig:
    return load_scenario(path_str)


@st.cache_data(
    show_spinner=False,
    hash_funcs={SpacecraftConfig: repr, ScenarioConfig: repr},
)
def _cached_run_simulation(
    spacecraft_cfg: SpacecraftConfig,
    scenario_cfg: ScenarioConfig,
) -> SimulationResult:
    return run_simulation(spacecraft_cfg, scenario_cfg)


@st.cache_data(
    show_spinner=False,
    hash_funcs={SpacecraftConfig: repr, ScenarioConfig: repr},
)
def _cached_verify(spacecraft_cfg: SpacecraftConfig, scenario_cfg: ScenarioConfig):
    return verify_constant_load_single_orbit(spacecraft_cfg, scenario_cfg)


@st.cache_data(
    show_spinner=False,
    hash_funcs={SimulationResult: lambda _: ""},
)
def _cached_realtime_viz_html(result: SimulationResult, sim_key: str) -> str:  # pylint: disable=unused-argument
    # `sim_key` is intentionally hashed by @st.cache_data while `result` is ignored.
    return build_realtime_visualizer_html(result, include_plotlyjs=True)


def _discover_presets() -> dict[str, Path]:
    found = {p.stem: p for p in sorted(SCENARIOS_DIR.glob("*.yaml"))}
    ordered: dict[str, Path] = {}
    for key in PRESET_ORDER:
        if key in found:
            ordered[key] = found.pop(key)
    ordered.update(found)
    return ordered


def _init_session_state(base_sc: SpacecraftConfig, presets: dict[str, Path]) -> None:
    if "pinned_runs" not in st.session_state:
        st.session_state.pinned_runs = []  # list[tuple[str, SimulationResult]]
    if "active_preset" not in st.session_state:
        first_key = next(iter(presets.keys()))
        _load_preset_into_state(first_key, presets[first_key], base_sc)


def _load_preset_into_state(preset_key: str, path: Path, base_sc: SpacecraftConfig) -> None:
    scen = _cached_load_scenario(str(path))
    st.session_state.active_preset = preset_key
    st.session_state.base_scenario = scen
    st.session_state.altitude_km = float(scen.orbit.altitude_km)
    st.session_state.inclination_deg = float(scen.orbit.inclination_deg)
    st.session_state.raan_deg = float(scen.orbit.raan_deg)
    st.session_state.orbit_type = "equatorial"
    st.session_state.num_orbits = float(scen.orbit.num_orbits)
    st.session_state.start_at = (
        scen.orbit.start_at if scen.orbit.start_at in {"dawn", "noon"} else "dawn"
    )
    st.session_state.time_step_sec = float(scen.orbit.time_step_sec)
    st.session_state.solar_mode = scen.solar_mode
    st.session_state.auto_heaters = bool(scen.auto_eclipse_heaters)
    st.session_state.halt_on_breach = bool(scen.halt_on_breach)
    st.session_state.auto_slew = bool(scen.auto_slew)
    st.session_state.initial_soc = (
        float(scen.initial_soc_pct)
        if scen.initial_soc_pct is not None
        else float(base_sc.battery.default_initial_soc_pct)
    )
    st.session_state.max_solar_w = float(base_sc.solar_array.max_power_w)
    st.session_state.battery_wh = float(base_sc.battery.capacity_wh)
    st.session_state.min_soc_limit = float(base_sc.battery.min_soc_pct)
    st.session_state.events_df = events_to_dataframe(scen.events)
    st.session_state.comp_df = components_to_dataframe(base_sc)


def _on_orbit_type_change() -> None:
    choice = st.session_state.orbit_type
    if choice in ORBIT_TYPE_PRESETS:
        inc, raan = ORBIT_TYPE_PRESETS[choice]
        st.session_state.inclination_deg = inc
        st.session_state.raan_deg = raan


def _render_sidebar_preset_controls(base_sc: SpacecraftConfig, presets: dict[str, Path]) -> str:
    preset_labels = {k: k.replace("_", " ").title() for k in presets}
    selected_preset = st.selectbox(
        "Scenario Preset",
        options=list(presets.keys()),
        index=list(presets.keys()).index(st.session_state.active_preset),
        format_func=lambda k: preset_labels[k],
    )
    col_reset1, col_reset2 = st.columns(2)
    if selected_preset != st.session_state.active_preset:
        _load_preset_into_state(selected_preset, presets[selected_preset], base_sc)
        st.rerun()

    if col_reset1.button("Reset Preset", width="stretch"):
        _load_preset_into_state(selected_preset, presets[selected_preset], base_sc)
        st.rerun()

    if col_reset2.button(
        "Quiet Orbit",
        width="stretch",
        help="Clear all activities to test pure sun-pointing recovery",
    ):
        st.session_state.events_df = events_to_dataframe([])
        st.rerun()
    return selected_preset


def _render_orbit_sidebar_controls() -> OrbitSidebarSettings:
    st.subheader("Orbit & Geometry")
    altitude_km = st.slider("Orbit Altitude (km)", 200.0, 2000.0, step=25.0, key="altitude_km")
    st.selectbox(
        "Orbit Plane Preset (Stage 3)",
        options=["equatorial", "iss", "polar_noon", "sso_dawn_dusk", "custom"],
        format_func=lambda k: {
            "equatorial": "Equatorial (i=0°)",
            "iss": "Mid-Inclination ISS (i=51.6°)",
            "polar_noon": "Polar Noon-Midnight (i=90°, Ω=0°)",
            "sso_dawn_dusk": "Sun-Sync Dawn-Dusk (i=97.4°, Ω=90°)",
            "custom": "Custom Inclination / RAAN",
        }[k],
        key="orbit_type",
        on_change=_on_orbit_type_change,
    )
    inc_cols = st.columns(2)
    inclination_deg = inc_cols[0].slider("Inclination i (°)", 0.0, 110.0, step=0.5, key="inclination_deg")
    raan_deg = inc_cols[1].slider("RAAN Ω (°)", 0.0, 180.0, step=5.0, key="raan_deg")
    num_orbits = st.slider("Number of Orbits", 1.0, 12.0, step=1.0, key="num_orbits")
    time_cols = st.columns(2)
    start_at = time_cols[0].selectbox(
        "Orbit Start",
        options=["dawn", "noon"],
        format_func=lambda s: "Dawn (Sunrise)" if s == "dawn" else "Subsolar Noon",
        key="start_at",
    )
    time_step_sec = time_cols[1].selectbox("Step Size (s)", options=[2.0, 5.0, 10.0, 15.0], key="time_step_sec")
    return OrbitSidebarSettings(
        altitude_km=float(altitude_km),
        inclination_deg=float(inclination_deg),
        raan_deg=float(raan_deg),
        num_orbits=float(num_orbits),
        start_at=str(start_at),
        time_step_sec=float(time_step_sec),
    )


def _render_mode_sidebar_controls() -> SimModeSettings:
    solar_mode = st.selectbox(
        "Off-Sun Solar Array Model",
        options=["cosine_3d", "fixed_fraction", "zero_off_sun"],
        format_func=lambda m: {
            "cosine_3d": "3D Cosine Loss (Basilisk Attitude)",
            "fixed_fraction": "Fixed Fraction per Activity",
            "zero_off_sun": "Zero Power When Off-Sun (Worst Case)",
        }[m],
        key="solar_mode",
    )
    auto_heaters = st.checkbox(
        "Auto-enable Heaters in Eclipse (10 W)",
        key="auto_heaters",
    )
    halt_on_breach = st.checkbox(
        "Shut Down Bus Below Safe Limit (Dead Mode)",
        key="halt_on_breach",
        help="Disconnect solar array and zero all loads once SoC crosses below minimum limit",
    )
    auto_slew = st.checkbox(
        "Auto-Insert Transition Slews (1 min)",
        key="auto_slew",
        help="Automatically insert 1-minute slews in free schedule gaps whenever pointing changes",
    )
    return SimModeSettings(
        solar_mode=str(solar_mode),
        auto_heaters=bool(auto_heaters),
        halt_on_breach=bool(halt_on_breach),
        auto_slew=bool(auto_slew),
    )


def _render_bus_sidebar_controls() -> BusSizingSettings:
    st.subheader("Solar Array & Battery Sizing")
    max_solar_w = st.slider("Solar Array Max Power (W)", 50.0, 600.0, step=10.0, key="max_solar_w")
    battery_wh = st.slider("Battery Capacity (Wh)", 100.0, 1500.0, step=25.0, key="battery_wh")
    initial_soc = st.slider("Initial Battery SoC (%)", 5.0, 100.0, step=0.5, key="initial_soc")
    min_soc_limit = st.slider("Min Safe SoC Limit (%)", 5.0, 60.0, step=5.0, key="min_soc_limit")
    return BusSizingSettings(
        max_solar_w=float(max_solar_w),
        battery_wh=float(battery_wh),
        initial_soc=float(initial_soc),
        min_soc_limit=float(min_soc_limit),
    )


def _render_sidebar(base_sc: SpacecraftConfig, presets: dict[str, Path]) -> SidebarConfig:
    with st.sidebar:
        st.title("🛰️ EPS Controls")
        st.caption("Basilisk Astrodynamics Power Simulator")
        selected_preset = _render_sidebar_preset_controls(base_sc, presets)
        st.divider()
        orbit_cfg = _render_orbit_sidebar_controls()
        mode_cfg = _render_mode_sidebar_controls()
        st.divider()
        bus_cfg = _render_bus_sidebar_controls()

    return SidebarConfig(
        selected_preset=selected_preset,
        orbit=orbit_cfg,
        modes=mode_cfg,
        bus=bus_cfg,
    )


def _render_kpis(result: SimulationResult, active_scen: ScenarioConfig) -> None:
    s = result.summary
    st.title(f"Spacecraft Power & Orbit Mission Studio — {active_scen.name}")
    margin_per_orb = s.net_energy_generated_minus_load_wh / s.num_orbits
    if s.healthy:
        ppos_note = (
            f"Power Positive ({margin_per_orb:+.2f} Wh/orbit)"
            if s.power_positive
            else (
                f"Net Energy Deficit ({margin_per_orb:+.2f} Wh/orbit — "
                "survives window, but will eventually drain over more orbits)"
            )
        )
        st.success(
            f"**BATTERY HEALTHY (PASS)** — Lowest SoC reached: **{s.min_soc_pct:.2f}%** "
            f"(limit >= {s.min_soc_limit_pct:.0f}%). {ppos_note}."
        )
    else:
        breach_txt = (
            f"at **t = {s.first_breach_time_min:.1f} min**"
            if s.first_breach_time_min is not None
            else ""
        )
        st.error(
            f"**BATTERY LIMIT BROKEN — SPACECRAFT DEAD (FAIL)** — Crossed below {s.min_soc_limit_pct:.0f}% SoC "
            f"{breach_txt}, reaching a minimum of **{s.min_soc_pct:.2f}%**."
        )

    cols = st.columns(6)
    cols[0].metric(
        "Verdict",
        "HEALTHY" if s.healthy else "DEAD",
        delta="Power +" if s.power_positive else "Deficit",
        delta_color="normal" if s.power_positive else "inverse",
    )
    cols[1].metric(
        "Lowest SoC",
        f"{s.min_soc_pct:.2f}%",
        delta=f"{s.min_soc_pct - s.min_soc_limit_pct:+.2f}% vs limit",
    )
    cols[2].metric(
        "Final SoC",
        f"{s.final_soc_pct:.2f}%",
        delta=f"{s.net_soc_change_pct:+.2f}% vs start",
    )
    cols[3].metric(
        "Solar Generated",
        f"{s.total_energy_generated_wh:.1f} Wh",
        delta=f"avg {s.avg_solar_power_w:.1f} W",
        delta_color="off",
    )
    cols[4].metric(
        "Total Bus Load",
        f"{s.total_energy_consumed_wh:.1f} Wh",
        delta=f"avg {s.avg_load_power_w:.1f} W",
        delta_color="off",
    )
    cols[5].metric(
        "Margin / Orbit",
        f"{margin_per_orb:+.2f} Wh",
        delta=f"{s.net_energy_generated_minus_load_wh:+.1f} Wh total",
    )


def _render_pin_bar(result: SimulationResult, cfg: SidebarConfig) -> None:
    default_pin_label = (
        f"{cfg.selected_preset.replace('_', ' ').title()} | "
        f"{cfg.orbit.altitude_km:.0f}km i={cfg.orbit.inclination_deg:.0f}° | "
        f"{cfg.bus.max_solar_w:.0f}W/{cfg.bus.battery_wh:.0f}Wh | {cfg.modes.solar_mode}"
    )
    pin_cols = st.columns([3.2, 1.3, 1.0])
    run_label = pin_cols[0].text_input(
        "Run Label for Comparison",
        value=default_pin_label,
        label_visibility="collapsed",
        placeholder="Name this run to compare...",
    )
    if pin_cols[1].button("📌 Save Run to Comparison", width="stretch", type="primary"):
        if len(st.session_state.pinned_runs) >= MAX_PINNED_RUNS:
            st.warning(
                f"Comparison list reached the {MAX_PINNED_RUNS}-run limit. "
                "Clear or remove runs before saving more."
            )
        else:
            existing_names = {lbl for lbl, _ in st.session_state.pinned_runs}
            final_lbl = run_label.strip() or default_pin_label
            suffix = 2
            while final_lbl in existing_names:
                final_lbl = f"{run_label.strip()} ({suffix})"
                suffix += 1
            st.session_state.pinned_runs.append((final_lbl, result))
            st.toast(f"Saved '{final_lbl}' to Compare Runs tab!")
    pin_cols[2].info(f"Pinned Runs: **{len(st.session_state.pinned_runs)}/{MAX_PINNED_RUNS}**")


def _render_viz_tab(
    result: SimulationResult,
    active_sc: SpacecraftConfig,
    active_scen: ScenarioConfig,
    cfg: SidebarConfig,
) -> None:
    sim_key = repr((active_sc, active_scen))
    # Invalidate stale export blobs whenever the simulation configuration changes
    if st.session_state.get("viz_html_key") != sim_key:
        st.session_state.pop("viz_html_bytes", None)
    if st.session_state.get("vizard_bin_key") != sim_key:
        st.session_state.pop("vizard_bin_bytes", None)

    viz_html = _cached_realtime_viz_html(result, sim_key)
    components.html(viz_html, height=1260, scrolling=False)

    exp_cols = st.columns(2)
    if exp_cols[0].button("🌐 Prepare Standalone 3D Visualizer (.html)", width="stretch"):
        st.session_state.viz_html_bytes = viz_html.encode("utf-8")
        st.session_state.viz_html_name = (
            f"{cfg.selected_preset}_{cfg.orbit.altitude_km:.0f}km_3d_orbit.html"
        )
        st.session_state.viz_html_key = sim_key
    if "viz_html_bytes" in st.session_state:
        exp_cols[0].download_button(
            f"⬇️ Download {st.session_state.viz_html_name}",
            data=st.session_state.viz_html_bytes,
            file_name=st.session_state.viz_html_name,
            mime="text/html",
            width="stretch",
        )

    if exp_cols[1].button("🎬 Generate Basilisk Vizard Binary (.bin)", width="stretch"):
        with tempfile.TemporaryDirectory() as tmpdir:
            bin_path = Path(tmpdir) / f"{cfg.selected_preset}_vizard.bin"
            run_simulation(active_sc, active_scen, vizard_save_path=bin_path)
            st.session_state.vizard_bin_bytes = bin_path.read_bytes()
            st.session_state.vizard_bin_name = (
                f"{cfg.selected_preset}_{cfg.orbit.altitude_km:.0f}km_vizard.bin"
            )
            st.session_state.vizard_bin_key = sim_key
    if "vizard_bin_bytes" in st.session_state:
        exp_cols[1].download_button(
            f"⬇️ Download {st.session_state.vizard_bin_name}",
            data=st.session_state.vizard_bin_bytes,
            file_name=st.session_state.vizard_bin_name,
            mime="application/octet-stream",
            width="stretch",
        )


def _render_telemetry_tab(result: SimulationResult, cfg: SidebarConfig) -> None:
    ctrl_cols = st.columns([3, 1])
    x_mode = ctrl_cols[0].radio(
        "Horizontal Axis",
        options=["minutes", "orbits"],
        format_func=lambda v: (
            "Mission Elapsed Time (minutes)" if v == "minutes" else "Orbit Number"
        ),
        horizontal=True,
    )
    ctrl_cols[1].download_button(
        "⬇️ Download Telemetry CSV",
        data=result_to_csv_bytes(result),
        file_name=f"{cfg.selected_preset}_{cfg.orbit.altitude_km:.0f}km_telemetry.csv",
        mime="text/csv",
        width="stretch",
    )

    fig_tel = build_telemetry_figure(result, x_mode=x_mode)
    st.plotly_chart(fig_tel, width="stretch")

    with st.expander("Component Energy Consumption Breakdown", expanded=False):
        st.dataframe(component_energy_breakdown_df(result), width="stretch", hide_index=True)


def _render_editor_tab(
    active_sc: SpacecraftConfig,
    active_scen: ScenarioConfig,
    cfg: SidebarConfig,
    orbit_info: OrbitSummaryInfo,
) -> None:
    st.markdown(
        f"**Orbit Reference at {cfg.orbit.altitude_km:.0f} km**: Period = **`{orbit_info.period_min:.2f} min`** "
        f"| Sunlit Window = **`{orbit_info.sun_min:.1f} min/orb`** "
        f"| Eclipse Window = **`{orbit_info.ecl_min:.1f} min/orb`**"
    )
    st.caption(
        "Add, edit, or delete scheduled activities below, then click **Apply Schedule & Component Edits** "
        "to immediately re-simulate."
    )

    slew_warnings = find_missing_slew_warnings(active_sc, active_scen)
    if slew_warnings:
        warn_lines = "\n".join(f"- {w}" for w in slew_warnings)
        st.warning(
            "**Missing Transition Slews Detected** "
            "(or enable *Auto-Insert Transition Slews* in the sidebar):\n" + warn_lines
        )

    with st.form("schedule_and_components_form"):
        st.subheader("1. Mission Activity Schedule")
        edited_events_df = st.data_editor(
            st.session_state.events_df,
            num_rows="dynamic",
            width="stretch",
            hide_index=True,
            column_config={
                "orbit": st.column_config.TextColumn(
                    "Orbit ('all', '1', '1,2', 'absolute')",
                    default="all",
                    required=True,
                ),
                "start_min": st.column_config.NumberColumn(
                    "Start (min)",
                    min_value=0.0,
                    max_value=5000.0,
                    step=0.5,
                    default=10.0,
                    required=True,
                ),
                "duration_min": st.column_config.NumberColumn(
                    "Duration (min)",
                    min_value=0.1,
                    max_value=500.0,
                    step=0.5,
                    default=5.0,
                    required=True,
                ),
                "activity": st.column_config.SelectboxColumn(
                    "Activity",
                    options=list(active_sc.activities.keys()),
                    default="imaging",
                    required=True,
                ),
                "label": st.column_config.TextColumn(
                    "Label",
                    default="Custom pass",
                ),
            },
        )

        st.subheader("2. Component Power Draw Table (Watts)")
        edited_comp_df = st.data_editor(
            st.session_state.comp_df,
            num_rows="fixed",
            width="stretch",
            hide_index=True,
            disabled=["component", "mode", "is_default", "notes"],
            column_config={
                "component": st.column_config.TextColumn("Component"),
                "mode": st.column_config.TextColumn("Mode"),
                "watts": st.column_config.NumberColumn(
                    "Power Draw (W)",
                    min_value=0.0,
                    max_value=500.0,
                    step=1.0,
                ),
                "is_default": st.column_config.CheckboxColumn("Default Mode"),
                "notes": st.column_config.TextColumn("Notes"),
            },
        )

        if st.form_submit_button("🚀 Apply Schedule & Component Edits", type="primary"):
            st.session_state.events_df = edited_events_df
            st.session_state.comp_df = edited_comp_df
            st.rerun()

    st.download_button(
        "💾 Export Modified Scenario as YAML",
        data=scenario_to_yaml_string(active_scen).encode("utf-8"),
        file_name=f"{cfg.selected_preset}_custom.yaml",
        mime="text/yaml",
    )


def _render_compare_action_buttons(
    base_sc: SpacecraftConfig,
    active_sc: SpacecraftConfig,
    active_scen: ScenarioConfig,
    presets: dict[str, Path],
) -> None:
    btn_cols = st.columns(3)
    if btn_cols[0].button("📚 Load All 4 Starter Scenarios", width="stretch"):
        st.session_state.pinned_runs = []
        for p_path in presets.values():
            p_scen = _cached_load_scenario(str(p_path))
            p_res = _cached_run_simulation(base_sc, p_scen)
            st.session_state.pinned_runs.append((p_scen.name, p_res))
        st.rerun()

    if btn_cols[1].button("☀️ Compare All 3 Solar Models (Current Setup)", width="stretch"):
        for m_key, m_title in [
            ("cosine_3d", "3D Cosine Loss"),
            ("fixed_fraction", "Fixed Fraction"),
            ("zero_off_sun", "Zero Off-Sun"),
        ]:
            if len(st.session_state.pinned_runs) >= MAX_PINNED_RUNS:
                st.warning(f"Comparison limit of {MAX_PINNED_RUNS} runs reached.")
                break
            m_scen = ScenarioConfig(
                name=active_scen.name,
                description=active_scen.description,
                orbit=active_scen.orbit,
                default_activity=active_scen.default_activity,
                default_component_modes=active_scen.default_component_modes,
                initial_soc_pct=active_scen.initial_soc_pct,
                solar_mode=m_key,
                normalize_solar_distance=active_scen.normalize_solar_distance,
                auto_eclipse_heaters=active_scen.auto_eclipse_heaters,
                halt_on_breach=active_scen.halt_on_breach,
                auto_slew=active_scen.auto_slew,
                auto_slew_duration_sec=active_scen.auto_slew_duration_sec,
                activities=active_scen.activities,
                events=active_scen.events,
            )
            m_res = _cached_run_simulation(active_sc, m_scen)
            st.session_state.pinned_runs.append((f"{active_scen.name} [{m_title}]", m_res))
        st.rerun()

    if btn_cols[2].button("🗑️ Clear All Pinned Runs", width="stretch"):
        st.session_state.pinned_runs = []
        st.rerun()


def _render_compare_tab(
    base_sc: SpacecraftConfig,
    active_sc: SpacecraftConfig,
    active_scen: ScenarioConfig,
    presets: dict[str, Path],
) -> None:
    _render_compare_action_buttons(base_sc, active_sc, active_scen, presets)

    if not st.session_state.pinned_runs:
        st.info(
            "No runs pinned yet. Click **Save Run to Comparison** above, or use one of the "
            "one-click comparison buttons (**Load All 4 Starter Scenarios** / **Compare All 3 Solar Models**)."
        )
        return

    all_labels = [lbl for lbl, _ in st.session_state.pinned_runs]
    sel_cols = st.columns([3, 1])
    chosen_labels = sel_cols[0].multiselect(
        "Displayed Runs",
        options=all_labels,
        default=all_labels,
    )
    comp_x_mode = sel_cols[1].radio(
        "Compare X-Axis",
        options=["orbits", "minutes"],
        format_func=lambda v: "Orbit Number" if v == "orbits" else "Minutes",
        horizontal=True,
    )

    filtered_runs = [(lbl, r) for lbl, r in st.session_state.pinned_runs if lbl in chosen_labels]
    if filtered_runs:
        st.dataframe(comparison_summary_df(filtered_runs), width="stretch", hide_index=True)
        fig_comp = build_comparison_figure(filtered_runs, x_mode=comp_x_mode)
        st.plotly_chart(fig_comp, width="stretch")


def _render_verify_tab(active_sc: SpacecraftConfig, altitude_km: float) -> None:
    st.subheader("Closed-Form Hand Calculation vs. Basilisk Verification")
    st.markdown(
        "Sets up a **1-orbit, constant-load, continuously sun-pointing** benchmark on an "
        "equatorial orbit using your current altitude, solar array wattage, and battery capacity, "
        "and checks that Basilisk's numerical integration matches closed-form orbital equations."
    )
    v_cols = st.columns(2)
    test_load_w = v_cols[0].slider("Constant Verification Bus Load (W)", 10.0, 150.0, 50.0, 5.0)
    test_init_soc = v_cols[1].slider(
        "Verification Initial SoC (%) — pick ~50-65% to avoid 100% cap clamping",
        20.0,
        80.0,
        60.0,
        5.0,
    )

    verify_scen = ScenarioConfig(
        name="Interactive Hand-Calculation Benchmark",
        description="Single-orbit constant-load equatorial verification benchmark.",
        orbit=OrbitSpec(
            altitude_km=float(altitude_km),
            inclination_deg=0.0,
            raan_deg=0.0,
            num_orbits=1.0,
            start_at="dawn",
            time_step_sec=2.0,
        ),
        default_activity="charging",
        default_component_modes={
            name: ("high" if name == "flight_computer" else next(iter(comp.modes.keys())))
            for name, comp in active_sc.components.items()
        },
        initial_soc_pct=float(test_init_soc),
        solar_mode="cosine_3d",
        normalize_solar_distance=True,
        auto_eclipse_heaters=False,
        events=[],
    )
    watt_overrides = {
        (name, "high" if name == "flight_computer" else next(iter(comp.modes.keys()))): (
            float(test_load_w) if name == "flight_computer" else 0.0
        )
        for name, comp in active_sc.components.items()
    }
    verify_sc = apply_bus_overrides(active_sc, component_watt_overrides=watt_overrides)

    bench, bench_res = _cached_verify(verify_sc, verify_scen)
    if bench.passed:
        st.success(
            f"**VERIFICATION PASSED** — Final SoC agrees to **{bench.final_soc_diff_pct:.4f}%** "
            f"(`{bench.hand_final_soc_pct:.3f}%` hand formula vs `{bench.bsk_final_soc_pct:.3f}%` Basilisk)."
        )
    else:
        st.warning(f"Difference: {bench.final_soc_diff_pct:.4f}% SoC")

    ver_rows = [
        (
            "Energy Generated (Wh)",
            bench.hand_energy_generated_wh,
            bench.bsk_energy_generated_wh,
            bench.energy_gen_diff_wh,
        ),
        (
            "Energy Consumed (Wh)",
            bench.hand_energy_consumed_wh,
            bench.bsk_energy_consumed_wh,
            bench.energy_load_diff_wh,
        ),
        (
            "Peak Battery SoC (%)",
            bench.hand_peak_soc_pct,
            bench.bsk_peak_soc_pct,
            abs(bench.bsk_peak_soc_pct - bench.hand_peak_soc_pct),
        ),
        ("Final Battery SoC (%)", bench.hand_final_soc_pct, bench.bsk_final_soc_pct, bench.final_soc_diff_pct),
    ]
    ver_df = pd.DataFrame(
        [
            {
                "Metric": name,
                "Closed-Form Hand Formula": round(hand_val, 4),
                "Basilisk Simulation": round(bsk_val, 4),
                "Abs Difference": round(diff_val, 4),
            }
            for name, hand_val, bsk_val, diff_val in ver_rows
        ]
    )
    st.dataframe(ver_df, width="stretch", hide_index=True)
    st.plotly_chart(build_telemetry_figure(bench_res, x_mode="minutes"), width="stretch")


def _render_capacity_tab(active_sc: SpacecraftConfig, cfg: SidebarConfig) -> None:
    st.subheader("Per-Orbit Pass Capacity & Brief Questions")
    st.markdown(
        "Sweeps `0` to `N` full **Imaging + Processing + Downlink** cycles per orbit using your "
        "current sidebar spacecraft sizing, orbit geometry, solar model, and initial SoC."
    )

    cols = st.columns(4)
    imaging_min = float(cols[0].number_input("Imaging Pass (min)", 1.0, 20.0, 4.0, 0.5))
    processing_min = float(cols[1].number_input("Processing (min)", 1.0, 20.0, 5.0, 0.5))
    downlink_min = float(cols[2].number_input("Downlink Pass (min)", 1.0, 20.0, 5.0, 0.5))
    max_passes = int(cols[3].number_input("Max Passes to Test", 1, 8, 5, 1))

    cap_key = repr((active_sc, cfg, imaging_min, processing_min, downlink_min, max_passes))
    if st.session_state.get("capacity_sweep_key") != cap_key:
        st.session_state.pop("capacity_sweep_result", None)

    if st.button("🔍 Run Pass Capacity Sweep", type="primary"):
        st.session_state.capacity_sweep_result = run_pass_capacity_sweep(
            active_sc,
            altitude_km=cfg.orbit.altitude_km,
            inclination_deg=cfg.orbit.inclination_deg,
            raan_deg=cfg.orbit.raan_deg,
            solar_mode=cfg.modes.solar_mode,
            initial_soc_pct=cfg.bus.initial_soc,
            num_orbits=cfg.orbit.num_orbits,
            max_passes=max_passes,
            imaging_min=imaging_min,
            processing_min=processing_min,
            downlink_min=downlink_min,
            auto_eclipse_heaters=cfg.modes.auto_heaters,
        )
        st.session_state.capacity_sweep_key = cap_key

    sweep: CapacitySweepResult | None = st.session_state.get("capacity_sweep_result")
    if sweep is None:
        st.info("Click **Run Pass Capacity Sweep** to evaluate 0..N cycles/orbit.")
        return

    qcols = st.columns(3)
    qcols[0].metric(
        "1. Quiet Orbit Recovers?",
        "YES" if sweep.quiet_orbit_recovers else "NO",
        delta="0 passes/orbit",
        delta_color="normal" if sweep.quiet_orbit_recovers else "inverse",
    )
    qcols[1].metric(
        "2. Max Sustainable Passes",
        f"{sweep.max_sustainable_passes} / orbit",
        delta=f"Healthy in window: {sweep.max_healthy_passes}",
    )
    qcols[2].metric(
        "3. First Fatal Workload",
        f"{sweep.first_failing_passes} / orbit" if sweep.first_failing_passes is not None else "None",
        delta=f"Limit < {active_sc.battery.min_soc_pct:.0f}% SoC",
        delta_color="off",
    )

    sweep_df = pd.DataFrame(
        [
            {
                "Passes / Orbit": pt.passes_per_orbit,
                "Status": "HEALTHY" if pt.healthy else "DEAD",
                "Power Positive": "Yes" if pt.power_positive else "No",
                "Min SoC (%)": round(pt.min_soc_pct, 2),
                "Final SoC (%)": round(pt.final_soc_pct, 2),
                "Net Margin (Wh/orb)": round(pt.margin_wh_per_orbit, 2),
                "Breach Time (min)": round(pt.first_breach_time_min, 1)
                if pt.first_breach_time_min is not None
                else None,
            }
            for pt in sweep.points
        ]
    )
    st.dataframe(sweep_df, width="stretch", hide_index=True)
    st.plotly_chart(
        build_capacity_sweep_figure(sweep, min_soc_limit_pct=active_sc.battery.min_soc_pct),
        width="stretch",
    )


def _build_active_simulation(
    base_sc: SpacecraftConfig,
    cfg: SidebarConfig,
) -> tuple[SpacecraftConfig, ScenarioConfig, SimulationResult]:
    active_sc = apply_bus_overrides(
        base_sc,
        max_solar_power_w=cfg.bus.max_solar_w,
        battery_capacity_wh=cfg.bus.battery_wh,
        min_soc_pct=cfg.bus.min_soc_limit,
        component_watt_overrides=dataframe_to_component_overrides(st.session_state.comp_df),
    )
    active_events = dataframe_to_events(
        st.session_state.events_df,
        base_events=st.session_state.base_scenario.events,
    )
    active_scen = build_updated_scenario(
        st.session_state.base_scenario,
        altitude_km=cfg.orbit.altitude_km,
        inclination_deg=cfg.orbit.inclination_deg,
        raan_deg=cfg.orbit.raan_deg,
        num_orbits=cfg.orbit.num_orbits,
        start_at=cfg.orbit.start_at,
        time_step_sec=cfg.orbit.time_step_sec,
        initial_soc_pct=cfg.bus.initial_soc,
        solar_mode=cfg.modes.solar_mode,
        auto_eclipse_heaters=cfg.modes.auto_heaters,
        halt_on_breach=cfg.modes.halt_on_breach,
        auto_slew=cfg.modes.auto_slew,
        events=active_events,
    )

    try:
        result = _cached_run_simulation(active_sc, active_scen)
    except ValueError as exc:
        st.error(f"**Configuration Error:** {exc}")
        if st.button("Revert Schedule to Preset"):
            st.session_state.events_df = events_to_dataframe(
                st.session_state.base_scenario.events
            )
            st.rerun()
        st.stop()

    return active_sc, active_scen, result


def run_dashboard() -> None:
    """Render the interactive Stage 2 & Stage 3 Streamlit mission studio."""
    st.set_page_config(
        page_title="Spacecraft Power Model (Basilisk)",
        page_icon="🛰️",
        layout="wide",
    )

    base_sc = _cached_load_spacecraft(str(DEFAULT_SPACECRAFT_PATH))
    presets = _discover_presets()
    _init_session_state(base_sc, presets)

    cfg = _render_sidebar(base_sc, presets)
    active_sc, active_scen, result = _build_active_simulation(base_sc, cfg)

    _, _, _, period_sec, _ = compute_orbit_parameters(
        cfg.orbit.altitude_km,
        inclination_deg=cfg.orbit.inclination_deg,
        raan_deg=cfg.orbit.raan_deg,
    )
    period_min = period_sec / 60.0
    orbit_info = OrbitSummaryInfo(
        period_min=period_min,
        sun_min=result.summary.sunlight_fraction * period_min,
        ecl_min=result.summary.eclipse_duration_min_per_orbit,
    )
    st.sidebar.caption(
        f"Simulated Sunlight: **{orbit_info.sun_min:.1f} min/orb** "
        f"({result.summary.sunlight_fraction * 100:.1f}%) | "
        f"Eclipse: **{orbit_info.ecl_min:.1f} min/orb**"
    )

    _render_kpis(result, active_scen)
    _render_pin_bar(result, cfg)

    tabs = st.tabs(
        [
            "🌍 3D Orbit & Attitude Visualizer",
            "📈 Telemetry & Power Plots",
            "🛠️ Edit Schedule & Components",
            f"⚖️ Compare Runs ({len(st.session_state.pinned_runs)})",
            "📊 Capacity Sweep",
            "✅ Hand-Calc Verification",
        ]
    )

    with tabs[0]:
        _render_viz_tab(result, active_sc, active_scen, cfg)
    with tabs[1]:
        _render_telemetry_tab(result, cfg)
    with tabs[2]:
        _render_editor_tab(active_sc, active_scen, cfg, orbit_info)
    with tabs[3]:
        _render_compare_tab(base_sc, active_sc, active_scen, presets)
    with tabs[4]:
        _render_capacity_tab(active_sc, cfg)
    with tabs[5]:
        _render_verify_tab(active_sc, cfg.orbit.altitude_km)
