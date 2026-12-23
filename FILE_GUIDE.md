# B.A.S.A. Nova — Detailed File Guide

This document describes the purpose, responsibilities, and key components of every tracked file in the **B.A.S.A. Nova** (`basanova`) spacecraft electrical power system (EPS) simulator.

---

## Architectural Overview

The codebase is organized into strict, acyclic layers (enforced by automated tests in `tests/unit/test_architecture.py`):

1. **Pure-Python Domain & Math Layer** (`constants.py`, `paths.py`, `models.py`, `results.py`, `kinematics.py`, `schedule.py`, `telemetry_utils.py`, `dashboard_helpers.py`) — Zero imports of Basilisk, Streamlit, Plotly, or Matplotlib.
2. **Basilisk Simulation & Analysis Layer** (`controller.py`, `simulation.py`, `verification.py`, `capacity.py`, `cli.py`) — Only `controller.py` and `simulation.py` import Basilisk at module level; `basanova`, `capacity.py`, `verification.py`, and `cli.py` lazy-import `simulation.py` only when actually executing a run.
3. **Visualization & Plotting Layer** (`plotting.py`, `plotly_charts.py`, `visualizer.py`, `_viz_player.py`, `_visualizer_template.py`, `assets/visualizer/`) — Consumes `SimulationResult` objects to render Matplotlib PNGs, Plotly charts, or a self-contained offline HTML5 Canvas 3D/2D orbit cockpit.
4. **Interactive Streamlit UI Layer** (`src/basanova/dashboard/*`, `app.py`) — Modular Mission Studio where all `st.session_state` access is encapsulated inside `state.py` and all `@st.cache_data` wrappers live in `cache.py`.

---

## 1. Root Entry Points, Packaging & Project Config

| File | What It Does |
| :--- | :--- |
| `app.py` | Root Streamlit entry point (`streamlit run app.py`). Calls `basanova.dashboard.run_dashboard()` to launch the interactive Mission Studio web app. |
| `run_power_sim.py` | Root CLI entry point (`python run_power_sim.py ...`). Delegates directly to `basanova.cli.main()` for running scenarios, `--verify`, and `--capacity-sweep` from the terminal. |
| `pyproject.toml` | Package build and tooling configuration (`setuptools`, `src/` layout). Declares core dependencies (`bsk>=2.10,<3.0`, `numpy`, `pyyaml`), optional `[ui]` (`matplotlib`, `pandas`, `plotly`, `streamlit`) and `[dev]` (`pytest`, `pylint`, `mypy`) extras, the `basanova` console script, visualizer package-data assets, and settings for Pytest, Pylint (120-char lines), and Mypy. |
| `constraints.txt` | Cross-platform pinned versions for direct dependencies (`pip install -c constraints.txt -e ".[ui,dev]"`) without OS-specific packages. |
| `requirements.txt` | Non-editable `.[ui]` dependency specification used by Streamlit Community Cloud to install `basanova` along with its UI extras and static visualizer assets from GitHub. |
| `.python-version` | Pins the target Python version (`3.13`) for `uv`, `pyenv`, and GitHub Actions CI (Basilisk currently supports Python 3.10–3.14). |
| `.gitignore` | Excludes local virtual environments (`.venv/`), Python bytecode (`__pycache__/`, `*.py[cod]`), build/packaging outputs (`*.egg-info/`, `build/`, `dist/`), test/type caches, generated `outputs/`, and logs from Git. |
| `.streamlit/config.toml` | Streamlit runtime and visual theme configuration: disables usage stats, enables static serving, and defines the dual light/dark Geist typography, spacing, and color palettes. |
| `.github/workflows/ci.yml` | GitHub Actions CI pipeline triggered on pushes and pull requests to `main`. Installs `.[ui,dev]` on `ubuntu-latest` (Python from `.python-version`) and runs `pylint` (`10.00/10`), `mypy`, and `pytest -v`. |
| `.agents/skills.json` | Configuration metadata referencing local agent skills used during development. |
| `README.md` | Top-level project documentation: architecture summary, installation, local dashboard & Streamlit Community Cloud deployment steps, CLI examples, scenario table, project structure, and physics equations/assumptions. |
| `FILE_GUIDE.md` | This file-by-file architectural guide describing every tracked file, its responsibilities, and layer boundaries. |
| `PROJECT_BRIEF.md` | Original project brief and requirements specification that guided feature scope and modeling goals. |
| `LICENSE` | Full Apache License, Version 2.0 text governing use, modification, and redistribution of the repository. |

---

## 2. Spacecraft & Mission YAML Configurations (`configs/`)

All spacecraft hardware models and mission timelines are data-driven—new buses or missions can be added without modifying Python code.

| File | What It Does |
| :--- | :--- |
| `configs/spacecraft.yaml` | Baseline spacecraft bus definition (**EarthScout-100**, 100 kg): defines the 200 W solar array and body-frame panel normal, camera/antenna boresight unit vectors, 500 Wh battery with 30% minimum safe SoC limit, 8 onboard components (`flight_computer`, `reaction_wheels`, `star_tracker`, `gps_receiver`, `camera`, `data_processor`, `radio`, `heaters`) with per-mode wattages and automatic eclipse heater mode, plus reusable activity templates (`charging`, `warmup`, `slew_slow`, `slew_fast`, `imaging`, `processing`, `downlinking`). |
| `configs/scenarios/basic.yaml` | 1-orbit, constant 50 W load, sun-pointing equatorial verification scenario starting at 60% SoC with `auto_eclipse_heaters: false`. Used by `--verify` to validate Basilisk against exact closed-form orbital equations. |
| `configs/scenarios/easy.yaml` | Nominal healthy 5-orbit mission from 80% SoC (1 warmup, imaging, processing, and downlink pass per orbit). Easily stays power-positive and recharges to 100% SoC every orbit. |
| `configs/scenarios/on_the_edge.yaml` | Tight-margin 5-orbit mission from 31.5% SoC with 3 daytime imaging/processing passes, 1 daytime downlink, and 2 eclipse downlinks per orbit—skims just above the 30% SoC survival floor. |
| `configs/scenarios/too_much.yaml` | Overloaded 6-orbit failure scenario from 80% SoC with heavy off-sun swaths and night downlinks/processing that drain the battery below the 30% survival threshold. |

---

## 3. Core Pure-Python Library (`src/basanova/`)

These modules define data schemas, math, timeline expansion, and pure data transforms without requiring Basilisk or UI frameworks at import time.

| File | What It Does |
| :--- | :--- |
| `src/basanova/__init__.py` | Public library facade exposing config models (`SpacecraftConfig`, `ScenarioConfig`, `load_spacecraft`, `load_scenario`), result schemas (`SimulationResult`, `SimulationSummary`, `SimulationOverrides`), and PEP 562 lazy-loaded entry points (`run_simulation`, `verify_constant_load_single_orbit`, `run_pass_capacity_sweep`) so importing `basanova` never eagerly loads Basilisk. |
| `src/basanova/__main__.py` | Enables running the CLI as a Python module (`python -m basanova`) by invoking `basanova.cli.main()`. |
| `src/basanova/constants.py` | Single source of truth for Earth and solar physical constants (`REQ_EARTH_KM`, `REQ_EARTH_M`, `MU_EARTH_M3_S2`, `AU_M`, `SOLAR_FLUX_EARTH_W_M2`, `ECLIPSE_SHADOW_THRESHOLD`), circular orbital parameter calculation (`compute_orbit_parameters` for radius, Kepler period, and dawn/noon/angle true anomaly), and orbit-selector interval expansion (`iter_event_intervals`). |
| `src/basanova/paths.py` | Wheel-safe path resolution for `configs/` (`resolve_configs_dir`, `default_spacecraft_path`, `scenarios_dir`). Checks `BASANOVA_CONFIG_DIR` env var first, then `Path.cwd() / "configs"`, then the repository root fallback. |
| `src/basanova/models.py` | Frozen dataclasses for spacecraft and scenario schemas (`SolarArraySpec`, `GeometrySpec`, `BatterySpec`, `ComponentSpec`, `ActivityTemplate`, `SpacecraftConfig`, `OrbitSpec`, `ScheduledEvent`, `ScenarioConfig`), YAML/JSON loaders (`load_spacecraft`, `load_scenario`), YAML 1.1 `on`/`off` boolean key normalization, unit-vector normalization, and strict validation (including step-count DoS guard and overlapping-event rejection). |
| `src/basanova/results.py` | Pure-NumPy simulation data contracts: `ResolvedEvent` (expanded time-ordered activity window with target position and slew boundary DCMs), `SimulationOverrides` (optional runtime overrides for orbit/SoC), `SimulationSummary` (KPIs, energy totals, power-positive flag, healthy/breach verdict), and `SimulationResult` (full time-series telemetry arrays + summary). |
| `src/basanova/kinematics.py` | Pure-NumPy 3D attitude math (matching Basilisk's `RigidBodyKinematics` conventions without importing Basilisk): vector normalization, TRIAD pointing DCMs (`triad_dcm_BN`), off-Sun tilt DCMs (`off_sun_dcm_BN`), DCM↔quaternion↔MRP conversions (`dcm_to_quat`, `quat_to_mrp`, `mrp_to_dcm`, `dcm_to_mrp`), rest-to-rest cubic smoothstep quaternion SLERP (`slerp_quat`, `smoothstep`, `slerp_dcm_to_mrp`), circular inertial positions (`circular_position_N`), and surface ground-point coordinates (`ground_point_N`). |
| `src/basanova/schedule.py` | Pure-Python mission timeline expansion (`expand_events`). Converts `ScheduledEvent` rules across orbits into concrete `ResolvedEvent` windows, resolves boresight vectors (`resolve_boresight_B`) and desired pointing DCMs (`compute_pointing_dcm` via `PointingRequest`), places ground targets at explicit lon/lat or pass-midpoint sub-satellite points, and attaches exact entry/exit boundary DCMs to explicit slew events. |
| `src/basanova/studio_models.py` | Pure-Python immutable schema contracts for the Three-Pane Component & Macro Studio (`CommandParameterSpec`, `CommandPowerEffect`, `CommandPointingEffect`, `CommandSpec`, `StudioComponentSpec`, `MacroStepSpec`, `MacroSpec`, `TimelinePlacementSpec`, `StudioWorkspace`). |
| `src/basanova/studio_seed.py` | Declarative EarthScout-100 subsystem/APID/command catalog (`seed_studio_components`) and contiguous RTS pass-chain preset seeding (`build_studio_workspace`, grouping back-to-back phases into multi-step macros with chronological `Δt` delays). |
| `src/basanova/studio_compiler.py` | Pure-Python validation engine (`validate_studio_workspace`, DFS cycle detection, parameter bounds, conflict warnings), unified `scope_end` piecewise Basilisk compiler (`compile_studio_workspace` with hybrid latching + bounded auto-revert and frozen midpoint ground targets), sunlit/eclipse lighting bands (`compute_orbit_lighting_bands`), and exporters (`export_studio_json`, `export_flight_seq`, reloadable `export_basanova_yaml`). |
| `src/basanova/telemetry_utils.py` | Shared color palettes (`ACTIVITY_COLORS`, `DYNAMIC_ACTIVITY_PALETTE`, `activity_color`, `COMPONENT_PALETTE`, `COMPARISON_PALETTE`) and pure telemetry helpers: contiguous boolean span extraction (`find_true_spans`), activity run-length encoding (`iter_activity_segments`), post-breach dead mask (`dead_mask_for_result`), user-facing activity labels with standby mapping in eclipse (`display_activity_label`, `display_activity_series`), endpoint-preserving segment decimation (`decimate_segment_indices`), and boresight-based surface pin collection (`collect_surface_target_points_km`). |
| `src/basanova/dashboard_helpers.py` | Pure-Python/Pandas data transforms bridging config dataclasses and Streamlit tables (no `streamlit` import): deterministic order-independent cache keys (`config_cache_key`), immutable bus/component wattage overrides (`apply_bus_overrides`), lossless schedule DataFrame round-trips (`events_to_dataframe`, `dataframe_to_events`), component table transforms (`components_to_dataframe`, `dataframe_to_component_overrides`), scenario updates (`ScenarioUpdate`, `build_updated_scenario`), and side-by-side comparison summaries (`comparison_summary_df`). |

---

## 4. Basilisk Simulation, Analysis & CLI (`src/basanova/`)

| File | What It Does |
| :--- | :--- |
| `src/basanova/controller.py` | Defines `MissionActivityController` (a Basilisk `sysModel.SysModel`) plus its typed config/message/log structs (`ControllerConfig`, `ControllerMessages`, `ControllerLogs`). At each simulation timestep, determines the active event, computes the commanded attitude MRP (`sigma_BN`) via `schedule.py` / `kinematics.py`, writes attitude messages for `SimpleSolarPanel`, applies automatic eclipse heater overrides unless explicitly overridden, commands every `SimplePowerSink`, and logs per-step telemetry. |
| `src/basanova/simulation.py` | Core Basilisk simulation engine (`run_simulation`). Merges `SimulationOverrides`, validates configs, expands the schedule, builds the Basilisk process/task (`Spacecraft`, Earth point-mass gravity, fixed 1 AU Sun, conical `Eclipse`, `MissionActivityController`, `SimpleSolarPanel`, one `SimplePowerSink` per component, and `SimpleBattery`), executes the simulation, integrates energy totals, evaluates battery health/power-positivity, and packages the output into a `SimulationResult`. |
| `src/basanova/verification.py` | Closed-form analytical verification module. Validates constant-load equatorial dawn-start assumptions, builds synthetic constant-load verification configs (`build_constant_load_benchmark_configs`), runs Basilisk via lazy import (`verify_constant_load_single_orbit`), compares generated/consumed energy and peak/final SoC against cylindrical-shadow hand equations (`HandCalcBenchmark`) with multi-metric pass gating across final SoC, peak SoC, generated Wh, and consumed Wh, and formats tabular summaries (`verification_summary_rows`, `format_verification_report`). |
| `src/basanova/capacity.py` | Per-orbit pass-capacity sweep engine (`run_pass_capacity_sweep`). Defines `PassActivityNames`, `PassTimingSpec` (including `cycle_duration_min`), `ORBIT_CYCLE_MARGIN_MIN` / `usable_orbit_min`, `CapacitySweepConfig`, `PassSweepPoint`, and `CapacitySweepResult`. Generates evenly spaced slew+imaging+processing+downlink cycles (`build_pass_cycle_events`), simulates `0..max_passes` via lazy `run_simulation`, identifies quiet-orbit recovery, maximum sustainable passes, and first fatal workload, and formats CLI reports (`format_capacity_sweep_report`). |
| `src/basanova/cli.py` | Full command-line interface (`build_parser`, `format_summary_report`, `main`). Supports single/multi-scenario simulation with orbit/SoC `SimulationOverrides`, opt-in `--fail-on-breach` exit-code gating (exit `1` on `DEAD`), `--verify`, `--capacity-sweep` (with optional single `--scenario` baseline inheritance), and PNG export. Lazily imports both `simulation.py` and `plotting.py` so CLI help/parsing works without loading Basilisk or Matplotlib. |

---

## 5. Visualization, Plotting & Canvas Assets (`src/basanova/`)

| File | What It Does |
| :--- | :--- |
| `src/basanova/plotting.py` | Static Matplotlib export module for the CLI (`plot_simulation_result` 4-panel telemetry PNG and `plot_scenario_comparison` multi-scenario overlay PNG) with eclipse shading, orbit dividers, breach markers, and stacked component load breakdowns. |
| `src/basanova/plotly_charts.py` | Interactive Plotly figure builders for the web dashboard: 3-panel telemetry (`build_telemetry_figure` with endpoint/extrema-preserving decimation), multi-run comparison (`build_comparison_figure`), and 2-panel pass-capacity sweep (`build_capacity_sweep_figure`). |
| `src/basanova/visualizer.py` | Thin public facade exposing `build_realtime_visualizer_html` and `VIZ_ACTIVITY_COLORS` for the decoupled HTML5 Canvas 3D/2D orbit cockpit (zero Plotly dependency). |
| `src/basanova/_viz_player.py` | Serializes a `SimulationResult` into typed JSON payloads (`OrbitSegmentPayload`, `Track2dPoint`, `RealtimeFramePayload`, `ScenePayload`, `MetaPayload`) with script-safe XSS escaping (`_safe_json_for_script`), per-orbit trajectory segments, boresight-classified surface pins and beam colors, and subsampled telemetry frames. |
| `src/basanova/_visualizer_template.py` | Loads and caches the static HTML/CSS/JS visualizer assets via `importlib.resources` (`_load_assembled_template`), concatenating the 4 JS files in fixed order (`state_and_hud.js` → `renderer_3d.js` → `renderer_2d.js` → `controls.js`) inside one IIFE, and injects serialized JSON payloads in a single safe regex pass (`render_realtime_html`). |
| `src/basanova/assets/visualizer/template.html` | Self-contained HTML5 document shell defining the 3D cockpit canvas, 6-card telemetry HUD, docked playback controls, and toggleable 2D map container. |
| `src/basanova/assets/visualizer/styles.css` | Dark-themed responsive styling for the Canvas 3D/2D cockpit, floating corner zoom controls, activity legend chips, telemetry HUD cards, and playback bar. |
| `src/basanova/assets/visualizer/js/state_and_hud.js` | Browser player state initialization (`SCENE`, `FRAMES`, `META`, camera state), dynamic legend construction, DPR-aware canvas resizing, HUD DOM updates (using `.textContent` only), and linear frame interpolation (`sampleFrameAtTime`). |
| `src/basanova/assets/visualizer/js/renderer_3d.js` | Custom lightweight 3D-to-2D software projection renderer on HTML5 `<canvas>`: draws Earth globe with day/night shading, umbra shadow cylinder, sunbeam rays, per-orbit activity-colored trajectory segments, imaging/ground-station pins, spacecraft marker, solar panel normal vector, and target/downlink beam. |
| `src/basanova/assets/visualizer/js/renderer_2d.js` | Draws the companion 2D map canvas containing side-by-side Ecliptic Plane (X–Y) and Sub-Satellite Ground Track (Inertial Lon vs. Lat) projections filtered to the active orbit. |
| `src/basanova/assets/visualizer/js/controls.js` | Wires interactive playback (`requestAnimationFrame` loop that stops cleanly at the final frame and replays from `t=0` on Play), speed selector, time scrubber, 2D map toggle, pointer drag orbit rotation, and `Ctrl+scroll` / button zoom controls. |
| `src/basanova/_studio_component.py` | Streamlit Custom Components v2 loader (`st.components.v2.component`) bundling the offline HTML/CSS/JS assets for the Three-Pane Spacecraft Component & Macro Studio with Shadow DOM style isolation. |
| `src/basanova/assets/studio/` | Self-contained HTML/CSS/JS assets (`template.html`, `styles.css`, and `js/*.js`) implementing the searchable subsystem component tree, `+ Add/Edit Component` drawer, RTS vertical block sequencer with `T+` gutter & `/` command palette, ATS dual-UTC/Orbit swimlane timeline, typed Inspector, and live JSON/`.seq`/YAML output tabs. |

---

## 6. Interactive Streamlit Mission Studio (`src/basanova/dashboard/`)

| File | What It Does |
| :--- | :--- |
| `src/basanova/dashboard/__init__.py` | Thin public package facade re-exporting `run_dashboard` and view label constants (`VISUAL_VIZ`, `VISUAL_TELEMETRY`, `ANALYSIS_COMPARE`, `ANALYSIS_CAPACITY`, `ANALYSIS_VERIFY`) from `layout.py`. |
| `src/basanova/dashboard/layout.py` | Top-level page orchestration (`run_dashboard`): configures page layout, wraps startup/simulation execution in `(ValueError, RuntimeError, OSError)` `st.error`/`st.stop` recovery boundaries (`build_active_simulation`) with schedule-revert and preset-reset actions, renders mission badges and 6 sparkline KPI cards (`_render_kpis`), switches between 3D visualizer and Plotly telemetry, and mounts the lazy `Analysis & verification` drawer (`_render_analysis_drawer`). |
| `src/basanova/dashboard/cache.py` | Centralizes all `@st.cache_data` wrappers (`cached_load_spacecraft`, `cached_load_scenario`, `cached_run_simulation`, `cached_verify`, `cached_pass_capacity_sweep`, `cached_realtime_viz_html`, `cached_telemetry_figure`, `cached_comparison_figure`, `cached_capacity_sweep_figure`) and ordered starter preset discovery (`discover_presets`). |
| `src/basanova/dashboard/state.py` | Single module permitted to touch `st.session_state`. Defines canonical widget/state keys (`StateKeys`), `DEFAULT_SLIDER_BOUNDS` with dynamic per-preset expansion (`slider_bounds`), typed settings DTOs (`OrbitSidebarSettings`, `BusSizingSettings`, `SidebarConfig`, `OrbitSummaryInfo`), `ORBIT_TYPE_PRESETS` / `detect_orbit_type`, the `DashboardState` facade (`DASHBOARD_STATE`), safe preset initialization/loading (`init_session_state`, `load_preset_into_state`), and pure config assembly (`assemble_active_configs`). |
| `src/basanova/dashboard/sidebar.py` | Renders the slim **Mission controls** sidebar: scenario preset selector, **Reset preset** / **Quiet orbit** quick actions, pinned-run labeling and **Save run to comparison** (`render_sidebar_footer`), and compact orbital lighting summary. |
| `src/basanova/dashboard/sections_setup.py` | Renders Section 1 (**Solar array & battery sizing** sliders) and Section 2 (**Orbit & geometry** altitude, orbit-plane preset selector, inclination/RAAN sliders, orbit count, and live derived period/sunlight/eclipse metric cards). |
| `src/basanova/dashboard/tabs_mission.py` | Renders Section 3 (**Schedule & components** live editable `st.data_editor` tables inside a submit form) and the `@st.fragment`-isolated **Compare runs** analysis view (multi-run filter, summary table, overlaid Plotly comparison chart, and clear button). |
| `src/basanova/dashboard/tabs_visuals.py` | Renders the two switchable Section 4 visual workspaces: the isolated `st.iframe` HTML5 Canvas **3D orbit visualizer** (`render_viz_tab`) and the `@st.fragment` 3-panel Plotly **Telemetry & power** view (`render_telemetry_tab`). |
| `src/basanova/dashboard/tabs_analysis.py` | Renders the `@st.fragment` **Capacity sweep** tab (`render_capacity_tab`, including orbital-period truncation notice, 3 summary KPIs, table, and chart) and the `@st.fragment` **Hand-calc verification** tab (`render_verify_tab` using `build_constant_load_benchmark_configs`). |

---

## 7. Automated Test Suite (`tests/`)

Tests are automatically tagged `unit`, `physics`, or `integration` by directory via `tests/conftest.py`.

### Shared Fixtures
| File | What It Does |
| :--- | :--- |
| `tests/conftest.py` | Provides session-scoped fixtures (`project_root`, `spacecraft_yaml`, `scenarios_dir`, `spacecraft_cfg`, `load_preset`), a fast Basilisk-free synthetic `SimulationResult` factory (`make_stub_result`), and directory-based pytest marker registration. |

### Unit Tests (`tests/unit/` — fast, pure-Python, no Basilisk runs)
| File | What It Does |
| :--- | :--- |
| `tests/unit/test_architecture.py` | Architectural guardrails: verifies pure-Python/CLI/UI modules never import `Basilisk` on import, core/CLI modules never import `streamlit`/`plotly`/`matplotlib`, `visualizer` never imports `plotly`, `st.session_state` is accessed only in `dashboard/state.py`, and the internal `basanova` runtime import graph is strictly acyclic. |
| `tests/unit/test_dashboard_helpers.py` | Tests schedule/component DataFrame round-trips, lossless preservation of hidden per-event overrides, row-deletion safety, orbit-selector parsing/validation, order-independent `config_cache_key`, and comparison summary tables. |
| `tests/unit/test_kinematics.py` | Tests pure-NumPy TRIAD pointing, off-Sun tilt DCMs, collinear edge cases, quaternion SLERP smoothstep/clamping, ground-point geometry, and numerical equivalence against Basilisk `RigidBodyKinematics`. |
| `tests/unit/test_models.py` | Tests spacecraft/scenario validation bounds, overlapping-event rejection, step-count DoS guard, JSON/YAML loading, unit-vector normalization, YAML 1.1 boolean mode keys, `end_min`/`end_sec` syntax, and file-size/missing-file error guards. |
| `tests/unit/test_paths.py` | Tests `resolve_configs_dir` precedence (`BASANOVA_CONFIG_DIR` override, missing env path error, CWD `configs/`, and repo-root fallback). |
| `tests/unit/test_schedule.py` | Verifies physical constants match Basilisk `astroConstants`, tests `iter_event_intervals` selectors/clamping/validation, verifies `expand_events` explicit slew boundary DCM directions, and tests `compute_pointing_dcm` for all pointing modes. |
| `tests/unit/test_telemetry_utils.py` | Tests `display_activity_label`/`display_activity_series` (including custom `default_activity` standby in eclipse and post-breach dead states), `find_true_spans`, `iter_activity_segments`, boresight-driven surface pin/beam classification, and custom `PassActivityNames` in `build_pass_cycle_events`. |

### Physics Tests (`tests/physics/` — live Basilisk simulations)
| File | What It Does |
| :--- | :--- |
| `tests/physics/test_capacity.py` | Verifies `run_pass_capacity_sweep`, `build_pass_cycle_events`, quiet-orbit recovery detection, and unrecoverable quiet-orbit edge cases. |
| `tests/physics/test_orbital_eclipse.py` | Verifies higher altitudes reduce eclipse fraction, 3D inclined/RAAN orbit parameter math, sun-synchronous dawn-dusk eclipse elimination, and circular orbit radius/period/inclination/RAAN conservation in Basilisk. |
| `tests/physics/test_power_system.py` | Verifies 3D solar cosine law at fixed angles, ground-target boresight tracking in Basilisk, scaling past 30 components without priority inversion, automatic eclipse heaters and explicit overrides, battery clamping & stepwise energy conservation, all 4 starter scenario outcomes, and power-positivity starting from 100% SoC. |
| `tests/physics/test_verification.py` | Verifies single-orbit, saturated multi-orbit, and tolerance-failure closed-form benchmarks against Basilisk, checks every invalid-assumption guard, and tests `build_constant_load_benchmark_configs`. |

### Integration Tests (`tests/integration/` — CLI, Plotly, Canvas JS, and Streamlit UI)
| File | What It Does |
| :--- | :--- |
| `tests/integration/test_cli.py` | End-to-end CLI tests verifying single-scenario PNG output (valid PNG header), `--verify`, multi-scenario comparison + DEAD verdicts, `--capacity-sweep`, and argument-error / missing-file exit codes. |
| `tests/integration/test_dashboard_ui.py` | End-to-end Streamlit `AppTest` + AST architecture/accessibility guard suite: enforces `alt=` on charts/tables/iframes, `filter_mode=None` on dropdowns, no deprecated APIs, live slider-to-KPI reactivity, sidebar callbacks, run pinning/clearing, analysis drawer workflows, orbit-preset detection, and invalid-schedule error recovery. |
| `tests/integration/test_visualizer.py` | Tests Plotly telemetry/comparison/capacity figures, Canvas 3D/2D scene/frame JSON payloads, per-orbit trajectory coloring, standby & dead visual states, XSS/placeholder escaping, compact offline HTML size (`< 600 KB`), `node --check` JavaScript syntax validation, and a Node VM behavioral harness verifying end-of-simulation stop, replay, and pause/resume. |
