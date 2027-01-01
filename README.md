# B.A.S.A. Nova — Spacecraft Power Simulator (Basilisk / Python)

**B.A.S.A. Nova** (`basanova`) is a spacecraft electrical power system (EPS) modeling tool built with the **Basilisk** (`bsk`) astrodynamics framework in Python (3.10–3.14; pinned to `3.13` in `.python-version`). Given a spacecraft bus configuration and a mission activity timeline, it simulates orbital motion, Earth eclipse (umbra/penumbra), 3D attitude pointing & slews, solar array cosine loss, per-component power draw, and battery state of charge (SoC) to answer:

> **Given this spacecraft and this plan of activities, does the battery stay healthy (>= 30% SoC) the whole time?**

---

## Basilisk Architecture

Each simulation builds and executes a multi-model Basilisk task (`epsSimTask`):

1. **`spacecraft.Spacecraft` + `simIncludeGravBody`** — 3D two-body Earth orbital propagation (`r_BN_N`, `v_BN_N`) at any configurable altitude, inclination, RAAN, and starting orbital phase (`dawn`, `noon`, or custom true anomaly).
2. **`eclipse.Eclipse`** — Conical Earth shadow calculation against a fixed Sun at 1 AU along +X (`shadowFactor` in [0, 1]).
3. **`MissionActivityController` (`sysModel.SysModel`)** — Resolves scheduled mission activities, computes 3D kinematic pointing (`sigma_BN` MRPs) with rest-to-rest cubic smoothstep quaternion SLERP during slews, applies automatic eclipse heater logic, and commands each onboard component's power draw.
4. **`simpleSolarPanel.SimpleSolarPanel`** — Computes solar power generation from `shadowFactor`, solar flux at 1 AU, and 3D attitude incidence cosine loss (`max(0, n_N · s_N)`).
5. **`simplePowerSink.SimplePowerSink` (1 per component; 8 in default EarthScout-100)** — One dedicated Basilisk power sink node per configured component (`flight_computer`, `reaction_wheels`, `star_tracker`, `gps_receiver`, `camera`, `data_processor`, `radio`, `heaters`).
6. **`simpleBattery.SimpleBattery`** — Sums net bus power across the solar array and all component sinks and integrates stored energy in Joules (default 500 Wh = 1,800,000 J, clamped to [0, E_cap]).

---

## Quick Start

### 1. Setup

Basilisk (`bsk`) requires **Python 3.10–3.14** (Python 3.15+ is not yet supported). A `.python-version` file pins `3.13` for `uv` / `pyenv`.

```powershell
# Recommended with uv (automatically reads .python-version -> Python 3.13)
uv venv --seed

# Or with standard Python (confirm version is 3.10–3.14 first)
py -3.13 -m venv .venv
.venv\Scripts\python --version

# Full interactive dashboard, 3D visualizer, plots, and test suite (add -c constraints.txt for verified pins)
.venv\Scripts\pip install -c constraints.txt -e ".[ui,dev]"

# Or core headless physics library / --no-plot CLI only (without Streamlit, Pandas, Plotly, or Matplotlib)
.venv\Scripts\pip install -e .
```

This editable install also registers the `basanova` CLI command (and `python -m basanova`).

### 2. Launch the Interactive Dashboard & 3D Orbit Visualizer

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Inside the browser app (http://localhost:8501) you get a slim **Mission controls** sidebar (scenario preset selector, **Reset preset** / **Quiet orbit**, **Save run to comparison**, and live orbital summary) paired with a top-to-bottom workflow on the main page (inputs -> Mission Verdict & KPIs -> visuals -> collapsible analysis):

1. **Solar array & battery sizing**:
   - Peak solar power, battery capacity, and initial/minimum safe SoC sliders (using 3D cosine solar loss).
2. **Orbit & geometry**:
   - Altitude, Orbit plane preset (`Equatorial (i=0°)`, `Mid-inclination ISS (i=51.6°)`, `Polar noon-midnight (i=90°, Ω=0°)`, `Sun-sync dawn-dusk (i=97.4°, Ω=90°)` — `97.4°` is the 500 km SSO inclination and clears Earth's shadow across 200–2000 km with the fixed `+X` Sun, and `Custom inclination / RAAN`), number of orbits (responsive `st.grid`), and live derived orbital period / sunlit / eclipse metrics.
3. **Spacecraft component spec**:
   - Inline-editable component power draw table (`num_rows="fixed"`), **Apply component edits**, **Add component** modal (new component or new mode on existing), **Delete component** modal (whole component or single mode), **Reset to YAML defaults**, and drop-in **Download `spacecraft.yaml`**.
4. **Activity definitions**:
   - Read-only summary table showing pointing, boresight, overrides, and sunlit/eclipse bus loads (W), existing-activity editor with wattage-annotated mode dropdowns, **Save activity**, **Add activity** modal (auto-assigns a high-contrast default color), protected **Delete activity**, and **Reset activities to YAML defaults**.
5. **Mission schedule**:
   - Inline-editable schedule table (`num_rows="fixed"`) with `Activity` first and a unified circle-dot **Color** column (smart-follow defaults per activity), empty-schedule guidance banner after **Quiet orbit**, **Apply schedule edits**, **Add event** modal, and multi-select **Delete event** modal.
6. **3D orbit visualizer / Telemetry & power switcher** *(after the Mission Verdict & KPI summary)*:
   - Toggle between **3D orbit visualizer** and **Telemetry & power** via a segmented switch so only one visual workspace is mounted at a time.
   - **3D orbit visualizer**: Lightweight HTML5 `<canvas>` cockpit with the solar-illuminated Earth globe, umbra shadow cylinder, sunbeams, activity-colored trajectory, surface pins, Solar Array Normal vector, Target / Downlink Beam, drag-to-rotate + `Ctrl+scroll` / corner zoom controls, 6-card live telemetry HUD, docked playback bar (Play/Pause, Reset, 3/6/15/30 min/s speed, scrubber, and **Hide/Show 2D map** toggle), and dark-themed companion 2D Ecliptic & Ground-Track map.
   - **Telemetry & power**: Interactive theme-aware (light/dark) 3-panel Plotly telemetry (SoC, Solar vs Load Power & Net Margin, Solar Tilt & Activity Timeline).
7. **Analysis & verification** *(collapsible drawer at the bottom)*:
   - Switch between **Compare runs** (pin up to 12 runs side by side), **Capacity sweep** (0..N Imaging + Processing + Downlink cycles/orbit), and **Hand-calc verification** (1-orbit constant-load closed-form benchmark).

### 2b. Deploy to Streamlit Community Cloud

Because this repository ships `requirements.txt` (`.[ui]`), you can host the interactive dashboard for free directly from GitHub so anyone with the link can use it in their browser:

1. Push `main` to GitHub (`git push origin main`).
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and click **Create app**.
3. Select repository `Zippitydoda/basanova`, branch `main`, and main file path `app.py`.
4. Open **Advanced settings**, choose **Python 3.13** (matching `.python-version`), and click **Deploy**.

### 3. Verify Against Closed-Form Hand Calculations (CLI)

```powershell
.venv\Scripts\python run_power_sim.py --verify
```

### 4. Run Scenarios or Capacity Sweeps from the Command Line

```powershell
# Single scenario (writes 4-panel telemetry plot to outputs/easy.png)
.venv\Scripts\python run_power_sim.py --spacecraft configs/spacecraft.yaml --scenario configs/scenarios/easy.yaml

# Compare all four starter scenarios side-by-side
.venv\Scripts\python run_power_sim.py --spacecraft configs/spacecraft.yaml --scenario `
  configs/scenarios/basic.yaml `
  configs/scenarios/easy.yaml `
  configs/scenarios/on_the_edge.yaml `
  configs/scenarios/too_much.yaml

# Sweep 0..5 imaging+processing+downlink cycles/orbit to find max sustainable capacity
.venv\Scripts\python run_power_sim.py --spacecraft configs/spacecraft.yaml --capacity-sweep --max-passes 5

# Optionally seed --capacity-sweep from a scenario file's orbit/SoC/heater baseline
.venv\Scripts\python run_power_sim.py --spacecraft configs/spacecraft.yaml --capacity-sweep `
  --scenario configs/scenarios/easy.yaml --max-passes 5

# Fail CI/scripts with exit code 1 if any simulated scenario breaches min_soc_pct (DEAD)
.venv\Scripts\python run_power_sim.py --spacecraft configs/spacecraft.yaml `
  --scenario configs/scenarios/too_much.yaml --no-plot --fail-on-breach

# Override orbit geometry and initial SoC from the CLI
.venv\Scripts\python run_power_sim.py `
  --spacecraft configs/spacecraft.yaml `
  --scenario configs/scenarios/on_the_edge.yaml `
  --altitude-km 800 `
  --inclination-deg 97.4 `
  --raan-deg 90 `
  --initial-soc 60 `
  --output outputs/on_the_edge_800km.png
```

### 5. Run Automated Tests

The test suite is organized into three tiers under `tests/`: `tests/unit/`, `tests/physics/`, and `tests/integration/`.

```powershell
# Full suite (unit + physics + CLI/visualizer/UI integration)
.venv\Scripts\pytest -v

# Fast unit & physics checks only (skips slow Streamlit UI / end-to-end integration)
.venv\Scripts\pytest -m "not integration" -v
```

---

## Writing New Spacecraft & Scenarios (No Code Changes Needed)

Both YAML and JSON configuration files are supported:

- **Spacecraft file** (`configs/spacecraft.yaml`): Defines mass, solar array power & body normal vector, camera/antenna boresight vectors, battery capacity & minimum survival SoC (30%), component power modes (watts), automatic eclipse heater mode, and reusable activity templates.
- **Scenario files** (`configs/scenarios/*.yaml`): Define orbit altitude/inclination/RAAN/start phase, number of orbits, initial SoC, scenario flags (`auto_eclipse_heaters`, `normalize_solar_distance`, `default_component_modes`), and scheduled `events` (`orbit: all`, `orbit: 1`, `orbit: [1, 3]`, or `orbit: absolute` with `start_min`/`start_sec` and `duration_min`/`duration_sec`/`end_min`/`end_sec`).
- **Validation & safety limits**: Loaders enforce regular files <= 5 MB, bounded YAML alias/node expansion (<= 100 aliases, <= 50,000 nodes), finite numbers only, `altitude_km` in `(80, 1,000,000]` km, `time_step_sec >= 1e-3` s, `num_orbits <= 10,000`, <= 200,000 simulation steps, <= 2,000 scheduled events, and <= 20,000 expanded event intervals.

### Included Scenarios

| Scenario | File | Summary |
| :--- | :--- | :--- |
| **Basic** | `configs/scenarios/basic.yaml` | 1 orbit, constant 50 W load, sun-pointing from 60% SoC. Final SoC 83.47% (83.468% Basilisk vs. 83.472% hand formula, < 0.01% difference). |
| **Easy** | `configs/scenarios/easy.yaml` | 5 orbits from 80% SoC: 1 warmup + imaging pass + processing + 1 downlink per orbit. Reaches 100.0% SoC every orbit and stays >= 80.0% (+99.4 Wh/orbit unclamped margin). |
| **On the Edge** | `configs/scenarios/on_the_edge.yaml` | 5 orbits from 31.5% SoC: 3 daytime imaging/processing passes + 1 daytime downlink + 2 eclipse downlinks (9.5 min and 8.25 min) per orbit. Skims 31.50% min SoC and finishes at 33.79% with +2.29 Wh/orbit net margin (consistent across `dt` = 2, 5, 10 s). |
| **Too Much** | `configs/scenarios/too_much.yaml` | 6 orbits from 80% SoC: prolonged off-sun swaths + heavy day/night downlinks and night processing starve recovery (-47.1 Wh/orbit), breaching the 30% survival limit at t = 552.4 min (23.47% min SoC). |

---

## Project Structure

For a file-by-file breakdown of responsibilities and layer boundaries, see [FILE_GUIDE.md](FILE_GUIDE.md).

- `app.py` / `run_power_sim.py` — Root entry points for the Streamlit studio and CLI runner.
- `requirements.txt` — Non-editable `.[ui]` package specification for Streamlit Community Cloud.
- `configs/` — Baseline `spacecraft.yaml` and starter mission `scenarios/*.yaml`.
- `src/basanova/`:
  - `__init__.py`, `__main__.py` — Headless public library API (`load_spacecraft`, `load_scenario`, `run_simulation`, `verify_constant_load_single_orbit`, `run_pass_capacity_sweep`) and `python -m basanova` CLI entry point.
  - `constants.py` — Shared physical Earth/solar constants, circular orbital parameters, and orbit interval expansion.
  - `paths.py` — Wheel-safe resolution for `configs/` (`BASANOVA_CONFIG_DIR` env override, CWD, or repo root).
  - `models.py`, `results.py` — Pure-Python config dataclasses/loaders and simulation result schemas.
  - `kinematics.py` — Pure-NumPy TRIAD pointing, off-Sun tilt DCMs, quaternion/MRP transforms, and SLERP.
  - `schedule.py` — Pure-Python timeline expansion and boundary pointing DCM resolution.
  - `controller.py` — `MissionActivityController` Basilisk `SysModel` driving pointing MRPs and component sinks.
  - `simulation.py` — Basilisk orbital, eclipse, solar array, and battery simulation assembly.
  - `verification.py` — Closed-form cylindrical-shadow analytical benchmark vs. Basilisk.
  - `capacity.py` — Per-orbit pass-capacity sweep runner and report formatter.
  - `cli.py` — Argument parser and CLI workflow (with lazy `[ui]` imports for plotting).
  - `helpers/` — Pure-Python/Pandas domain helper modules (`_parsing.py`, `activities.py`, `components.py`, `schedule.py`, `configs.py`) re-exported via `dashboard_helpers.py`.
  - `dashboard/` — Modular Streamlit UI package (`__init__.py`, `layout.py`, `cache.py`, `state/`, `sidebar.py`, `sections_setup.py`, `sections_components.py`, `sections_activities.py`, `sections_schedule.py`, `tabs_visuals.py`, `tabs_analysis.py`).
  - `plotly_charts.py`, `plotting.py`, `telemetry_utils.py` — Interactive Plotly telemetry/comparison charts, Matplotlib exports, and segment/decimation helpers.
  - `visualizer.py`, `_viz_player.py`, `_visualizer_template.py`, `assets/visualizer/` — Decoupled HTML5 Canvas 3D/2D cockpit serializer and static HTML/CSS/JS assets.
- `.github/workflows/ci.yml` — Automated GitHub Actions CI (read-only `contents: read` permissions) running Pylint, Mypy, and `pytest`.
- `tests/` — `conftest.py` plus `unit/`, `physics/`, and `integration/` pytest suites.

---

## Physics, Equations & Modeling Assumptions

- **Circular Two-Body Orbit:** Orbital radius $r = R_E + h$ and period $T = 2\pi\sqrt{r^3 / \mu_E}$, integrated by Basilisk `Spacecraft` + Earth point-mass gravity.
- **Sun & Eclipse Geometry:** Fixed Sun at 1 AU along $+X$ (with `normalize_solar_distance: true` by default so LEO solar flux stays normalized to exact 1 AU). Basilisk `Eclipse` computes a 3D conical umbra/penumbra `shadowFactor` $\in [0, 1]$, compared in `--verify` against the equatorial ($\beta = 0$) circular cylindrical shadow fraction $f_{\text{ecl}} = \frac{1}{\pi}\arcsin(R_E / r)$. For general inclined/RAAN orbits with beta angle $\beta$, cylindrical eclipse occurs only when $|\beta| < \arcsin(R_E / r)$, with $f_{\text{ecl}} = \frac{1}{\pi}\arccos\!\left(\sqrt{1 - (R_E / r)^2}/\cos\beta\right)$ (used to place dawn shadow-exit start phases).
- **3D Attitude & Solar Cosine Loss:** Earth-pointing modes (`nadir`, `ground_target`) orient the camera/antenna boresight via TRIAD while rolling the solar array toward the Sun; `off_sun` pointing tilts the solar array normal away from the Sun by `off_sun_deg`; and `slew` interpolates rest-to-rest cubic S-curve quaternion SLERP between neighboring attitudes. `SimpleSolarPanel` computes $P_{\text{solar}} = \text{shadowFactor} \cdot P_{\max} \cdot \max(0, \hat{n}_N \cdot \hat{s}_N)$ exactly when `normalize_solar_distance: true` (`false` applies the inverse-square $(1\text{ AU} / d)^2$ distance factor). Internally, panel area is derived as $A = P_{\max} / (S_0 \cdot \eta)$, so `solar_array.efficiency` cancels out and `max_power_w` directly sets peak sunlit output.
- **Battery Energy Integration:** `SimpleBattery` integrates net bus power $P_{\text{net}} = P_{\text{solar}} - \sum_i P_i$ over each timestep, clamped to $[0, E_{\text{cap}}]$.
- **Post-Breach Survival Verdict vs. Continuous Telemetry:** Crossing below `min_soc_pct` (default 30%) immediately latches the mission verdict (`healthy=False`, `limit_broken=True`, `first_breach_time_min`) and switches charts and the 3D cockpit to `dead (low battery)`. However, Basilisk intentionally continues integrating solar generation and component loads unlatched down to `[0, E_cap]` (`depleted_zero`) rather than flatlining at 30%. This preserves exact energy conservation and lets you distinguish a shallow transient dip (e.g., 29.5%) from complete battery exhaustion at 0%.
- **Key Simplifications:** 100% battery charge/discharge efficiency (no Coulombic or DC-DC converter loss), no solar cell thermal/degradation derating, circular orbit without $J_2$ or atmospheric drag, fixed inertial Sun direction and non-rotating inertial Earth surface ground-target pins, and kinematic attitude slews (reaction wheel power is modeled in the power budget without torque-saturation dynamics).
