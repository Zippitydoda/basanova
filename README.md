# Spacecraft Power Model (Basilisk / Python)

A spacecraft electrical power system (EPS) modeling tool built with the **Basilisk (`bsk`)** astrodynamics framework in Python. Given a spacecraft bus configuration and a mission activity timeline, it simulates orbital motion, Earth eclipse (umbra/penumbra), 3D attitude pointing & slews, solar array cosine loss, per-component power draw, and battery state of charge (SoC) to answer:

> **Given this spacecraft and this plan of activities, does the battery stay healthy (>= 30% SoC) the whole time?**

---

## Basilisk Architecture

Each simulation builds and executes a multi-model Basilisk task (`epsSimTask`):

1. **`spacecraft.Spacecraft` + `simIncludeGravBody`** — 3D two-body Earth orbital propagation (`r_BN_N`, `v_BN_N`) at any configurable altitude and inclination.
2. **`eclipse.Eclipse`** — Conical Earth shadow calculation against a fixed Sun at 1 AU in the orbital plane (`shadowFactor` in `[0, 1]`).
3. **`MissionActivityController` (`sysModel.SysModel`)** — Resolves scheduled mission activities, computes 3D kinematic pointing (`sigma_BN` MRPs) with rest-to-rest S-curve quaternion SLERP during slews, applies automatic eclipse heater logic, and commands each onboard component's power draw.
4. **`simpleSolarPanel.SimpleSolarPanel`** — Computes solar power generation from `shadowFactor`, solar flux at 1 AU, and 3D attitude incidence cosine loss (`max(0, n_N · s_N)`). Also supports `fixed_fraction` and `zero_off_sun` modes.
5. **`simplePowerSink.SimplePowerSink` (x8)** — One dedicated Basilisk power sink node per component (`flight_computer`, `reaction_wheels`, `star_tracker`, `gps_receiver`, `camera`, `data_processor`, `radio`, `heaters`).
6. **`simpleBattery.SimpleBattery`** — Sums net bus power across the solar array and all 8 component sinks and integrates stored energy in Joules (`500 Wh = 1,800,000 J`).

---

## Quick Start

### 1. Setup

```powershell
python -m venv .venv
.venv\Scripts\pip install -e ".[dev]"
```

### 2. Launch the Interactive Dashboard & 3D Orbit Visualizer (Stages 2 & 3)

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Inside the browser app (`http://localhost:8501`) you get:
- **🌍 3D Orbit & Attitude Visualizer (Stage 3)**:
  - Interactive solar-illuminated 3D Earth globe (`+X` sunlit dayside, `-X` nightside), translucent 3D Earth umbra shadow cylinder, incoming sunbeams, activity-colored orbital trajectory, ground-target & ground-station surface pins, live **Solar Array Normal** vector, and **Camera / Downlink Line-of-Sight** beam.
  - Drag the **Mission Time Scrubber** or press **▶ Play Orbit** inside the 3D scene, view the companion 2D Ecliptic & Ground-Track map, and switch **Orbit Plane Presets** (`Equatorial 0°`, `ISS 51.6°`, `Polar 90°`, or `Sun-Sync Dawn-Dusk 97.4°` which clears Earth's shadow completely!).
  - One-click **Standalone 3D HTML** download and native **Basilisk Vizard (`.bin`)** export.
- **📈 Telemetry, 🛠️ Live Schedule/Component Editor, 📊 Pass Capacity Sweep & ⚖️ Multi-Run Comparison (Stage 2)**:
  - Adjust altitude, orbits, solar array wattage, battery capacity, initial SoC, survival limit, `halt_on_breach` shutdown, `auto_slew` transition insertion, and off-sun solar array model (`cosine_3d`, `fixed_fraction`, `zero_off_sun`), sweep `0..N` imaging+processing+downlink cycles/orbit to find max sustainable capacity, edit mission events/component wattages, export custom `.yaml` scenarios, and overlay pinned runs side-by-side.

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

# Override altitude, solar power model, auto-slews, dead shutdown, or export CSV telemetry
.venv\Scripts\python run_power_sim.py `
  --spacecraft configs/spacecraft.yaml `
  --scenario configs/scenarios/on_the_edge.yaml `
  --altitude-km 800 `
  --solar-mode zero_off_sun `
  --auto-slew `
  --halt-on-breach `
  --csv outputs/on_the_edge_800km.csv
```

### 5. Run Automated Tests

```powershell
# Full suite (unit + physics + CLI/visualizer/UI integration)
.venv\Scripts\pytest -v

# Fast unit & physics checks only (skips slow Streamlit UI / end-to-end integration)
.venv\Scripts\pytest -m "not integration" -v
```

---

## Writing New Spacecraft & Scenarios (No Code Changes Needed)

- **Spacecraft file** (`configs/spacecraft.yaml`): Defines mass, solar array power & body normal vector, camera/antenna boresight vectors, battery capacity & minimum survival SoC (`30%`), component power modes (watts), automatic eclipse heater mode, and reusable activity templates.
- **Scenario files** (`configs/scenarios/*.yaml`): Define orbit altitude, number of orbits, initial SoC, solar modeling mode (`cosine_3d`, `fixed_fraction`, or `zero_off_sun`), and scheduled `events` (`orbit: all`, `orbit: 1`, `orbit: [1, 3]`, or `orbit: absolute` with `start_min` and `duration_min`).

### Included Scenarios

| Scenario | File | Summary |
| :--- | :--- | :--- |
| **Basic** | `configs/scenarios/basic.yaml` | 1 orbit, constant 50 W load, sun-pointing from 60% SoC. Matches closed-form hand calculation (`83.47%` final SoC) within `< 0.02%`. |
| **Easy** | `configs/scenarios/easy.yaml` | 5 orbits from 80% SoC: 1 imaging pass + processing + 1 downlink per orbit. Reaches 100% SoC every orbit and stays >= 80%. |
| **On the Edge** | `configs/scenarios/on_the_edge.yaml` | 5 orbits from 31.5% SoC: 3 daytime imaging/processing passes + 1 daytime downlink + 2 realistic ~9-min eclipse downlinks per orbit. Skims ~31.5% min SoC with ~`+1–3 Wh/orbit` net margin. |
| **Too Much** | `configs/scenarios/too_much.yaml` | 6 orbits from 80% SoC: prolonged off-sun swaths + heavy day/night downlinks starve recovery and breach the 30% death threshold. |

---

## Physics, Equations & Modeling Assumptions

- **Circular Two-Body Orbit:** Orbital radius $r = R_E + h$ and period $T = 2\pi\sqrt{r^3 / \mu_E}$, integrated by Basilisk `Spacecraft` + Earth point-mass gravity.
- **Sun & Eclipse Geometry:** Fixed Sun at 1 AU along $+X$. Basilisk `Eclipse` computes a 3D conical umbra/penumbra `shadowFactor` $\in [0, 1]$, compared against the idealized cylindrical shadow fraction $f_{\text{ecl}} = \frac{1}{\pi}\arcsin(R_E / r)$ in `--verify`.
- **3D Attitude & Solar Cosine Loss:** Off-sun activities orient the camera/antenna boresight to the nadir or ground target via TRIAD and interpolate slews via rest-to-rest S-curve quaternion SLERP. `SimpleSolarPanel` computes $P_{\text{solar}} = \text{shadowFactor} \cdot P_{\max} \cdot \max(0, \hat{n}_N \cdot \hat{s}_N)$ in `cosine_3d` mode.
- **Battery Energy Integration:** `SimpleBattery` integrates net bus power $P_{\text{net}} = P_{\text{solar}} - \sum_i P_i$ over each timestep, clamped to $[0, E_{\text{cap}}]$.
- **Key Simplifications:** 100% battery charge/discharge efficiency (no Coulombic or DC-DC converter loss), no solar cell thermal/degradation derating, circular orbit without $J_2$ or atmospheric drag, and kinematic attitude slews (reaction wheel power is modeled in the power budget without torque-saturation dynamics).
