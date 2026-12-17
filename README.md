# Autonomous Driving Control System — FIRA FUM CUP 2026 (AVIS Engine)

[![Award](https://img.shields.io/badge/FIRA%20FUM%20CUP%202026-3rd%20Place%20(Pro)-CD7F32.svg)](https://events.avisengine.com/verify/award/AWD-T252HCCAZA)
[![Python 3.13](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/Vision-OpenCV%20BEV-green.svg)](https://opencv.org/)
[![Control](https://img.shields.io/badge/Control-Stanley%20%2B%20Pure%20Pursuit%20%2B%20PID-orange.svg)](#4-lateral-control-from-lqr-to-stanley--pure-pursuit)
[![AutoTune](https://img.shields.io/badge/AutoTune-Bayesian%20Optimization%20(GP%2BEI)-purple.svg)](#9-live-bayesian-optimization-autotune_stanleypy)

A full-stack autonomous driving, lane-keeping, obstacle-avoidance, and live control-tuning framework developed for the **FIRA FUM CUP 2026** simulation challenge on **AVIS Engine**.

> **Abstract:** In vision-in-the-loop AVIS Engine runs, a model-based Linear Quadratic Regulator (LQR) suffered from vehicle/tire parameter mismatch, `~100–136 ms` simulator/network latency, and `~17.8 Hz` asynchronous camera updates inside a `30 Hz` loop (`40.8%` duplicate frames; `TODO(author): re-measure over N frames`), which corrupted differentiated state derivatives. This repository documents the transition to a derivative-free geometric **Stanley + Pure Pursuit** lateral controller (subject to pending baseline comparisons on identical tracks), coupled with a discrete **PT1** low-pass filter (`f_c = 6.0 Hz`), a quantized-speed-safe **PID** longitudinal controller, BEV polynomial centerline tracking with a speed-adaptive moving target dot, a **Wiener-deconvolution / FFT PID Toolbox**, and **Live Bayesian Optimization (GP + EI)**. Two competition configurations are provided: **High-Speed Race** and **Obstacle Avoidance** with a `2.8 s` smoothstep S-curve lane re-entry.
>
> **Keywords:** Autonomous Driving, FIRA FUM, AVIS Engine, Stanley Controller, Pure Pursuit, PT1 Filter, Wiener Deconvolution, Bayesian Optimization, OpenCV BEV.

---

## Table of Contents
1. [Installation & Requirements](#1-installation--requirements)
2. [Repository Structure & Two Competition Modes](#2-repository-structure--two-competition-modes)
3. [System Architecture](#3-system-architecture)
4. [Lateral Control: From LQR to Stanley + Pure Pursuit](#4-lateral-control-from-lqr-to-stanley--pure-pursuit)
5. [Computer Vision: BEV, Centerline Curve, Moving Target Dot & Safety Guards](#5-computer-vision-bev-centerline-curve-moving-target-dot--safety-guards)
6. [Signal Filtering & Loop Frequency Synchronization](#6-signal-filtering--loop-frequency-synchronization)
7. [Longitudinal PID & Curve Speed Physics](#7-longitudinal-pid--curve-speed-physics)
8. [PID Toolbox (`pid_toolbox_gui.py`) — Algorithms & Control Theory](#8-pid-toolbox-pid_toolbox_guipy--algorithms--control-theory)
9. [Live Bayesian Optimization (`autotune_stanley.py`)](#9-live-bayesian-optimization-autotune_stanleypy)
10. [How to Run](#10-how-to-run)
11. [Results, Media & Team](#11-results-media--team)

---

## 1. Installation & Requirements

Tested on **Python 3.13** (`TODO(author): pin exact package versions in requirements.txt` and record `pip freeze`). Navigate into either workspace folder and install the required packages:

```bash
cd control_workspace_stanley_pursuit
pip install -r requirements.txt
```

What `requirements.txt` installs:
- `numpy` — matrix operations, polynomial curve fitting, Gaussian Process math
- `scipy` — `scipy.stats.norm` for Expected Improvement (EI) in Bayesian Optimization
- `opencv-python` — BEV perspective warp, HSV masking, Sliding Window, `Yellow Tracker`, `Boundary Guard`, `Lap Timer`
- `pyyaml` — reading/writing `params.yaml` profiles
- `matplotlib` — embedded real-time plots, Wiener step-response, and FFT spectrum inside the Tkinter Toolbox

> **System & Simulator Prerequisites:**
> - **Tkinter (GUI):** Tkinter is a system package, not pip-installable. On Windows/macOS it ships with standard Python; on Debian/Ubuntu install it via `sudo apt install python3-tk`.
> - **No PyTorch Needed:** In the default `perception.mode: opencv` configuration, **PyTorch (`torch`) is not required**.
> - **AVIS Engine Simulator Setup:** Launch AVIS Engine (`TODO(author): specify exact AVIS Engine build/version`), open the Info/Server panel, and start the TCP server at `127.0.0.1:25001` before running `main.py`.
> - **Reproducibility & Seeds:** `autotune_stanley.py` uses `np.random.default_rng` (`TODO(author): fix/expose CLI seed for deterministic BO candidate sampling`).

---

## 2. Repository Structure & Two Competition Modes

```text
├── control_workspace_stanley_pursuit/         # Mode 1: High-Speed / Race Mode
│   ├── api/                                   # AVIS TCP socket client & clamping
│   ├── control/                               # Stanley+PP, PID, PT1Filter, LiveTuningBridge
│   ├── perception/                            # BEV LaneDetector, BoundaryGuard, NURBS, Sensors
│   ├── toolbox/                               # Tkinter + Matplotlib PID Toolbox GUI
│   ├── main.py                                # Main 30 Hz closed-loop runner
│   ├── autotune_stanley.py                    # Live Bayesian Optimization (GP + EI)
│   ├── hsv_debug_viewer.py                    # 5-panel live HSV calibration viewer
│   ├── lap_timer.py                           # Automatic lap timer window
│   ├── test_offline.py                        # Offline unit tests
│   ├── params.yaml                            # Active Race configuration
│   └── requirements.txt
├── control_workspace_stanley_pursuit_obs_40/  # Mode 2: Obstacle Avoidance Mode (same layout)
├── Parameters/                                # Ready-to-use YAML parameter presets
│   ├── params_avis17_60kmh.yaml               # Race preset (target_speed_kmh = 60.0)
│   ├── params_avis17_100kmh.yaml              # Race preset (target_speed_kmh = 100.0)
│   └── params_obs.yaml                        # Obstacle Avoidance preset
├── media/                                     # Competition plots, screenshots & demo GIFs
├── .gitignore
└── README.md
```

> **Note on Presets & Workspace Hygiene:** In `Parameters/params_avis17_100kmh.yaml`, `100 km/h` is the **commanded `target_speed_kmh` setpoint**; actual peak speed reached on track runs was `58.0 km/h` due to curve speed limiting and track geometry. As a future codebase hygiene improvement, the two near-duplicate workspaces (`control_workspace_stanley_pursuit` and `control_workspace_stanley_pursuit_obs_40`) should be merged into a single codebase selected via a `--mode` / YAML flag, with automated CI running `test_offline.py` (`TODO(author): add GitHub Actions CI`).

### Key `params.yaml` Reference
| Section | Key Parameters | Purpose |
| :--- | :--- | :--- |
| `simulator` | `host`, `port` (`25001`), `timeout` (`5.0 s`) | AVIS TCP connection settings |
| `live_bridge` | `enabled`, `telemetry_port` (`25010`), `command_port` (`25011`) | UDP link to PID Toolbox & BO |
| `perception` | `mode` (`opencv`), `target_lane` (`right`), `lane_width_meters` (`3.5`) | Lane extraction & lane selection |
| `sensors` | `angle_deg` (`40`), `window_size`, `warning_distance_cm`, `emergency_distance_cm` | Ultrasonic median filter & obstacle thresholds |
| `longitudinal` | `kp`, `ki`, `kd`, `integral_limit`, `max_lateral_accel_ms2` | Speed PID & curve speed cap |
| `stanley_pursuit` | `k_e`, `k_pp`, `v_soft_ms`, `lookahead_min_m`, `lookahead_gain_s`, `input_lpf_hz`, `steer_rate_limit_rad_s` | Lateral Stanley+PP gains & PT1/rate filters |

| Parameter | Mode 1: Race (`control_workspace_stanley_pursuit`) | Mode 2: Obstacle (`control_workspace_stanley_pursuit_obs_40`) | Engineering Purpose |
| :--- | :---: | :---: | :--- |
| `stanley_pursuit.k_e` | `1.89 s⁻¹` | `2.44 s⁻¹` | Cross-track lateral error gain |
| `stanley_pursuit.k_pp` | `0.63` | `0.58` | Dimensionless Pure Pursuit scaling weight |
| `stanley_pursuit.lookahead_gain_s` ($k_d$) | `0.238 s` | `0.220 s` | Speed-adaptive lookahead time constant |
| `sensors.warning_distance_cm` | `200.0 cm` | `900.0 cm` | Early obstacle detection trigger (9 m in Mode 2) |
| `sensors.window_size` | `5` | `3` | Median filter window (faster trigger in Mode 2) |
| `behavior.avoid_speed_kmh` | `16.0 km/h` | `22.0 km/h` | Controlled overtake speed |
| **Lane Re-entry** | Standard | **`2.8 s` Smoothstep S-Curve** | Prevents overshoot when returning to right lane |

---

## 3. System Architecture

```mermaid
flowchart LR
    AVIS["AVIS Engine Simulator"] -->|"TCP Frame & Telemetry"| PERC["Perception Layer<br/>BEV + Yellow/White Masks<br/>Yellow Tracker + Boundary Guard"]
    PERC -->|"e1, e2, curvature"| FILT["Signal Conditioning<br/>PT1Filter 6.0 Hz<br/>dt-invariant"]
    FILT -->|"Filtered e1, e2"| LAT["Lateral Controller<br/>Stanley + Pure Pursuit<br/>Rate Limit 2.2 rad/s"]
    AVIS -->|"Speed & Sensors"| LON["Longitudinal PID<br/>Kp=3.2, Ki=0.8, Kd=0.0<br/>Curve Limit + Deadzone"]
    LAT -->|"Steering %"| AVIS
    LON -->|"Throttle %"| AVIS
    LAT <-->|"UDP 25010 / 25011"| TOOL["PID Toolbox GUI<br/>Wiener Step + FFT + Live BO"]
```

1. **Perception Layer (`perception/`):**
   - Resilient TCP frame/telemetry acquisition via `api/avisengine.py` (handles fragmented `<EOF>` packets).
   - Symmetric Bird's-Eye View (BEV) lane extraction, front-camera `Yellow Tracker`, and `Boundary Guard`.
2. **Control Layer (`control/`):**
   - `PT1Filter` (first-order `dt`-aware low-pass filter) + Steering Rate Limiter.
   - `StanleyPursuitController` (lateral) + `PIDLongitudinalController` (longitudinal).
3. **Monitoring & Auto-Tuning Layer (`toolbox/`, `autotune_stanley.py`):**
   - Bi-directional UDP bridge (`127.0.0.1:25010` telemetry, `25011` live tuning commands).
   - Real-time GUI Toolbox + Live Bayesian Optimizer.

---

## 4. Lateral Control: From LQR to Stanley + Pure Pursuit

### Why Model-Based LQR Underperformed in AVIS
Our initial architecture used a 4-state dynamic bicycle LQR ($x = [e_1,\, \dot{e}_1,\, e_2,\, \dot{e}_2]^T$). Telemetry analysis revealed three primary error sources:
1. **Dynamic Parameter Uncertainty:** Fixed bicycle parameters ($m = 1970\text{ kg}$, $I_z = 3200\text{ kg}\cdot\text{m}^2$, $C_f = C_r = 80{,}000\text{ N/rad}$) did not match Unity's internal vehicle and tire physics in AVIS.
2. **Network & Simulator Latency:** End-to-end rendering and socket latency (`~100–136 ms`), combined with stacked smoothing filters (`~250–300 ms` total delay), severely eroded closed-loop phase margin and induced corner zig-zagging at higher speeds.
3. **Asynchronous Vision Sampling:** Although the control loop executed at `30 Hz`, the AVIS camera updated at `~17.8 Hz` (**40.8% duplicate frames**; `TODO(author): re-measure camera update rate and duplicate-frame count over N frames`, noting that `17.5 Hz` in `30 Hz` corresponds to `41.7%` duplicates). Differentiating stepped $e_1$ and $e_2$ signals injected artificial spikes into $\dot{e}_1$ and $\dot{e}_2$.

### Geometric Hybrid Solution: Stanley + Pure Pursuit
In `control/stanley_pursuit.py`, LQR was replaced by a **derivative-free geometric controller** requiring zero tire-stiffness assumptions:

$$\delta_{\text{raw}}(t) = \underbrace{k_{\text{pp}} \cdot \arctan\!\left(\frac{2 L \sin(e_2)}{L_d(v)}\right)}_{\delta_{\text{pp}}\ (\text{rad})} + \underbrace{\arctan\!\left(\frac{k_e \, e_1}{v + v_{\text{soft}}}\right)}_{\delta_{\text{st}}\ (\text{rad})}$$

$$L_d(v) = L_{d,\min} + k_{d}\, v \quad \left(L = 2.7\text{ m},\; L_{d,\min} = 2.4\text{ m},\; v_{\text{soft}} = 2.5\text{ m/s}\right)$$

- **Sign Conventions & Blended Angle $e_2$:**
  - $e_1 > 0$ when the lane center is to the **right** of the vehicle; $e_2 > 0$ when the target/lane heading points **right**; $u_{\text{steer}} > 0$ commands **right** steering (`steer_sign = +1.0`).
  - In `lane_detector.py`, $e_2$ passed to the controller is a curvature-blended angle combining path-tangent heading $\theta_{\text{tan}}$ and lookahead bearing $\alpha_{\text{pp}}$: $e_2 = (1 - \text{curve\_blend})\,\theta_{\text{tan}} + \text{curve\_blend}\,\alpha_{\text{pp}}$.
- **Dimensional Consistency & Output Mapping:**
  - In $\delta_{\text{pp}}$, $\arctan(2L\sin(e_2)/L_d(v))$ yields an angle in **radians**; $k_{\text{pp}}$ (`0.63` in Race, `0.58` in Obstacle) is a **dimensionless** control scaling weight.
  - In $\delta_{\text{st}}$, since $e_1$ is in meters ($\text{m}$) and $v + v_{\text{soft}}$ is in $\text{m/s}$, the cross-track gain $k_e$ (`1.89 s⁻¹` in Race, `2.44 s⁻¹` in Obstacle) carries units of **$\text{s}^{-1}$ (Hz)** so that $k_e e_1$ is dimensionally consistent ($\text{m/s}$).
  - The combined steering angle $\delta_{\text{raw}}$ is saturated to $\pm\delta_{\max}$ (`0.55 rad`), rate-limited at `2.2 rad/s`, and mapped to the simulator's percentage command:
    $$u_{\text{steer}} = \operatorname{clamp}\!\left(\frac{\delta_{\text{limited}}}{\delta_{\max}} \times 100,\; -100,\; +100\right)\ [\%]$$

> **NOTE(author):** Classical geometric Pure Pursuit has unit gain ($k_{\text{pp}} = 1.0$). The tuned values $k_{\text{pp}} \approx 0.58\text{–}0.63$ suggest a possible mismatch in the `steering % -> actual wheel angle` mapping (the code assumes `100% = 0.55 rad`, which has not been calibrated). A static steering-calibration test in AVIS (steady-state circle: yaw rate vs. steering command, `TODO(author)`) is recommended to measure the true effective $\delta_{\max}$.

### Linearized Closed-Loop Analysis
Assuming a straight road, kinematic bicycle model, small angles, zero latency, zero actuator lag, and $e_2 \approx \dot{e}_1 / v$ (treating $e_2$ as heading error), the linearized closed-loop lateral error dynamics follow:

$$\ddot{e}_1 + \frac{2\,k_{\text{pp}}\,v}{L_d(v)}\,\dot{e}_1 + \frac{v^2\,k_e}{L\,(v + v_{\text{soft}})}\,e_1 = 0$$

yielding undamped natural frequency $\omega_n$ and damping ratio $\zeta$:

$$\omega_n = v \sqrt{\frac{k_e}{L\,(v + v_{\text{soft}})}}, \qquad \zeta = \frac{k_{\text{pp}}\,v}{L_d(v)\,\omega_n}$$

Evaluated with $L = 2.7\text{ m}$, $L_{d,\min} = 2.4\text{ m}$, and $v_{\text{soft}} = 2.5\text{ m/s}$:

| Configuration | Speed | $\omega_n$ ($\text{rad/s}$) | Damping Ratio $\zeta$ |
| :--- | :---: | :---: | :---: |
| **Race** (`k_e = 1.89`, `k_pp = 0.63`, `k_d = 0.238`) | `20 km/h` | `1.64` | `0.57` |
| **Race** | `40 km/h` | `2.52` | `0.55` |
| **Race** | `58 km/h` | `3.12` | `0.52` |
| **Obstacle** (`k_e = 2.44`, `k_pp = 0.58`, `k_d = 0.220`) | `20 km/h` | `1.86` | `0.48` |
| **Obstacle** | `40 km/h` | `2.86` | `0.46` |
| **Obstacle** | `58 km/h` | `3.55` | `0.44` |

Because this linearized model neglects simulator latency and steering actuator lag, it provides an **optimistic** stability bound. `TODO(author): compute closed-loop delay margin given the measured 100–136 ms latency.`

![Stanley and Pure Pursuit Curves](media/fig2_stanley_pursuit_curves.png)

---

## 5. Computer Vision: BEV, Centerline Curve, Moving Target Dot & Safety Guards

In `perception/lane_detector.py`, lane perception runs without neural networks:

1. **Symmetric BEV Warp (`BEV_SRC_FRAC`):**
   - Centered at horizontal fraction `0.50` (`(0.29, 0.45), (0.71, 0.45), (0.90, 0.74), (0.10, 0.74)`) to prevent artificial perspective bias.
2. **Dual HSV Masking & 8-Window Sliding Search:**
   - **Yellow center line** (`[15, 70, 105]..[38, 255, 255]` in BEV, `[20, 120, 140]..[35, 255, 255]` in front `Yellow Tracker`) and **White outer edge** (`[0, 0, 185]..[180, 55, 255]`) are tracked independently across 8 vertical windows, rejecting green grass noise.
   - Exponential moving average lane-width memory (`_ema_lane_width_px`) estimates the lane center even if one boundary temporarily drops out.
3. **Centerline Curve Fitting, Curvature Extraction & Moving Target Dot:**
   - Across the 8 vertical sliding windows, each valid window yields a lane-center pixel coordinate $x_c(y_i) = \frac{1}{2}(x_L(y_i) + x_R(y_i))$ (or single-line offset using `_ema_lane_width_px`, constrained by a `0.42 × active_width` safety margin from the yellow divider).
   - A 2nd-order least-squares polynomial (`np.polyfit(py, px, 2)`) fits the **green centerline curve** directly between the yellow and white lane boundaries:
     $$x_{\text{center}}(y) = a y^2 + b y + c$$
   - Analytical road curvature $\kappa$ is extracted directly from this fitted parabola in metric coordinates (`wy, wx`):
     $$\kappa = \frac{2a_m}{\left(1 + (2a_m y_{\text{look}} + b_m)^2\right)^{3/2}}$$
   - A **moving red lookahead target dot** $(x_t, y_t)$ slides along the green curve at a speed-adaptive image-row fraction (measured from the **top / far horizon** of the BEV image, where $y = 0$ is `7.5 m` ahead and $y = b_h$ is at the hood):
     $$\text{look\_frac} = \operatorname{clip}\!\left(0.58 - 0.008\,\max(0,\, v_{\text{km/h}} - 15),\, 0.22,\, 0.58\right)$$
     Because `y` increases downward, decreasing `look_frac` (`0.58` at `15 km/h` $\to$ `0.22` at `60 km/h`) pushes the target dot **farther ahead** in metric space ($y_m = ((b_h - y_t)/b_h)\cdot 7.5\text{ m}$), matching the increasing metric lookahead $L_d(v)$ in `StanleyPursuitController`. The dot is temporally smoothed with EMA (`0.45 × raw + 0.55 × prev`) to prevent pixel jitter.
   - The **cyan Pure Pursuit vector** connects the vehicle's bottom-center reference to $(x_t, y_t)$ to form the pursuit bearing $\alpha_{\text{pp}} = \operatorname{atan2}(x_{t,m}, y_{t,m})$. Finally, `lane_detector.py` blends the path's **tangent heading** $\theta_{\text{tan}}$ and **pursuit bearing** $\alpha_{\text{pp}}$ using `curve_blend = min(1.0, |far_x - near_x| / 0.60)` so straightaways track the tangent smoothly while sharp corners engage full lookahead anticipation.
4. **Front-Perspective `Yellow Tracker`:**
   - Tracks the yellow divider directly in the hood-camera view using `np.median` + EMA (`0.30 / 0.70`) to maintain safe clearance on sharp left turns.
5. **Dynamic `Boundary Guard` (`perception/boundary_guard.py`):**
   - Projects a steering-predicted safety corridor (`0.6 m .. 2.0 m`) ahead of the hood (green/yellow/red) using the bicycle turning radius for real-time line-touch monitoring (`BOUNDARY CLEAR` / warning state).

| BEV Centerline Curve & Moving Target Dot | Dynamic Boundary Guard Corridor |
| :---: | :---: |
| ![BEV Centerline Curve & Moving Lookahead Target Dot](media/bev_centerline.jpg) | ![Boundary Guard Corridor](media/boundary_guard.jpg) |
| *Yellow divider, White edge, 2nd-order green centerline, cyan Pure Pursuit vector, and moving red target dot.* | *Hood-camera steering-predicted corridor (`0.6 m .. 2.0 m`) monitoring lane-boundary clearance in real time.* |

| Boundary Guard (Straight & Entry) | Boundary Guard (Curve Tracking) |
| :---: | :---: |
| ![Boundary Guard Live Demo](media/boundary_guard_demo.gif) | ![Boundary Guard Curve Demo](media/boundary_guard_curve_demo.gif) |

*Fig. 2c: Real-time `Boundary Guard` corridor adapting dynamically to steering angle through straightaways and curves (`BOUNDARY CLEAR`).*

---

## 6. Signal Filtering & Loop Frequency Synchronization

To eliminate pixel quantization jitter without degrading closed-loop stability, `control/filters.py` implements a **discrete-time First-Order Low-Pass Filter (`PT1Filter`)** paired with a **Steering Rate Limiter**:

$$RC = \frac{1}{2\pi f_c}, \qquad k = \frac{\Delta t}{RC + \Delta t}, \qquad y[k] = y[k-1] + k \cdot \bigl(x[k] - y[k-1]\bigr)$$

- **Nyquist-Safe Cutoff (`f_c = 6.0 Hz`):** Chosen strictly below the Nyquist limit of both a `30 Hz` loop (`15.0 Hz`) and a `20 Hz` loop (`10.0 Hz`).
- **Phase Lag vs. Equivalent Time Delay:** For a continuous first-order PT1 filter at $f_c = 6.0\text{ Hz}$, phase lag and equivalent time delay ($\tau_{\text{eq}} = |\phi| / (2\pi f)$) are:
  - at $f = 1.0\text{ Hz}$: $\phi = -9.46^\circ \implies \tau_{\text{eq}} \approx \mathbf{26.3\text{ ms}}$
  - at $f = 6.0\text{ Hz}$: $\phi = -45.00^\circ \implies \tau_{\text{eq}} \approx \mathbf{20.8\text{ ms}}$
  - at $f = 10.0\text{ Hz}$: $\phi = -59.04^\circ \implies \tau_{\text{eq}} \approx \mathbf{16.4\text{ ms}}$
  Removing redundant cascaded filters eliminated the `~150–200 ms` stacked lag of the earlier pipeline.
- **Approximate vs. Exact `dt`-Invariance:** The currently implemented $k = \Delta t / (RC + \Delta t)$ is a **backward-Euler** discretization, which is only **approximately** `dt`-invariant: for $f_c = 6.0\text{ Hz}$, its effective $-3\text{ dB}$ cutoff is $\approx 3.4\text{ Hz}$ at a `20 Hz` loop rate and $\approx 3.9\text{ Hz}$ at `30 Hz`, with a one-step response from rest of `0.653` (`20 Hz`) vs. `0.557` (`30 Hz`). Note that the `35.33%` match observed at `20 Hz` and `30 Hz` (`e1 = 0.3 m`, `e2 = 0.1 rad`, `v = 30 km/h`) is a **steady-state** value shared by any unity-DC-gain low-pass filter and does not prove transient `dt`-invariance.
  - **Recommended Code Change:** Replace with the exact zero-order-hold discretization $k = 1 - \exp(-\Delta t / RC)$, and verify by comparing **transient step responses over time** across `20 Hz` and `30 Hz` within a tight tolerance. `TODO(author): Add a unit test comparing transient PT1 step responses at 20 Hz and 30 Hz.`
- **Steering Rate Limiter (`2.2 rad/s`):** Caps single-step wheel jumps caused by momentary vision glitches.

![PT1 Frequency Response](media/fig1_pt1_frequency_response.png)

### Closed-Loop Latency Budget
| Pipeline Stage | Before (Cascaded LQR) | After (Current Pipeline) | Notes |
| :--- | :---: | :---: | :--- |
| Capture / render | `~100–136 ms` (combined w/ network) | `~100–136 ms` (combined w/ network) | `TODO(author): separate capture vs. network RTT` |
| Network transport | Included above | Included above | `TODO(author): measure socket RTT` |
| Vision processing (`BEV + Sliding Window`) | `TODO(author)` | `TODO(author)` | Per-frame OpenCV latency |
| `PT1Filter` (at `1 Hz`) | `~250–300 ms` (stacked smoothing) | `~26.3 ms` | Cascaded filters removed |
| Actuation (simulator steering lag) | `TODO(author)` | `TODO(author)` | Unity steering dynamics |
| **Total End-to-End Delay** | **`> 350 ms` (est.)** | **`> 126 ms` + vision/actuation** | `TODO(author): measure total step-to-actuator delay` |

### Smoothstep Lane Re-entry Ramp (Mode 2: Obstacle Avoidance)
When returning from the left lane back to the right lane (`returning_right`), an abrupt lane-target flip causes a step jump in `lateral_error`. Mode 2 applies a `2.8 s` **Smoothstep S-Curve** gain ramp:

$$g(t) = 0.15 + 0.85\,\bigl(3\tau^2 - 2\tau^3\bigr), \qquad \tau = \operatorname{clip}\!\left(\frac{t}{2.8},\; 0,\; 1\right)$$

> **NOTE(author):** Ramping a gain on `ctrl_lat_err` and `ctrl_hdg_err` temporarily reduces disturbance rejection during re-entry; ramping a lateral-offset reference is the standard alternative. Furthermore, smoothstep is $C^1$-continuous, whereas **smootherstep** ($6\tau^5 - 15\tau^4 + 10\tau^3$) is $C^2$-continuous (lower jerk) and is noted as a possible future improvement. Also note that `returning_right` triggers on front center/right ultrasonic clearance after `1.8 s` (or a `5.5 s` timeout) without a dedicated right-side blind-spot sensor check (`NOTE(author): confirm whether right-lane clearance is verified before re-entry`).

```mermaid
stateDiagram-v2
    [*] --> idle: target_lane = right
    idle --> avoiding_left: center lt 900cm OR right lt 675cm and left clear
    avoiding_left --> returning_right: clear 0.6s after 1.8s OR max hold 5.5s
    returning_right --> idle: 2.8s Smoothstep S-Curve complete
```
*Legend: `lt` denotes less than (`<`).*

![Smoothstep Return Ramp](media/fig3_obstacle_return_ramp.png)

---

## 7. Longitudinal PID & Curve Speed Physics

Implemented in `control/longitudinal.py`:

$$u_{\text{lon}} = K_p \, e_v + K_i \int e_v \, dt + K_d \frac{de_v}{dt} \qquad \bigl(K_p = 3.2\ \tfrac{\%}{\text{km/h}},\; K_i = 0.8\ \tfrac{\%}{\text{km/h}\cdot\text{s}},\; K_d = 0.0\ \tfrac{\%\cdot\text{s}}{\text{km/h}}\bigr)$$

where $e_v = v_{\text{target,eff}} - v_{\text{meas}}$ is in $\text{km/h}$ and $u_{\text{lon}}$ is in `% throttle`.

- **Derivative Kick Removal (`Kd = 0.0`):** Because AVIS reports speed as quantized integers (`14 ↔ 15 km/h`), any `Kd > 0` produced throttle spikes on integer transitions.
- **Conditional Integration Anti-Windup:** Integral accumulation (`integral_limit = 90.0`) pauses whenever throttle saturates at `±100%`, preventing overshoot.
- **Curve Speed Limiter with Straight-Line Deadzone:**
  $$v_{\text{curve,max}} = \begin{cases} 3.6 \sqrt{\dfrac{a_{\text{lat,max}}}{|\kappa|}}, & |\kappa| \ge 10^{-4}\text{ m}^{-1} \\[6pt] v_{\max}\ (\text{target\_speed\_kmh}), & |\kappa| < 10^{-4}\text{ m}^{-1} \end{cases}$$
  Small straight-line corrections (`< 14%` steering, `< 0.05 rad` heading) are ignored via a deadzone so straightaway acceleration is never artificially throttled.

### Future Work (Longitudinal Control)
- **Preview-Based Speed Profiling:** Replace nearest-curvature limiting with a forward-looking speed profile enforcing a bounded deceleration limit before sharp curves.
- **Targeted Conditional Anti-Windup:** Ensure integral accumulation pauses strictly when saturated *and* the error pushes further into saturation.
- **Derivative-on-Measurement:** If `Kd > 0` is ever needed despite quantized integer speed updates, apply the derivative to a low-pass-filtered speed measurement rather than raw `e_v`.

---

## 8. PID Toolbox (`pid_toolbox_gui.py`) — Algorithms & Control Theory

Located in `toolbox/pid_toolbox_gui.py` (Tkinter + Matplotlib), the Toolbox provides three engineering tabs inspired by MATLAB's PID Tuner / Blackbox analyzers:

1. **Live UDP Monitor (`127.0.0.1:25010 / 25011`):**
   - Streams real-time telemetry (`target_speed`, `actual_speed`, `lateral_error`, `heading_error`, lateral `k_lat`/`k_hdg` contributions, and longitudinal `P/I/D` terms) into 4 synchronized live charts.
   - Allows hot-patching controller gains (`Apply Live`), saving directly to `params.yaml`, and exporting CSV logs.
2. **Step Response & Log Comparison (Wiener Deconvolution):**
   - Instead of requiring open-loop step tests, `wiener_step_deconv()` estimates an **approximate, normalized closed-loop step response** directly from normal closed-loop driving CSV logs (comparing up to 10 runs simultaneously).
   - **Algorithm & Convention:** Splits setpoint $x(t)$ and measurement $y(t)$ into overlapping Hann-windowed segments, computes cross- and auto-power spectra using $S_{xy}(f) = \langle X^*(f)\,Y(f)\rangle$ (so $H = Y/X$), and applies Tikhonov-regularized **Wiener Deconvolution**:
     $$H(f) = \frac{S_{xy}(f)}{S_{xx}(f) + \lambda \max(S_{xx})}, \qquad s(t) = \int_0^t \mathcal{F}^{-1}\{H(f)\}(\tau)\, d\tau$$
   - **Identifiability & Excitation Caveats:** Wiener deconvolution requires a **persistently exciting** setpoint. For the longitudinal speed loop (`target_speed -> actual_speed`), speed changes provide excitation to estimate an approximate closed-loop step response. For lateral control, however, the reference is near zero ($e_{1,\text{ref}} \approx 0$), so the estimate instead captures the **disturbance (road curvature) $\to$ error** response and must not be read as a classic reference step response. Moreover, normalizing $s(t)$ discards DC gain information; future work should report magnitude-squared coherence $\gamma^2(f) = |S_{xy}(f)|^2 / (S_{xx}(f) S_{yy}(f))$ and confidence bands.
3. **Spectral Analyzer (FFT Noise Floor):**
   - Computes the Fast Fourier Transform (FFT) of `lateral_error`, `heading_error`, and `steering` to identify sensor/vision noise frequency bands, guiding the `PT1Filter` cutoff choice (`6.0 Hz`).

![PID Toolbox Live UDP Monitor](media/pid_toolbox_live.gif)

*Fig. 4b: Live `PID Toolbox` GUI (`29.4 Hz` UDP telemetry, 4-panel Speed / Error / Stanley+PP / PID curves, live gain tuning, and `Auto-Tune Stanley+PP (Live BO)`).*

---

## 9. Live Bayesian Optimization (`autotune_stanley.py`)

```mermaid
flowchart LR
    GP["Gaussian Process<br/>RBF Kernel"] -->|"Expected Improvement"| CAND["Select Candidate<br/>k_e, k_pp, k_d"]
    CAND -->|"UDP 25011"| RUN["10s Live Closed-Loop<br/>Evaluation"]
    RUN -->|"UDP 25010"| COST["Compute Cost J<br/>Normalized Curve RMSE + Jerk"]
    COST -->|"Update Observations"| GP
```

Instead of fitting an imperfect offline model from closed-loop logs, `autotune_stanley.py` performs **model-free closed-loop Bayesian Optimization** directly over the live UDP bridge (also accessible via the **`Auto-Tune Stanley+PP (Live BO)`** button in the Toolbox with thread-safe `_bo_lock` buffering):

- **Search Space (3D):** `(k_e, k_pp, lookahead_gain_s)` bounded to `[0.5, 3.5] × [0.5, 2.0] × [0.05, 0.30]`, evaluated over **8 live 10-second driving windows**.
- **Surrogate Model & Acquisition:** **Gaussian Process (GP)** with an **RBF kernel** (`lengthscale = 0.28`) + **Expected Improvement (`EI`)** acquisition function balancing exploration and exploitation.
- **Curve-Activated Objective Function:**
  Curve samples are isolated via `curve_mask = (|e2| > 0.04 rad) | (|steer| > 8%)` (activated when `≥ 15` curve samples exist; otherwise falling back to full-window MSE):
  $$J(\theta) = 0.35\,\frac{\overline{e_{1,\text{curve}}^2}}{\max\!\left(\overline{e_{2,\text{curve}}^2},\, 0.004\right)} + 0.10\,\frac{\max |e_{1,\text{curve}}|^2}{\max\!\left(\overline{e_{2,\text{curve}}^2},\, 0.004\right)} + 0.8\,\overline{u_{\text{norm}}^2} + 0.06\,\overline{\Delta u^2}$$
  where $u_{\text{norm}} = u_{\text{steer}} / 100 \in [-1, 1]$ and $\Delta u$ is the step-to-step steering percentage difference. Although $e_1^2 / e_2^2$ is dimensionally heterogeneous ($\text{m}^2 / \text{rad}^2$), it acts as an empirical normalized tracking ratio, while the floor $\max(\overline{e_2^2},\, 0.004\text{ rad}^2)$ prevents numerical blow-up on mild curves.

### Known BO Limitations & Planned Improvements
- **Endogenous Normalization & Masking:** Both $\overline{e_2^2}$ and `|steer| > 8%` are closed-loop controller outcomes, creating a potential perverse incentive (tolerating larger heading error lowers $J$). *Fix:* normalize and mask using **exogenous** perception curvature $\kappa$ and vehicle speed.
- **Sample Budget:** 8 evaluations in 3D is barely above random search. *Fix:* benchmark against a random-search baseline and plot best-so-far convergence.
- **GP Kernel & Noise Model:** `lengthscale = 0.28` is fixed in normalized $[0, 1]^3$ coordinates with a fixed `noise_var = 1e-3` (though outputs `y_norm` are standardized). *Fix:* adopt Matérn 5/2 with ARD and learned `WhiteKernel` noise.
- **Non-Stationary Windows:** Live 10 s windows span different track segments and speeds. *Fix:* evaluate at fixed speed, repeat runs, or replay identical segments.
- **Unjustified Weights & Safety:** Weights `0.35 / 0.10 / 0.8 / 0.06` lack a sensitivity analysis, and live exploration can test unstable gains. *Fix:* run a weight sensitivity study and add SafeOpt / hard abort thresholds.
- **Boundary-Hugging `k_pp`:** Tuned `k_pp` (`0.63 / 0.58`) sits near the lower search bound `0.5`. *Fix:* widen `BOUNDS` to `[0.2, 2.0]` and rerun.

---

## 10. How to Run

### Mode 1 — High-Speed / Race
```bash
cd control_workspace_stanley_pursuit
python main.py --drive --show-lane
```

### Mode 2 — Obstacle Avoidance
```bash
cd control_workspace_stanley_pursuit_obs_40
python main.py --drive --show-lane
```

### Optional Flags & Companion Tools
- **Preview mode (zero actuator commands):** `python main.py --preview --show-lane`
- **5-channel live HSV tuner:** `python main.py --drive --show-hsv`
- **Max-FPS headless mode (no OpenCV windows):** `python main.py --drive --no-lane`
- **Run with custom YAML preset:** `python main.py --drive --show-lane --params ../Parameters/params_avis17_100kmh.yaml`
- **Launch PID Toolbox GUI (in a second terminal):** `python -m toolbox.pid_toolbox_gui`
- **Launch standalone Bayesian Auto-Tuner:** `python autotune_stanley.py`

---

## 11. Results, Media & Team

### (a) Closed-Loop Performance Metrics
| Metric | Tuned Race Benchmark | Logged Run `211917` (90 s CSV) | Notes / Specification |
| :--- | :---: | :---: | :--- |
| **Track / Target Speed / Runs** | `TODO(author)` | `TODO(author): track`, `N = 1` run | Nominal lane width: `3.5 m` |
| **Lap Time (Competition Metric)** | `TODO(author)` | `TODO(author)` | `LapTimerWindow` (`lap_timer.py`) |
| **Lateral RMSE (`Lat RMSE`, mean ± std)** | `0.032 m` (`N = TODO`) | `0.118 m` (single run) | `3.7×` gap due to `TODO(author): verify run speed/gains` |
| **Max Lateral Error (`Max \|e₁\|`)** | `TODO(author)` | `0.787 m` (`22.5%` of `3.5 m` lane) | Peak transient excursion |
| **Steering Rate RMS (Jerk proxy)** | `TODO(author)` | `35.54 %/s` | Smooth steering without zig-zag |
| **Lane Departures** | `0` | `0` | `TODO(author): state formal departure threshold` |

### (b) Filter Design Properties
| Property | Value | Notes |
| :--- | :---: | :--- |
| **PT1 Equivalent Delay (`f_c = 6.0 Hz`)** | `26.3 ms` @ `1 Hz` (`-9.46°`) | `20.8 ms` @ `6 Hz` (`-45.0°`), `16.4 ms` @ `10 Hz` (`-59.0°`) |
| **Steady-State Consistency (`20` vs `30 Hz`)** | `35.33%` steady-state | Transient `dt`-invariance requires `1 - exp(-dt/RC)` |

### (c) Baseline Controller Comparison (`TODO(author): populate on identical track & target speed`)
| Controller | Track & Target Speed | `Lat RMSE` (mean ± std) | `Max \|e₁\|` | Steering Rate RMS | Lap Time | Departures (`N` runs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LQR (4-state bicycle)** | `TODO(author)` | `TODO(author)` | `TODO(author)` | `TODO(author)` | `TODO(author)` | `TODO(author)` |
| **Pure Pursuit Only** | `TODO(author)` | `TODO(author)` | `TODO(author)` | `TODO(author)` | `TODO(author)` | `TODO(author)` |
| **Stanley Only** | `TODO(author)` | `TODO(author)` | `TODO(author)` | `TODO(author)` | `TODO(author)` | `TODO(author)` |
| **Stanley + Pure Pursuit (Ours)** | `TODO(author)` | `0.118 m` (Run `211917`) | `0.787 m` | `35.54 %/s` | `TODO(author)` | `0` (`N = 1`) |

- **Speed Envelope Across AVIS Tracks:** Under the tight racing-circuit preset (`a_lat_max = 3.0 m/s²`), vehicle speed saturates around `44–45 km/h`; the curvature speed limit alone explains this (`a_lat,max = 3.0 m/s²` at `κ ≈ 0.02 m⁻¹` gives `v_max = 44.1 km/h`, `TODO(author): measure straight-line drag separately if applicable`). On wider straightaway segments with `a_lat_max = 10.0 m/s²` (AVIS Engine 1.7+ preset), peak speed reaches **`58.0 km/h`** (Fig. 5e).

### Limitations & Threats to Validity
- **Self-Referential Lateral Error:** `Lat RMSE` and `Max |e₁|` are computed from the **same BEV perception signal** used by the controller rather than an external simulator ground-truth pose (`TODO(author): evaluate against simulator ground-truth pose if exposed by AVIS`).
- **Flat-Road Homography & Scale Calibration:** The BEV pixel-to-meter scale assumes a flat road plane and fixed camera pitch; vehicle pitch under hard acceleration or braking shifts the homography and introduces transient `e₁` bias.
- **Fixed HSV Thresholds:** Static HSV ranges for yellow and white markings may degrade under changing lighting, shadows, or glare.
- **Experimental Scope & Sim-to-Real Gap:** Evaluation was performed on a single simulator (AVIS Engine), a small number of tracks and runs, using AVIS's idealized ultrasonic sensor model; `TODO(author): confirm whether BO tuning and evaluation shared the same track`. Real-world deployment would face tire slip, actuator deadband, and lighting variability.

### Computational Performance
| Component / Environment | Observed / Target Value | Notes |
| :--- | :---: | :--- |
| **Perception Frame Time** | `TODO(author)` ms/frame | BEV + Sliding Window + Yellow Tracker |
| **Control Loop Rate** | `30.0 Hz` target (`29.4 Hz` live HUD) | Measured in `PID Toolbox` (`Fig. 4b`) |
| **Hardware (CPU / GPU) & OS** | `TODO(author)` | Desktop Windows (`TODO(author): exact spec`) |
| **Software Stack** | `Python 3.13`, `OpenCV / NumPy / SciPy: TODO(author)` | `AVIS Engine: TODO(author): exact build` |

### Troubleshooting
- **`FileNotFoundError: params.yaml`:** Run `python main.py` from inside `control_workspace_stanley_pursuit/` or `control_workspace_stanley_pursuit_obs_40/`, or pass `--params <path>`.
- **Zero/No Movement in AVIS:** Ensure `--drive` is passed (without `--drive`, `main.py` runs in `--preview` mode and sends zero commands) and AVIS Server is listening on `127.0.0.1:25001`.
- **Tkinter Import Error on Linux:** Install `sudo apt install python3-tk`.
- **UDP Toolbox Shows No Data:** Verify `live_bridge.enabled: true` and ports `25010 / 25011` match in `params.yaml` and `pid_toolbox_gui.py`.

![Closed-Loop Telemetry Run](media/fig4_telemetry_tracking.png)

### Live Demo GIFs & Simulator Screenshots
![Race Mode Demo](media/race_demo.gif)

*Fig. 5a: High-speed cornering & lane-keeping demo in Race Mode (`Stanley + Pure Pursuit`, `Boundary Guard`, `Yellow Tracker`, and `Active Lane Mask`).*

![Curve Tracking Demo](media/curve_demo.gif)

*Fig. 5b: Smooth curve tracking demo showing real-time BEV centerline fitting, moving lookahead target dot, and `Boundary Guard` clearance.*

![Precision Cornering Demo](media/precision_cornering_demo.gif)

*Fig. 5c: Precision cornering demo at high speed with `Boundary Guard` and `Yellow Tracker` synchronized.*

![Obstacle Avoidance Demo](media/obstacle_demo.gif)

*Fig. 5d: Live obstacle avoidance maneuver — early ultrasonic detection, left-lane overtake, and smooth `2.8 s` S-curve re-entry into the main lane.*

![58 km/h Precision Cornering](media/high_speed_cornering_58kmh.jpg)

*Fig. 5e: Precision corner entry at `58.0 km/h` (`Steering: -3 / -4`, `Target 179 / Yellow 161`, `BOUNDARY CLEAR`, AVIS Info Panel open).*

![Full System Obstacle Avoidance View](media/obstacle_avoidance_view.jpg)

*Fig. 5f: Full closed-loop obstacle-avoidance pipeline in AVIS Engine (`40.0 km/h`, `Lap Timer`, `Road Mask`, `Yellow Tracker`, `Boundary Guard`, and `Active Lane Mask`).*

![High-Speed Curve Cornering View](media/curve_cornering_view.jpg)

*Fig. 5g: Left-curve tracking in AVIS Engine (`42.0 km/h`, `Stanley + Pure Pursuit`, `Boundary Guard: BOUNDARY CLEAR`, `Yellow Tracker`, and `Active Lane Mask`).*

### Nomenclature
| Symbol | Description | Unit |
| :--- | :--- | :---: |
| $e_1$ | Cross-track lateral error (`> 0` right of vehicle) | $\text{m}$ |
| $e_2$ | Blended heading error (`> 0` right of vehicle) | $\text{rad}$ |
| $\theta_{\text{tan}},\, \alpha_{\text{pp}}$ | Path-tangent heading and Pure Pursuit bearing | $\text{rad}$ |
| $\kappa$ | Estimated road curvature | $\text{m}^{-1}$ |
| $L$ | Vehicle wheelbase (`2.7`) | $\text{m}$ |
| $L_{d,\min}$ | Minimum Pure Pursuit lookahead distance (`2.4`) | $\text{m}$ |
| $L_d(v)$ | Speed-adaptive Pure Pursuit lookahead distance | $\text{m}$ |
| $k_d$ | Lookahead speed-gain time constant (`lookahead_gain_s`) | $\text{s}$ |
| $v_{\text{soft}}$ | Stanley low-speed softening velocity (`2.5`) | $\text{m/s}$ |
| $\delta_{\max}$ | Maximum steering angle (`0.55`) | $\text{rad}$ |
| $k_e$ | Stanley cross-track gain (`1.89` Race / `2.44` Obstacle) | $\text{s}^{-1}$ |
| $k_{\text{pp}}$ | Pure Pursuit dimensionless scaling weight | — |
| $k_{\text{lat}},\, k_{\text{hdg}}$ | Logged lateral & heading steering term contributions | $\%$ |
| $u_{\text{norm}}$ | Normalized steering command (`steer / 100`) | — |
| $\text{curve\_blend}$ | Tangent-to-pursuit heading blend weight | — |
| $\text{look\_frac}$ | Speed-adaptive BEV image row fraction (from top) | — |
| $f_c$ | PT1 low-pass filter cutoff frequency (`6.0`) | $\text{Hz}$ |
| $a_{\text{lat,max}}$ | Maximum permissible lateral acceleration | $\text{m/s}^2$ |

### Competition Achievement & Team — Parvan

- **Event:** FIRA FUM CUP 2026 — Robotics & Innovation Boot Camp (December 16–17, 2026)
- **Venue:** Faculty of Engineering, Ferdowsi University of Mashhad, Iran
- **Result:** **3rd Place — Autonomous Cars Challenge Simulation (Pro)** (Verify Certificate: [`AWD-T252HCCAZA`](https://events.avisengine.com/verify/award/AWD-T252HCCAZA))

| Member | Role | GitHub |
| :--- | :--- | :--- |
| **Mohsen Mirmehrabi** | Control Architecture, Bayesian Optimization & Integration | [@Mmirmehrabi](https://github.com/Mmirmehrabi) |
| **Mehrshad Tanjoo** | Computer Vision (BEV, HSV, Boundary Guard) | [@Mehrshad-Tanjoo](https://github.com/Mehrshad-Tanjoo) |

| Team Parvan — FIRA FUM CUP 2026 Finalist | Certificate of Award (3rd Place — Pro) |
| :---: | :---: |
| ![Team Parvan — FIRA FUM CUP 2026](media/photo_5845756764433880928_y.jpg) | ![FIRA FUM CUP 2026 Certificate of Award — Team Parvan](media/photo_5845756764433880927_w.jpg) |

*Team Parvan (Mohsen Mirmehrabi & Mehrshad Tanjoo) — 3rd Place in Autonomous Cars Challenge Simulation (Pro), VAHDANI CUP / FIRA FUM CUP 2026.*

### License & Citation
- **License:** `TODO(author): add LICENSE file (e.g., MIT) and specify license here.`

```bibtex
@misc{parvan2026firafum,
  title  = {FIRA FUM CUP 2026 Autonomous Driving Control System on AVIS Engine},
  author = {Mirmehrabi, Mohsen and Tanjoo, Mehrshad},
  year   = {2026},
  url    = {https://github.com/Parvan-X/FIRA-FUM-CUP-Autonomous-Car-Simulation-Based-on-AVIS-Engine-2026-PID-Toolbox-Stanley-Pure-Pursuit}
}
```
