# Autonomous Driving Control System — FIRA FUM CUP 2026 (AVIS Engine)

[![Award](https://img.shields.io/badge/FIRA%20FUM%20CUP%202026-3rd%20Place%20(Pro)-CD7F32.svg)](https://events.avisengine.com/verify/award/AWD-T252HCCAZA)
[![Python 3.13](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/Vision-OpenCV%20BEV-green.svg)](https://opencv.org/)
[![Control](https://img.shields.io/badge/Control-Stanley%20%2B%20Pure%20Pursuit%20%2B%20PID-orange.svg)](#4-lateral-control-from-lqr-to-stanley--pure-pursuit)
[![AutoTune](https://img.shields.io/badge/AutoTune-Bayesian%20Optimization%20(GP%2BEI)-purple.svg)](#9-live-bayesian-optimization-autotune_stanleypy)

A full-stack autonomous driving, lane-keeping, obstacle-avoidance, and live control-tuning framework developed for the **FIRA FUM CUP 2026** simulation challenge on **AVIS Engine**.

> **Abstract:** In vision-in-the-loop AVIS Engine runs, a model-based Linear Quadratic Regulator (LQR) suffered from vehicle/tire parameter mismatch, `~100–136 ms` simulator/network latency, and `~17.8 Hz` asynchronous camera updates inside a `30 Hz` loop (`~40.8%` duplicate frames, estimated), which corrupted differentiated state derivatives. This repository documents the transition to a derivative-free geometric **Stanley + Pure Pursuit** lateral controller (subject to pending baseline comparisons on identical tracks), coupled with a discrete **PT1** low-pass filter (`f_c = 6.0 Hz`), a quantized-speed-safe **PID** longitudinal controller, BEV polynomial centerline tracking with a speed-adaptive moving target dot, a **Wiener-regularized / FFT PID Toolbox**, and **Live Bayesian Optimization (GP + EI)**. Two competition configurations are provided: **High-Speed Race** and **Obstacle Avoidance** with a `2.8 s` smoothstep S-curve lane re-entry.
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
11. [Results & Media](#11-results--media)
12. [Validation & Reproducibility](#12-validation--reproducibility)
13. [Competition Achievement, Team & Citation](#13-competition-achievement-team--citation)

---

## 1. Installation & Requirements

Tested on **Python 3.13** with version-constrained `requirements.txt` (`numpy==2.2.4`, `scipy==1.15.3`, `opencv-python>=4.10.0.84`, `PyYAML==6.0.2`, `matplotlib==3.10.1`). Navigate into either workspace folder and install the required packages:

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
> - **AVIS Engine Simulator Setup:** Tested across **AVIS Engine `1.2.7`, `1.2.8`, and `1.2.9`**:
>   - **Race Mode (`control_workspace_stanley_pursuit`):** runs on `1.2.7`, `1.2.8`, and `1.2.9`.
>   - **Obstacle Avoidance Mode (`control_workspace_stanley_pursuit_obs_40`):** runs on `1.2.8` and `1.2.9`.
>   Launch AVIS Engine, open the Info/Server panel, and start the TCP server at `127.0.0.1:25001` before running `main.py`.
> - **Reproducibility & Seeds:** `autotune_stanley.py` uses `np.random.default_rng` for candidate sampling (a fixed CLI seed is not currently exposed).

---

## 2. Repository Structure & Two Competition Modes

```text
├── control_workspace_stanley_pursuit/         # Mode 1: High-Speed / Race Mode
│   ├── api/                                   # AVIS TCP socket client & clamping
│   ├── control/                               # Stanley+PP, PID, PT1Filter, LiveTuningBridge
│   ├── perception/                            # BEV LaneDetector (2nd-order poly), BoundaryGuard, optional NURBS (disabled)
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

> **Note on Presets & Workspace Hygiene:** In `Parameters/params_avis17_100kmh.yaml`, `100 km/h` is the **commanded `target_speed_kmh` setpoint**; both the `60 km/h` and `100 km/h` presets can peak near `58.0 km/h` when curve-limited. As a future codebase hygiene improvement, the two near-duplicate workspaces (`control_workspace_stanley_pursuit` and `control_workspace_stanley_pursuit_obs_40`) should be merged into a single codebase selected via a `--mode` / YAML flag, with automated CI running `test_offline.py`.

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
    PERC -->|"e1, e2, curvature"| FILT["Signal Conditioning<br/>PT1Filter 6.0 Hz<br/>dt-aware"]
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
2. **Network & Simulator Latency:** End-to-end rendering and socket latency (`~100–136 ms`), combined with `~150–200 ms` of stacked smoothing filters (`~250–336 ms` total delay), severely eroded closed-loop phase margin and induced corner zig-zagging at higher speeds.
3. **Asynchronous Vision Sampling:** Although the control loop executed at `30 Hz`, the AVIS camera updated at an estimated `~17.8 Hz` (**~40.8% duplicate frames**). Differentiating stepped $e_1$ and $e_2$ signals injected artificial spikes into $\dot{e}_1$ and $\dot{e}_2$.

### Implemented Stanley–Pure Pursuit Hybrid Controller
In `control/stanley_pursuit.py`, LQR was replaced by an **implemented Stanley–Pure Pursuit hybrid lateral controller** (distinct from a classical standalone Stanley or classical Pure Pursuit controller).

1. **Purpose:** Provide derivative-free lateral path tracking without relying on uncertain bicycle tire-stiffness parameters ($C_f, C_r$) or noisy numerical derivatives ($\dot{e}_1, \dot{e}_2$).
2. **Theory:** The controller sums two geometric steering contributions—a lookahead curvature-anticipation term ($\delta_{\text{pp}}$) and a speed-attenuated cross-track correction term ($\delta_{\text{st}}$):

$$\delta_{\text{raw}}(t) = \underbrace{k_{\text{pp}} \cdot \arctan\!\left(\frac{2 L \sin(e_2)}{L_d(v)}\right)}_{\delta_{\text{pp}}\ (\text{rad})} + \underbrace{\arctan\!\left(\frac{k_e \, e_1}{v + v_{\text{soft}}}\right)}_{\delta_{\text{st}}\ (\text{rad})}$$

$$L_d(v) = L_{d,\min} + k_{d}\, v \quad \left(L = 2.7\text{ m},\; L_{d,\min} = 2.4\text{ m},\; v_{\text{soft}} = 2.5\text{ m/s}\right)$$

3. **Implementation:** `StanleyPursuitController.compute()` filters $e_1, e_2$ via `PT1Filter`, evaluates $\delta_{\text{pp}} + \delta_{\text{st}}$ in radians, saturates to $\pm\delta_{\max}$ (`0.55 rad`), enforces a `2.2 rad/s` steering rate limit, and maps to AVIS percentage commands:
   $$u_{\text{steer}} = \mathrm{clamp}\!\left(\frac{\delta_{\text{limited}}}{\delta_{\max}} \times 100,\; -100,\; +100\right)\ [\%]$$
   - **Sign Conventions & Blended Angle $e_2$:** $e_1 > 0$ when the lane center is to the **right**; $e_2 > 0$ when the target/lane heading points **right**; $u_{\text{steer}} > 0$ commands **right** steering (`steer_sign = +1.0`). In `lane_detector.py`, $e_2 = (1 - w_{\text{blend}})\,\theta_{\text{tan}} + w_{\text{blend}}\,\alpha_{\text{pp}}$, where $w_{\text{blend}}$ corresponds to `curve_blend`.
4. **Parameters:**
   - $k_{\text{pp}}$ (`0.63` Race, `0.58` Obstacle): **dimensionless** scaling weight on the Pure Pursuit term.
   - $k_e$ (`1.89 s⁻¹` Race, `2.44 s⁻¹` Obstacle): cross-track gain in **$\text{s}^{-1}$ (Hz)** so $k_e e_1$ is dimensionally consistent with $v + v_{\text{soft}}$ ($\text{m/s}$).
   - $L_{d,\min} = 2.4\text{ m}$, $k_d$ (`0.238 s` Race, `0.220 s` Obstacle), $v_{\text{soft}} = 2.5\text{ m/s}$, $\delta_{\max} = 0.55\text{ rad}$.
5. **Assumptions:** Assumes kinematic steering geometry holds at low-to-moderate lateral accelerations and that `100%` AVIS steering command corresponds to $\delta_{\max} = 0.55\text{ rad}$.
6. **Results:** Logged Run `211917` recorded a `0.118 m` lateral RMSE, `0.787 m` maximum absolute lateral error, and `0` lane departures (`N = 1` recorded run). A separate `0.032 m` lateral RMSE benchmark value is also noted as a distinct reference (track, config, and run count not archived).

> **Calibration Note:** Classical geometric Pure Pursuit has unit gain ($k_{\text{pp}} = 1.0$). The tuned values $k_{\text{pp}} \approx 0.58\text{–}0.63$ suggest a possible mismatch in the `steering % -> actual wheel angle` mapping (the code assumes `100% = 0.55 rad`, which has not been calibrated). A static steering-calibration test in AVIS (steady-state circle: yaw rate vs. steering command) is recommended as future work to measure the true effective $\delta_{\max}$.

### Linearized Closed-Loop Analysis (Analytical Model Only)
> **Important:** The natural frequencies ($\omega_n$) and damping ratios ($\zeta$) below are **analytical results of a simplified linearized model**, not experimentally measured stability characteristics, and **must not be presented as proof of closed-loop stability** of the actual simulator/vehicle system.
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

Because this linearized model neglects simulator latency and steering actuator lag, it provides an **optimistic** stability bound. Moreover, this linearization holds only near `curve_blend ≈ 0`; in curves, $\alpha_{\text{pp}}$ already embeds cross-track offset, so the Stanley term partly double-counts it. Estimating the closed-loop delay margin with the `~100–136 ms` latency remains future work.

![Stanley and Pure Pursuit Curves](media/fig2_stanley_pursuit_curves.png)

---

## 5. Computer Vision: BEV, Centerline Curve, Moving Target Dot & Safety Guards

1. **Purpose:** Extract lane lateral offset $e_1$, blended heading error $e_2$, and road curvature $\kappa$ robustly from raw RGB camera frames without neural network inference, while monitoring lane-boundary clearance in real time.
2. **Theory:** Uses a planar homography to project the forward road trapezoid into a symmetric Bird's-Eye View (BEV), isolates yellow/white lane markings in HSV color space, and fits a centerline curve $x_{\text{center}}(y) = ay^2 + by + c$ according to sample availability:
   - `>= 4` valid samples: 2nd-order polynomial (`np.polyfit(..., 2)`)
   - `2–3` valid samples: linear approximation (`np.polyfit(..., 1)`)
   - `1` valid sample: constant-position estimate
   Metric curvature is then approximated as $\kappa = 2a_m / (1 + (2a_m y_{\text{look}} + b_m)^2)^{3/2}$ using the configured lane-width reference (`3.5 m`) and estimated pixel lane width, so its accuracy depends on lane-width estimation, perspective calibration, and the flat-road assumption.
3. **Implementation (`perception/lane_detector.py`, `perception/boundary_guard.py`):**
   - **Symmetric BEV Warp (`BEV_SRC_FRAC`):** Centered at `0.50` (`(0.29, 0.45), (0.71, 0.45), (0.90, 0.74), (0.10, 0.74)`).
   - **Dual HSV Masking & 8-Window Sliding Search:** Independently tracks yellow center (`[15, 70, 105]..[38, 255, 255]`) and white edge (`[0, 0, 185]..[180, 55, 255]`) with lane-width EMA memory (`_ema_lane_width_px`) and a `0.42 × active_width` clearance floor.
   - **Moving Red Lookahead Target Dot & Cyan Vector:** Slides along the green polynomial at speed-adaptive row fraction $f_{\text{look}} = \mathrm{clip}(0.58 - 0.008\,\max(0, v_{\text{km/h}} - 15), 0.22, 0.58)$ (smoothed with `0.45 / 0.55` EMA), approximately matching $L_d(v)$ (`3.15 → 5.85 m` vs. `3.39 → 6.37 m`, `0.24–0.52 m` closer). Blends tangent heading $\theta_{\text{tan}}$ and pursuit bearing $\alpha_{\text{pp}} = \mathrm{atan2}(x_{t,m}, y_{t,m})$ via `curve_blend = min(1.0, |far_x - near_x| / 0.60)`.
   - **Front-Perspective `Yellow Tracker` & `Boundary Guard`:** Hood-view median+EMA yellow tracking (`[20, 120, 140]..[35, 255, 255]`). `BoundaryGuard` monitors the predicted vehicle corridor (`0.6 m .. 2.0 m`) using current steering and a bicycle turning-radius approximation, computing `correction_m` for visualization/logging; in the current implementation, `correction_m` is **not** directly added to the lateral controller's steering command, so `BoundaryGuard` operates as a safety-monitoring and warning mechanism rather than an active steering controller.
4. **Parameters:** `lane_width_meters = 3.5 m`, `bev_horizon_m = 7.5 m`, `n_windows = 8`, `minpix = 10`, EMA weights `0.2/0.8` (width), `0.45/0.55` (target dot), `0.30/0.70` (yellow tracker).
5. **Assumptions:** Assumes a flat road plane (fixed homography), consistent lighting/HSV contrast, and lane width near `3.5 m`.
6. **Results:** Stable dual-line tracking through straightaways and tight curves (`Fig. 2b`, `Fig. 2c`) without falling onto green roadside grass.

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

1. **Purpose:** Attenuate high-frequency pixel quantization jitter from vision without introducing the `~150–200 ms` stacked phase lag of earlier cascaded filters.
2. **Theory & Discrete-Time Behavior:** `control/filters.py` implements a **backward-Euler** discrete-time first-order low-pass filter (`PT1Filter`) paired with a steering rate limiter:

$$RC = \frac{1}{2\pi f_c}, \qquad k = \frac{\Delta t}{RC + \Delta t}, \qquad y[k] = y[k-1] + k \cdot \bigl(x[k] - y[k-1]\bigr)$$

3. **Implementation & Actual Backward-Euler Behavior:**
   - **Design Parameter vs. Actual Discrete Cutoff:** Because the camera updates at `~17.8 Hz` (vision Nyquist `~8.9 Hz`), post-sampling filtering cannot undo aliasing already in the camera stream. Here `f_c = 6.0 Hz` is a nominal design parameter—not the exact discrete $-3\text{ dB}$ cutoff. Under backward-Euler discretization ($k = \Delta t / (RC + \Delta t)$), the true $-3\text{ dB}$ cutoff is $\approx 3.74\text{ Hz}$ at a `20 Hz` loop rate and $\approx 4.12\text{ Hz}$ at `30 Hz`, with a gain of $\approx 0.57\text{–}0.58$ at `6 Hz`. The zero-frequency limiting group delay equals $RC \approx 26.5\text{ ms}$. The finite-frequency group delay at `1 Hz` is approximately `25.2 ms` at `20 Hz` and `25.7 ms` at `30 Hz`, whereas the continuous ideal figures (`20.8 ms` @ `6 Hz`, `16.4 ms` @ `10 Hz`) apply only to the continuous prototype. One-step response from rest: `0.653` (`20 Hz`) vs. `0.557` (`30 Hz`).
   - **Discretization Limitation:** The current implementation uses **backward-Euler** discretization ($k = \Delta t / (RC + \Delta t)$), which is only approximately `dt`-invariant. Exact zero-order-hold (ZOH) discretization using $k = 1 - \exp(-\Delta t / RC)$ is an alternative method that is **not** implemented in the current project.
4. **Parameters:** `input_lpf_hz = 6.0 Hz` (nominal design parameter), `steer_rate_limit_rad_s = 2.2 rad/s`.
5. **Assumptions:** Assumes steering maneuvers lie well below `~3–4 Hz` and single-step vision glitches should be capped by the `2.2 rad/s` rate limit.
6. **Results:** Replacing the earlier cascaded smoothing filters (`~150–200 ms` filter-only lag) with a single PT1 stage reduced filter lag to `~26 ms` (saving `~125–175 ms`) and reduced observed corner oscillation.

![PT1 Frequency Response](media/fig1_pt1_frequency_response.png)

### Closed-Loop Latency Budget
| Pipeline Stage | Before (Cascaded LQR) | After (Current Pipeline) | Notes |
| :--- | :---: | :---: | :--- |
| Capture / render & network | `~100–136 ms` | `~100–136 ms` | Combined capture + socket RTT estimate |
| Vision processing (`BEV + Sliding Window`) | Not measured | Not measured | Per-frame OpenCV latency |
| Smoothing / `PT1Filter` (at `1 Hz`) | `~150–200 ms` (cascaded) | `~26 ms` (single PT1) | Saves `~125–175 ms` |
| Actuation (simulator steering lag) | Not measured | Not measured | Unity steering dynamics |
| **Total End-to-End Delay** | **`~250–336 ms` + vision/act.** | **`~126–162 ms` + vision/act.** | End-to-end step-to-actuator delay not directly measured |

### Smoothstep Lane Re-entry Ramp (Mode 2: Obstacle Avoidance)
When returning from the left lane back to the right lane (`returning_right`), an abrupt lane-target flip causes a step jump in `lateral_error`. Mode 2 applies a `2.8 s` **Smoothstep S-Curve** gain ramp:

$$g(t) = 0.15 + 0.85\,\bigl(3\tau^2 - 2\tau^3\bigr), \qquad \tau = \mathrm{clip}\!\left(\frac{t}{2.8},\; 0,\; 1\right)$$

> **Design Note:** Ramping a gain on `ctrl_lat_err` and `ctrl_hdg_err` temporarily reduces disturbance rejection during re-entry; ramping a lateral-offset reference is the standard alternative. Furthermore, smoothstep is $C^1$-continuous, whereas **smootherstep** ($6\tau^5 - 15\tau^4 + 10\tau^3$) is $C^2$-continuous (lower jerk) and is noted as a possible future improvement. Also note that `returning_right` triggers on front center/right ultrasonic clearance after `1.8 s` (or a `5.5 s` timeout) without a dedicated right-side blind-spot sensor check.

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

1. **Purpose:** Track target speed smoothly on straightaways while automatically limiting speed in curves to respect lateral acceleration bounds.
2. **Theory:** Uses a discrete PID speed regulator ($e_v = v_{\text{target,eff}} - v_{\text{meas}}$ in $\text{km/h}$, $u_{\text{lon}}$ in `% throttle`) combined with a kinematic lateral-acceleration speed cap:

$$u_{\text{lon}} = K_p \, e_v + K_i \int e_v \, dt + K_d \frac{de_v}{dt} \qquad \bigl(K_p = 3.2\ \tfrac{\%}{\text{km/h}},\; K_i = 0.8\ \tfrac{\%}{\text{km/h}\cdot\text{s}},\; K_d = 0.0\ \tfrac{\%\cdot\text{s}}{\text{km/h}}\bigr)$$

$$v_{\text{curve,max}} = \begin{cases} 3.6 \sqrt{\dfrac{a_{\text{lat,max}}}{|\kappa|}}, & |\kappa| \ge 10^{-4}\text{ m}^{-1} \\[6pt] v_{\max}\ (\text{target speed}), & |\kappa| < 10^{-4}\text{ m}^{-1} \end{cases}$$

3. **Implementation (`control/longitudinal.py`):**
   - **Derivative Kick Removal (`Kd = 0.0`):** Because AVIS reports speed as quantized integers (`14 ↔ 15 km/h`), any `Kd > 0` produced throttle spikes on integer transitions.
   - **Conditional Integration Anti-Windup:** Integral accumulation (`integral_limit = 90.0`) is paused whenever the throttle command is saturated (`±100%`) and the current error would drive the output further into saturation; when the error acts in the opposite direction to bring the output back out of saturation, integral updating resumes.
   - **Curve Speed Cap:** Clamped below by `min_curve_speed_kmh` (`12.0 km/h`). This is a local curvature-based speed limitation and does not implement a forward-looking braking-distance or preview speed profile.
   - **Straight-Line Deadzone:** Small steering corrections (`< 14%` steering, `< 0.05 rad` heading) are ignored in the curvature cap so straightaway acceleration is never artificially throttled.
4. **Parameters:** `kp = 3.2`, `ki = 0.8`, `kd = 0.0`, `integral_limit = 90.0`, `min_curve_speed_kmh = 12.0 km/h`, `max_lateral_accel_ms2` is profile-dependent and configuration-driven (`10.0 m/s²` in the two active workspace YAML configurations, not necessarily every preset in `Parameters/`).
5. **Assumptions:** Assumes steady-state cornering ($v^2 |\kappa| \le a_{\text{lat,max}}$) and no preview deceleration horizon beyond the immediate curvature estimate.
6. **Results:** Eliminated throttle chatter from quantized speed steps and enabled smooth straight-line acceleration up to curve-limited speeds (`44–45 km/h` on tight circuits; `58.0 km/h` peak in `Fig. 5e`).

### Future Work (Longitudinal Control)
- **Preview-Based Speed Profiling:** Replace nearest-curvature limiting with a forward-looking speed profile enforcing a bounded deceleration limit before sharp curves.
- **Derivative-on-Measurement:** If `Kd > 0` is ever needed despite quantized integer speed updates, apply the derivative to a low-pass-filtered speed measurement rather than raw `e_v`.

---

## 8. PID Toolbox (`pid_toolbox_gui.py`) — Algorithms & Control Theory

1. **Purpose:** Provide real-time telemetry visualization, live gain tuning over UDP, and post-run frequency/step diagnostics without modifying controller code.
2. **Theory (Closed-Loop Response Estimation vs. Open-Loop Plant ID):**
   - `wiener_step_deconv()` computes Hann-windowed cross- and auto-power spectra using $S_{xy}(f) = \langle X^*(f)\,Y(f)\rangle$ (so $H = Y/X$) and applies **Wiener-Regularized Frequency-Response Estimation**:
     $$H(f) = \frac{S_{xy}(f)}{S_{xx}(f) + \lambda \max(S_{xx})}, \qquad s(t) = \int_0^t \mathcal{F}^{-1}\{H(f)\}(\tau)\, d\tau$$
   - **Scope & Important Distinction:** Estimating a **closed-loop input-output response** from logged setpoint/measurement pairs is **not** interchangeable with identifying the **open-loop plant**. The current implementation applies `wiener_step_deconv()` **only to the longitudinal speed loop** ($x(t) = v_{\text{target}}(t)$, $y(t) = v_{\text{actual}}(t)$). Although lateral error signals are plotted in the Toolbox for visualization and comparison, **Wiener-regularized frequency-response estimation is not executed on the lateral loop** (any lateral disturbance-to-error interpretation is strictly theoretical).
3. **Implementation (`toolbox/pid_toolbox_gui.py`):**
   - **Live UDP Monitor (`127.0.0.1:25010 / 25011`):** 4 synchronized plots (Speed, Lateral/Heading error, Stanley+PP terms, PID terms) with `Apply Live`, `Save params.yaml`, and `Export CSV`.
   - **Step Response & Log Comparison:** Compares up to 10 CSV runs via `wiener_step_deconv()`.
   - **Spectral Analyzer (FFT):** Plots signal power spectra to inspect noise bands.
4. **Parameters:** `window_ms = 5000.0 ms`, Hann windowing with `50%` overlap (`hop = win_n // 2`), regularization `reg_frac = 0.002`.
5. **Assumptions:** Requires a **persistently exciting** input (`std(x) >= 1e-4`); normalizing $s(t)$ discards DC gain information. Future work should report magnitude-squared coherence $\gamma^2(f) = |S_{xy}(f)|^2 / (S_{xx}(f) S_{yy}(f))$ and confidence bands.
6. **Results:** Used live at `29.4 Hz` (`Fig. 4b`) to monitor `Lat RMSE`, inspect steering smoothness, and trigger live Bayesian tuning.

![PID Toolbox Live UDP Monitor](media/pid_toolbox_live.gif)

*Fig. 4b: Live `PID Toolbox` GUI (`29.4 Hz` UDP telemetry, 4-panel Speed / Error / Stanley+PP / PID curves, live gain tuning, and `Auto-Tune Stanley+PP (Live BO)`).*

---

## 9. Live Bayesian Optimization (`autotune_stanley.py`)

```mermaid
flowchart LR
    GP["Gaussian Process<br/>RBF Kernel"] -->|"Expected Improvement"| CAND["Select Candidate<br/>k_e, k_pp, k_d"]
    CAND -->|"UDP 25011"| RUN["10s Live Closed-Loop<br/>Evaluation"]
    RUN -->|"UDP 25010"| COST["Compute Cost J<br/>Normalized Curve Error + Steering Variation"]
    COST -->|"Update Observations"| GP
```

1. **Purpose:** Search for **useful controller parameters** (`k_e, k_pp, k_d`) directly on live closed-loop runs without building an explicit vehicle dynamics model. With an 8-evaluation budget in 3D, this procedure is a practical heuristic search and **does not establish global optimality or prove superiority over other optimization methods**.
2. **Theory:** Models the unknown empirical cost $J(\theta)$ with a **Gaussian Process (GP)** surrogate (RBF kernel) and selects each next candidate $\theta$ by maximizing **Expected Improvement (`EI`)** over `n_cand = 1200` random samples.
   - **Curve-Activated Empirical Objective Function:** Curve samples are isolated via `curve_mask = (|e2| > 0.04 rad) | (|steer| > 8%)` (activated when `≥ 15` curve samples exist; otherwise falling back to full-window MSE). Note that the ratio $\overline{e_{1,\text{curve}}^2} / \max(\overline{e_{2,\text{curve}}^2}, 0.004)$ is dimensionally heterogeneous ($\text{m}^2 / \text{rad}^2$) and is therefore an **empirical, unit-dependent weighting heuristic** rather than a physically dimensionless tracking metric:
     $$J(\theta) = 0.35\,\frac{\overline{e_{1,\text{curve}}^2}}{\max\!\left(\overline{e_{2,\text{curve}}^2},\, 0.004\right)} + 0.10\,\frac{\max |e_{1,\text{curve}}|^2}{\max\!\left(\overline{e_{2,\text{curve}}^2},\, 0.004\right)} + 0.8\,\overline{u_{\text{norm}}^2} + 0.06\,\overline{\Delta u^2}$$
     where $u_{\text{norm}} = u_{\text{steer}} / 100 \in [-1, 1]$ and $\Delta u = u_k - u_{k-1}$ is the step-to-step steering percentage difference. Note that $\overline{\Delta u^2}$ serves as a **steering-variation penalty** and should **not** be interpreted as physical steering jerk (since it is not normalized by $\Delta t$). Because both the curve mask and normalization use closed-loop signals, $J(\theta)$ is an **empirical controller-dependent performance measure** rather than a purely geometric or physically dimensionless tracking metric, while the floor $\max(\overline{e_2^2},\, 0.004\text{ rad}^2)$ prevents numerical blow-up on mild curves.
3. **Implementation (`autotune_stanley.py`, `pid_toolbox_gui.py`):** Evaluates **8 live 10-second windows** over UDP (`25010 / 25011`), using thread-safe `_bo_lock` buffering when launched from the Toolbox's **`Auto-Tune Stanley+PP (Live BO)`** button.
4. **Parameters:** Search bounds `[0.5, 3.5] × [0.5, 2.0] × [0.05, 0.30]`, normalized RBF `lengthscale = 0.28`, `noise_var = 1e-3`, exploration margin `0.01`.
5. **Assumptions:** Assumes 10 s windows are comparable across runs and that fixed RBF hyperparameters approximate the noisy closed-loop cost surface.
6. **Results:** Found experimentally tuned candidate parameter sets—`(k_e=1.89, k_pp=0.63, k_d=0.238)` (Race) and `(k_e=2.44, k_pp=0.58, k_d=0.220)` (Obstacle)—specific to the tested simulator conditions, track segments, vehicle configuration, and evaluation windows rather than mathematically proven global optima.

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

## 11. Results & Media

### (a) Closed-Loop Performance Metrics
| Metric | Logged Race Run `205433` (AVIS `1.2.9`) | Logged Race Run `064416` (61 min) | Logged Race Run `211917` (97 s) | Logged Obstacle Run `052630` (AVIS `1.2.9`) | Logged Obstacle Run `221927` (`idle` seg.) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Duration / Samples / Mean Rate** | `1260.6 s` (`36,122`, `28.66 Hz`) | `3665.4 s` (`107,580`, `29.35 Hz`) | `96.8 s` (`2,758`, `28.50 Hz`) | `1113.1 s` (`32,806`, `29.47 Hz`) | `92.7 s` (`2,739`, `29.56 Hz`) |
| **Peak / Mean Actual Speed** | `75.0` / `36.81 km/h` | `89.0` / `50.00 km/h` | — | `62.0` / `24.28 km/h` | `75.0` / `47.88 km/h` |
| **Reported Best Lap Time (AVIS `1.2.9` Race Map)** | **`1:15` (`75 s`, Race)** | — | — | **`1:45` (`105 s`, Obstacle)** | — |
| **Lateral RMSE (`Lat RMSE`)** | `0.117 m` | `0.163 m` | `0.118 m` | `2.194 m`* | `0.104 m` |
| **Max Lateral Error (`Max \|e₁\|`)** | `0.998 m` | `1.604 m` | `0.787 m` | `3.500 m`* | `1.428 m` |
| **Steering Command Rate RMS** | `50.01 %/s` | `47.71 %/s` | `35.54 %/s` | `106.55 %/s` | `32.82 %/s` |
| **Lane Lock (`lanes_ok`) / Maneuvers** | `99.62%` / — | `97.85%` / — | — / `0` (`\|e₁\| < 1.75 m`) | `57.48%` / `31` avoids | `99.34%` / `0` triggers |

*\*In Obstacle Run `052630`, `Lat RMSE` and `Max |e₁|` include intentional `±3.5 m` target-lane jumps across `31` active obstacle-avoidance maneuvers (`avoiding_left` / `returning_right`). Formal right-lane departure criterion: crossing either the left yellow divider or right white edge ($|e_1| > W_{\text{lane}}/2 = 1.75\text{ m}$ for vehicle centerline, or $|e_1| > (W_{\text{lane}} - W_{\text{veh}})/2$ for wheel/body boundary touch). Separate reference: `0.032 m` Lat RMSE (track, config, and run count not archived).*

### (b) Filter Design Properties
| Property | Value | Notes |
| :--- | :---: | :--- |
| **PT1 Cutoff & Low-Freq Delay (`f_c = 6.0 Hz`)** | `≈ 3.74 Hz` (`20 Hz`) / `≈ 4.12 Hz` (`30 Hz`) | Low-freq delay `RC ≈ 26.5 ms`; `20.8 / 16.4 ms` are continuous ideals |
| **PT1 Discretization** | Backward-Euler (`Δt / (RC + Δt)`) | Exact ZOH (`1 - exp(-Δt/RC)`) is an unimplemented alternative |

### (c) Baseline Controller Comparison (Pending Controlled Track Trials)
| Controller | Track & Target Speed | `Lat RMSE` (mean ± std) | `Max \|e₁\|` | Steering Command Rate RMS | Lap Time | Departures (`N` runs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LQR (4-state bicycle)** | AVIS (`1.8–23.4 km/h` mean) | `0.563 ± 0.489 m` (`N = 35`) | `2.033 ± 1.066 m` | `244.59 ± 99.96 %/s` | — | `4.56 ± 9.27%` `> 1.75 m` |
| **Pure Pursuit Only** | — | — | — | — | — | — |
| **Stanley Only** | — | — | — | — | — | — |
| **Stanley + Pure Pursuit (Ours)** | AVIS (`36.4–50.0 km/h` mean) | `0.159 ± 0.057 m` (`N = 10`) | `1.080 ± 0.459 m` | `52.57 ± 24.23 %/s` | `1:15` (Race) / `1:45` (Obstacle) | `0.006 ± 0.018%` `> 1.75 m` |

- **Experimental Interpretation & Reproducibility Status:** The logged metrics across all five archived CSV runs—Race Runs `205433`, `064416`, and `211917` (aggregated in Section 12.1) and Obstacle Runs `052630` (`31` avoidance cycles) and `221927` (`idle` segment)—represent real logged closed-loop telemetry under AVIS conditions, and are distinct from theoretical predictions or independent ground-truth validation. Likewise, `29.4 Hz` is a single live HUD observation (`Fig. 4b`), `58.0 km/h` comes from a single screenshot/run without archived YAML metadata (`Fig. 5e`), and `0.032 m` is an undocumented separate reference value that must **not** be cited as definitive proof of controller superiority until repeated trials, tracks, configs, and departure thresholds are recorded. Direct controller comparisons require identical tracks, vehicle configurations, target speeds, evaluation intervals, and measurement definitions.
- **Speed Envelope Across AVIS Tracks:** Peak speed is profile-dependent and driven by the configured `max_lateral_accel_ms2` (`10.0 m/s²` in the two active workspace YAML configurations, not necessarily every preset in `Parameters/`) and track curvature. Tight-circuit runs saturated around `44–45 km/h`, whereas wider segments peaked near **`58.0 km/h`** (`Fig. 5e`).

### Limitations & Threats to Validity
- **Self-Referential Lateral Error:** `Lat RMSE` and `Max |e₁|` are computed from the **same BEV perception signal** used by the controller rather than an external simulator ground-truth pose.
- **Flat-Road Homography & Scale Calibration:** The BEV pixel-to-meter scale depends on the configured lane-width reference and detected boundaries, assuming a flat road plane and fixed camera geometry; vehicle pitch under hard acceleration or braking shifts the homography and introduces transient `e₁` bias.
- **Fixed HSV Thresholds:** Static HSV ranges for yellow and white markings may degrade under changing lighting, shadows, and image contrast.
- **Asynchronous Rates & Experimental Scope:** The control loop and camera operate at different update rates (`30 Hz` vs. `~17.8 Hz`). Evaluation was performed on a single simulator family (`AVIS Engine 1.2.7 / 1.2.8 / 1.2.9`) with idealized ultrasonic sensors and a small number of tracks/runs. Note that Race-mode Live BO was tuned on `AVIS 1.2.7` Race Map and evaluated on `AVIS 1.2.9` Race Map (cross-version evaluation), whereas Obstacle-mode Live BO was tuned and evaluated on `AVIS 1.2.9` Obstacle Race Map; also note that the archived LQR baseline runs (`1.8–23.4 km/h` mean, `31.0 km/h` max) ran at lower speeds than the `Stanley + Pure Pursuit` Race runs (`36.4–50.0 km/h` mean, `89.0 km/h` max). Thus, results demonstrate observed behavior under tested simulation conditions rather than statistical generalization across arbitrary tracks or real-world vehicles.

### Computational Performance
| Component / Environment | Observed / Target Value | Notes |
| :--- | :---: | :--- |
| **Perception Frame Time** | Not profiled separately | BEV + Sliding Window + Yellow Tracker |
| **Control Loop Rate** | `30.0 Hz` target (`28.5–29.6 Hz` logged) | `29.4 Hz` observed in `PID Toolbox` (`Fig. 4b`) |
| **Hardware & OS** | `HP ZBook 15 G3` (`Windows 10`) | `Intel Core i7-6820HQ @ 2.70 GHz`, `NVIDIA Quadro M1000M`, `16 GB RAM` |
| **Software Stack** | `Python 3.13` (`numpy==2.2.4`, `scipy==1.15.3`, `opencv-python>=4.10.0.84`, `PyYAML==6.0.2`, `matplotlib==3.10.1`) | `AVIS Engine: 1.2.7 / 1.2.8 / 1.2.9` (Race: `1.2.7–1.2.9`, Obstacle: `1.2.8–1.2.9`) |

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
| $w_{\text{blend}}$ (`curve_blend`) | Tangent-to-pursuit heading blend weight | — |
| $f_{\text{look}}$ (`look_frac`) | Speed-adaptive BEV image row fraction (from top) | — |
| $f_c$ | PT1 low-pass filter cutoff frequency (`6.0`) | $\text{Hz}$ |
| $a_{\text{lat,max}}$ | Maximum permissible lateral acceleration | $\text{m/s}^2$ |

---

## 12. Validation & Reproducibility

### 12.1 Aggregated Multi-Run Telemetry Validation & Statistical Uncertainty
Across **`N = 10` substantial Race-mode runs** (`≥ 500` samples each from `PS Race.rar`; **`176,154` total samples**, **`100.67 minutes`** of closed-loop driving; excluding 5 brief `< 500`-row startup/aborted files and 1 corrupted archive entry), the per-run statistics and **95% Student-$t$ Confidence Intervals** ($df = 9$, $t_{0.975,9} = 2.262$) are:

| Metric (Race Mode, `N = 10` Runs) | Mean ± Sample Std | 95% Confidence Interval | Pooled / Percentile Summary |
| :--- | :---: | :---: | :--- |
| **Lateral RMSE (`Lat RMSE`)** | **`0.159 ± 0.057 m`** | `[0.118, 0.200] m` | `p50 = 0.092 m`, `p90 = 0.247 m` |
| **Max Lateral Error (`Max \|e₁\|`)** | **`1.080 ± 0.459 m`** | `[0.752, 1.408] m` | `p95 = 0.304 m`, `p99 = 0.485 m` |
| **Steering Command Rate RMS** | **`52.57 ± 24.23 %/s`** | `[35.24, 69.90] %/s` | Steering variation indicator |
| **Time Outside `\|e₁\| > 0.85 m` (tire margin)** | `0.220 ± 0.542 %` | `[0.000, 0.608] %` *(clamped at 0)* | `0.104 %` pooled (`176,154` frames) |
| **Time Outside `\|e₁\| > 1.75 m` (centerline)** | `0.006 ± 0.018 %` | `[0.000, 0.019] %` *(clamped at 0)* | `0.0006 %` pooled (`1` frame in `176,154`) |
| **Steering Saturation (`\|u\| ≥ 99%`)** | `0.271 ± 0.476 %` | `[0.000, 0.612] %` *(clamped at 0)* | Near-zero actuator saturation |
| **Lane-Detection Loss (`lanes_ok == 0`)** | `2.39 ± 2.86 %` | `[0.34, 4.43] %` | Single-line / transient dropout rate |

![Pooled Lateral Error Distribution and CDF](media/fig5_race_error_distribution.png)

*Fig. 6: Empirical probability density and cumulative distribution (CDF) of perception-based lateral error across `N = 10` Race runs (`176,154` samples; `p95 = 0.304 m`, `p99 = 0.485 m`).*

- **Archived GitHub Race Subset (`N = 3` Runs: `205433`, `064416`, `211917`; `146,460` samples, `83.7 minutes`):** `Lat RMSE = 0.132 ± 0.027 m`, `Max |e₁| = 1.130 ± 0.424 m`, `Steering Command Rate RMS = 44.42 ± 7.78 %/s` (`28.50–29.35 Hz`). Note that the `8` CSV files committed directly to GitHub contain `256,366` samples (`256,374` lines including 8 headers).
- **Obstacle Avoidance Validation (`N = 22` Runs from `PS Obstacle.rar`, `118,053` samples, `66.78 minutes`, `110` active obstacle-avoidance maneuvers):**

| Metric (Obstacle Mode, `N = 22` Runs) | Mean ± Sample Std | 95% Confidence Interval | Notes |
| :--- | :---: | :---: | :--- |
| **`idle`-Only Lane-Keeping `Lat RMSE`** | **`0.461 ± 0.624 m`** | `[0.184, 0.737] m` | Median `\|e₁\|`: `p50 = 0.111 m` (`11.0% > 0.85 m`) |
| **Overall `Lat RMSE` (incl. lane changes)** | `1.098 ± 0.558 m` | `[0.851, 1.346] m` | Includes `±3.5 m` target-lane jumps across `110` avoids |
| **Steering Command Rate RMS** | `130.90 ± 75.73 %/s` | `[97.32, 164.47] %/s` | Higher due to active lane-change maneuvers |
| **Steering Saturation (`\|u\| ≥ 99%`)** | `13.80 ± 14.69 %` | `[7.29, 20.31] %` | Transient full-lock steering during overtakes |
| **Lane-Detection Loss (`lanes_ok == 0`)** | `22.29 ± 18.37 %` | `[14.14, 30.43] %` | Single-line confidence drops during lane switches |
- **LQR Baseline Validation (`N = 35` Valid Runs from `LQR.rar`, `265,823` samples, `151.59 minutes`, `1.8–23.4 km/h` mean / `31.0 km/h` max):**
  - `Lat RMSE`: **`0.563 ± 0.489 m`** | 95% CI: `[0.395, 0.731] m` (pooled `|e₁|`: `p50 = 0.192 m`, `p95 = 0.887 m`, `p99 = 2.798 m`)
  - `Max |e₁|`: **`2.033 ± 1.066 m`** | 95% CI: `[1.667, 2.399] m`
  - `Steering Command Rate RMS`: **`244.59 ± 99.96 %/s`** | 95% CI: `[210.25, 278.93] %/s`
  - `Time Outside > 0.85 m`: `11.43 ± 16.72 %` (95% CI: `[5.69, 17.17] %`) | `> 1.75 m`: `4.56 ± 9.27 %` (95% CI: `[1.38, 7.75] %`)
  - `Steering Saturation (|u| ≥ 99%)`: `6.48 ± 8.64 %` (95% CI: `[3.51, 9.45] %`) | `Lane-Detection Loss`: `3.38 ± 9.62 %`

![LQR vs Stanley+Pure Pursuit Statistical Comparison](media/fig6_lqr_vs_stanley_comparison.png)

*Fig. 7: Statistical comparison of LQR (`N = 35` runs, `1.8–23.4 km/h` mean) vs. Stanley + Pure Pursuit Race (`N = 10` runs, `36.4–50.0 km/h` mean) with 95% Student-$t$ Confidence Intervals.*

![Obstacle Avoidance Statistical Summary](media/fig7_obstacle_summary.png)

*Fig. 8: Obstacle Avoidance (`N = 22` runs, `110` maneuvers) — (a) `idle`-state lateral error density (`p50 = 0.111 m`), and (b) `idle`-only `Lat RMSE` vs. avoidance maneuver count per run.*

### 12.2 Software & Telemetry Verification
- **Offline Unit Tests:** `test_offline.py` verifies module interfaces without requiring a live simulator connection.
- **Deterministic CSV Logging Schema:** Every run writes a 24-column CSV (`timestamp`, `dt`, `target_speed_kmh`, `actual_speed_kmh`, `throttle`, `steering`, `lateral_error`, `heading_error`, `lanes_ok`, `avoid_state`, lateral/longitudinal term breakdowns) via `create_telemetry_logger()` in `main.py`, allowing independent post-hoc verification of all reported metrics.

### 12.3 Reproducibility Checklist
| Requirement | Current Status | Notes / Reference |
| :--- | :---: | :--- |
| **Simulator Versions** | Documented | `AVIS Engine 1.2.7 / 1.2.8 / 1.2.9` (Race: `1.2.7–1.2.9`; Obstacle: `1.2.8–1.2.9`) |
| **Controller & Filter Configs** | Included | `control_workspace_*/params.yaml` and `Parameters/*.yaml` |
| **Telemetry Logs (`N = 67` Valid Runs)** | Verified | `560,030` samples (`~319 min`): `10` Race, `22` Obstacle, `35` LQR baseline |
| **Python Dependencies** | Pinned / Bounded | `requirements.txt` (`numpy==2.2.4`, `scipy==1.15.3`, `opencv-python>=4.10.0.84`, `PyYAML==6.0.2`, `matplotlib==3.10.1`) |
| **Lap Times (AVIS `1.2.9` Race Map)** | Recorded | `1:15` (`75 s`) without obstacle; `1:45` (`105 s`) with obstacles |
| **Baseline Controlled Comparisons** | Future Work | Controlled track comparisons (`LQR / PP / Stanley / Hybrid`) pending |

---

## 13. Competition Achievement, Team & Citation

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
- **License:** Open-source release (`MIT` recommended; add a `LICENSE` file in the repository root).

```bibtex
@misc{parvan2026firafum,
  title  = {FIRA FUM CUP 2026 Autonomous Driving Control System on AVIS Engine},
  author = {Mirmehrabi, Mohsen and Tanjoo, Mehrshad},
  year   = {2026},
  url    = {https://github.com/Parvan-X/FIRA-FUM-CUP-Autonomous-Car-Simulation-Based-on-AVIS-Engine-2026-PID-Toolbox-Stanley-Pure-Pursuit}
}
```
