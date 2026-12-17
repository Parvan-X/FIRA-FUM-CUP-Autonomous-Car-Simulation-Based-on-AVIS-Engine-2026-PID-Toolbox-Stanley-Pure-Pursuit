# Autonomous Driving Control System — FIRA FUM CUP 2026 (AVIS Engine)

[![Python 3.13](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/Vision-OpenCV%20BEV-green.svg)](https://opencv.org/)
[![Control](https://img.shields.io/badge/Control-Stanley%20%2B%20Pure%20Pursuit%20%2B%20PID-orange.svg)](#4-lateral-control-from-lqr-to-stanley--pure-pursuit)
[![AutoTune](https://img.shields.io/badge/AutoTune-Bayesian%20Optimization%20(GP%2BEI)-purple.svg)](#8-live-bayesian-optimization-autotune_stanleypystanleypp)

A full-stack autonomous driving, lane-keeping, obstacle-avoidance, and live control-tuning framework developed for the **FIRA FUM CUP 2026** simulation challenge on **AVIS Engine**.

This repository includes both **competition modes** (**High-Speed Race** and **Obstacle Avoidance**), a **MATLAB-style Python PID & Control Toolbox** (with Wiener deconvolution step-response analysis and FFT spectral analyzer), and a **Live Bayesian Optimization** auto-tuner.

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

Tested on **Python 3.13**. First, navigate into either workspace folder and install the required packages using `requirements.txt`:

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

> **No PyTorch Needed:** In the default `perception.mode: opencv` configuration, **PyTorch (`torch`) is not required**. Everything runs purely with OpenCV, NumPy, SciPy, PyYAML, and Matplotlib.

---

## 2. Repository Structure & Two Competition Modes

```text
├── control_workspace_stanley_pursuit/         # Mode 1: High-Speed / Race Mode
├── control_workspace_stanley_pursuit_obs_40/  # Mode 2: Obstacle Avoidance Mode
├── Parameters/                                # Ready-to-use YAML parameter presets
│   ├── params_avis17_60kmh.yaml
│   ├── params_avis17_100kmh.yaml
│   └── params_obs.yaml
├── media/                                     # Competition screenshots & demo videos
├── .gitignore
└── README.md
```

| Parameter | Mode 1: Race (`control_workspace_stanley_pursuit`) | Mode 2: Obstacle (`control_workspace_stanley_pursuit_obs_40`) | Engineering Purpose |
| :--- | :---: | :---: | :--- |
| `stanley_pursuit.k_e` | `1.89` | `2.44` | Cross-track lateral error gain |
| `stanley_pursuit.k_pp` | `0.63` | `0.58` | Pure Pursuit lookahead steering gain |
| `stanley_pursuit.lookahead_gain_s` | `0.238` | `0.22` | Speed-adaptive lookahead distance |
| `sensors.warning_distance_cm` | `200.0` | `900.0` | Early obstacle detection trigger (9 m in Mode 2) |
| `sensors.window_size` | `5` | `3` | Median filter window (faster trigger in Mode 2) |
| `behavior.avoid_speed_kmh` | `16.0` | `22.0` | Controlled overtake speed |
| **Lane Re-entry** | Standard | **`2.8 s` Smoothstep S-Curve** | Prevents overshoot when returning to right lane |

---

## 3. System Architecture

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
Our initial architecture used a 4-state dynamic bicycle LQR (`x = [e1, e1_dot, e2, e2_dot]^T`). Telemetry analysis revealed three fundamental bottlenecks:
1. **Camera Frame-Rate Aliasing:** Although the control loop ran at `30 Hz`, the AVIS camera updated at `~17.5 Hz` (**40.8% duplicate frames**). Differentiating stepped `e1` and `e2` injected artificial derivative spikes into `e1_dot` and `e2_dot`.
2. **Cascaded Phase Lag:** Simulator + network latency (`~100–136 ms`) combined with stacked smoothing filters degraded Phase Margin (`~250–300 ms` total delay), causing corner zig-zagging at higher speeds.
3. **Tire Model Mismatch:** Fixed bicycle parameters (`m = 1970 kg`, `Iz = 3200`, `Cf = Cr = 80000 N/rad`) did not match Unity's internal vehicle physics.

### Geometric Hybrid Solution: Stanley + Pure Pursuit
In `control/stanley_pursuit.py`, we replaced LQR with a **derivative-free geometric controller** requiring zero tire-stiffness assumptions:

$$\delta(t) = k_{\text{pp}} \cdot \arctan\!\left(\frac{2 L \sin(e_2)}{L_d(v)}\right) + \arctan\!\left(\frac{k_e \, e_1}{v + v_{\text{soft}}}\right)$$

$$L_d(v) = L_{d,\min} + k_{d} \cdot v \quad (L = 2.7\text{ m},\; v_{\text{soft}} = 2.5\text{ m/s})$$

- **Pure Pursuit term (`k_pp = 0.63`):** Computes the circular arc steering angle toward the moving lookahead target dot on the fitted centerline curve, initiating turns smoothly before curve apexes.
- **Stanley term (`k_e = 1.89`):** Eliminates cross-track error `e1`; dividing by `(v + v_soft)` automatically attenuates lateral sensitivity at high speed (`45 km/h`), eliminating straight-line hunting.

---

## 5. Computer Vision: BEV, Centerline Curve, Moving Target Dot & Safety Guards

In `perception/lane_detector.py`, lane perception runs without neural networks:

1. **Symmetric BEV Warp (`BEV_SRC_FRAC`):**
   - Centered at horizontal fraction `0.50` (`(0.29, 0.45), (0.71, 0.45), (0.90, 0.74), (0.10, 0.74)`) to prevent artificial perspective bias.
2. **Dual HSV Masking & 8-Window Sliding Search:**
   - **Yellow center line** (`[15, 70, 105]..[38, 255, 255]` in BEV, `[20, 120, 140]..[35, 255, 255]` in front `Yellow Tracker`) and **White outer edge** (`[0, 0, 185]..[180, 55, 255]`) are tracked independently across 8 vertical windows, rejecting green grass noise.
   - Exponential moving average lane-width memory (`_ema_lane_width_px`) estimates the lane center even if one boundary temporarily drops out.
3. **Centerline Curve Fitting & Moving Lookahead Target Dot:**
   - A 2nd-order polynomial (`np.polyfit(y, x, 2)`) fits a smooth **green centerline curve** between the yellow and white lane markings.
   - A **moving red target dot** slides along this fitted curve at a speed-adaptive lookahead row (`look_frac = clip(0.58 - 0.008 * max(0, v_kmh - 15), 0.22, 0.58)`), smoothed with EMA (`0.45 * raw + 0.55 * prev`), giving both tangent heading and pursuit heading.
4. **Front-Perspective `Yellow Tracker`:**
   - Tracks the yellow divider directly in the hood-camera view using `np.median` + EMA (`0.30 / 0.70`) to maintain safe clearance on sharp left turns.
5. **Dynamic `Boundary Guard` (`perception/boundary_guard.py`):**
   - Projects a steering-predicted safety corridor (`0.6 m .. 2.0 m`) ahead of the hood (green/yellow/red) for real-time line-touch monitoring.

---

## 6. Signal Filtering & Loop Frequency Synchronization

To eliminate pixel quantization jitter without destroying phase margin, `control/filters.py` implements a **discrete-time First-Order Low-Pass Filter (`PT1Filter`)** paired with a **Steering Rate Limiter**:

$$RC = \frac{1}{2\pi f_c}, \qquad k = \frac{\Delta t}{RC + \Delta t}, \qquad y[k] = y[k-1] + k \cdot \bigl(x[k] - y[k-1]\bigr)$$

- **Nyquist-Safe Cutoff (`f_c = 6.0 Hz`):** Chosen strictly below the Nyquist limit of both a `30 Hz` loop (`15.0 Hz`) and a `20 Hz` loop (`10.0 Hz`). High-frequency pixel jitter is attenuated while steering maneuvers (`< 1.5 Hz`) suffer **`< 16 ms` phase lag at `1 Hz`**.
- **True `dt`-Invariance:** Unlike fixed-`alpha` EMA filters, `PT1Filter` computes `k` from actual elapsed `dt`. Verified by running identical test inputs (`e1 = 0.3 m`, `e2 = 0.1 rad`, `v = 30 km/h`) at both `20 Hz` (`dt = 0.0500 s`) and `30 Hz` (`dt = 0.0333 s`): **both produced the exact same `35.33%` steering output**.
- **Steering Rate Limiter (`2.2 rad/s`):** Caps single-step wheel jumps caused by momentary vision glitches.

---

## 7. Longitudinal PID & Curve Speed Physics

Implemented in `control/longitudinal.py`:

$$u_{\text{lon}} = K_p \, e_v + K_i \int e_v \, dt + K_d \frac{de_v}{dt} \qquad (K_p = 3.2,\; K_i = 0.8,\; K_d = 0.0)$$

- **Derivative Kick Removal (`Kd = 0.0`):** Because AVIS reports speed as quantized integers (`14 ↔ 15 km/h`), any `Kd > 0` produced throttle spikes on integer transitions.
- **Conditional Integration Anti-Windup:** Integral accumulation (`integral_limit = 90.0`) pauses whenever throttle saturates at `±100%`, preventing overshoot.
- **Curve Speed Limiter with Straight-Line Deadzone:**
  $$v_{\text{curve,max}} = 3.6 \sqrt{\frac{a_{\text{lat,max}}}{\kappa}}$$
  Small straight-line corrections (`< 14%` steering, `< 0.05 rad` heading) are ignored via a deadzone so straightaway acceleration is never artificially throttled.

---

## 8. PID Toolbox (`pid_toolbox_gui.py`) — Algorithms & Control Theory

Located in `toolbox/pid_toolbox_gui.py` (Tkinter + Matplotlib), the Toolbox provides three engineering tabs inspired by MATLAB's PID Tuner / Blackbox analyzers:

1. **Live UDP Monitor (`127.0.0.1:25010 / 25011`):**
   - Streams real-time telemetry (`target_speed`, `actual_speed`, `lateral_error`, `heading_error`, lateral `k_lat`/`k_hdg` contributions, and longitudinal `P/I/D` terms) into 4 synchronized live charts.
   - Allows hot-patching controller gains (`Apply Live`), saving directly to `params.yaml`, and exporting CSV logs.
2. **Step Response & Log Comparison (Wiener Deconvolution):**
   - Instead of requiring open-loop step tests, `wiener_step_deconv()` recovers the normalized closed-loop **step response** directly from normal driving CSV logs (comparing up to 10 runs simultaneously).
   - **Algorithm:** Splits setpoint $x(t)$ and measurement $y(t)$ into overlapping Hann-windowed segments, computes cross- and auto-power spectra in the FFT domain, applies Tikhonov-regularized **Wiener Deconvolution**:
     $$H(f) = \frac{S_{xy}(f)}{S_{xx}(f) + \lambda \max(S_{xx})}, \qquad s(t) = \int_0^t \mathcal{F}^{-1}\{H(f)\} \, d\tau$$
   - Directly reveals overshoot, rise time, and oscillation damping across tuning iterations.
3. **Spectral Analyzer (FFT Noise Floor):**
   - Computes the Fast Fourier Transform (FFT) of `lateral_error`, `heading_error`, and `steering` to identify sensor/vision noise frequency bands, guiding the `PT1Filter` cutoff choice (`6.0 Hz`).

---

## 9. Live Bayesian Optimization (`autotune_stanley.py`)

Instead of fitting an imperfect offline model from closed-loop logs, `autotune_stanley.py` performs **model-free closed-loop Bayesian Optimization** directly over the live UDP bridge (also accessible via the **`Auto-Tune Stanley+PP (Live BO)`** button in the Toolbox with thread-safe `_bo_lock` buffering):

- **Search Space (3D):** `(k_e, k_pp, lookahead_gain_s)` evaluated over **8 live 10-second driving windows**.
- **Surrogate Model & Acquisition:** **Gaussian Process (GP)** with an **RBF kernel** + **Expected Improvement (`EI`)** acquisition function balancing exploration and exploitation.
- **Curvature-Normalized Objective Function:**
  $$J(\theta) = 0.35 \frac{\overline{e_{1,\text{curve}}^2}}{\overline{e_{2,\text{curve}}^2}} + 0.10 \frac{\max |e_{1,\text{curve}}|^2}{\overline{e_{2,\text{curve}}^2}} + 0.8\,\overline{u^2} + 0.06\,\overline{\Delta u^2}$$
  Normalizing curve error by $\overline{e_{2,\text{curve}}^2}$ ensures fair comparison across random track segments, while the $\overline{\Delta u^2}$ **steering jerk penalty** rejects oscillatory/zig-zag gains.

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

### Key Quantitative Results
- **Lateral Tracking Accuracy:** `Lat RMSE = 0.032 m` (3.2 cm)
- **Filter Phase Lag:** `< 16 ms` at `1 Hz` (`PT1` at `6.0 Hz`)
- **Frequency Invariance:** Identical `35.33%` steering output at both `20 Hz` and `30 Hz`
- **Track Speed Ceiling:** `44–45 km/h` (physical simulator limit on this track)

### Media (Photos & Demo Videos)
> Place your screenshots/videos inside `media/` and link them below:
<!--
![BEV & Centerline Curve](media/bev_centerline.png)
![Boundary Guard & Yellow Tracker](media/boundary_guard.png)
![PID Toolbox GUI](media/pid_toolbox.png)
-->

### Team — Parvan-X (FIRA FUM CUP 2026)
| Member | Role | GitHub |
| :--- | :--- | :--- |
| **Member 1** | Control, Optimization & System Integration | `@Parvan-X` |
| **Member 2** | Computer Vision & Perception | `@username` |
