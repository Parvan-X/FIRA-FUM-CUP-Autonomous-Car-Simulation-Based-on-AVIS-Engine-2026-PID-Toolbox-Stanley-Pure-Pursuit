# Autonomous Driving Control System — FIRA FUM CUP 2026 (AVIS Engine)

[![Award](https://img.shields.io/badge/FIRA%20FUM%20CUP%202026-3rd%20Place%20(Pro)-CD7F32.svg)](https://events.avisengine.com/verify/award/AWD-T252HCCAZA)
[![Python 3.13](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/Vision-OpenCV%20BEV-green.svg)](https://opencv.org/)
[![Control](https://img.shields.io/badge/Control-Stanley%20%2B%20Pure%20Pursuit%20%2B%20PID-orange.svg)](#4-lateral-control-from-lqr-to-stanley--pure-pursuit)
[![AutoTune](https://img.shields.io/badge/AutoTune-Bayesian%20Optimization%20(GP%2BEI)-purple.svg)](#9-live-bayesian-optimization-autotune_stanleypy)

A full-stack autonomous driving, lane-keeping, obstacle-avoidance, and live control-tuning framework developed for the **FIRA FUM CUP 2026** simulation challenge on **AVIS Engine**.

> **Abstract:** Model-based Linear Quadratic Regulators (LQR) often suffer from phase-margin degradation and derivative-noise amplification when deployed on vision-in-the-loop simulators with asynchronous camera updates (`~17.5 Hz` inside a `30 Hz` loop, `40.8%` duplicate frames). This work presents a transition to a derivative-free geometric **Stanley + Pure Pursuit** lateral controller coupled with a `dt`-invariant **PT1** low-pass filter (`6.0 Hz`), a quantized-speed-safe **PID** longitudinal controller, BEV polynomial centerline tracking with a speed-adaptive moving target dot, a **Wiener-deconvolution / FFT PID Toolbox**, and **Live Bayesian Optimization (GP + EI)**. Two competition configurations are provided: **High-Speed Race** and **Obstacle Avoidance** with a `2.8 s` smoothstep S-curve lane re-entry.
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

Tested on **Python 3.13**. Navigate into either workspace folder and install the required packages using `requirements.txt`:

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
├── media/                                     # Competition plots, screenshots & demo GIFs
├── .gitignore
└── README.md
```

| Parameter | Mode 1: Race (`control_workspace_stanley_pursuit`) | Mode 2: Obstacle (`control_workspace_stanley_pursuit_obs_40`) | Engineering Purpose |
| :--- | :---: | :---: | :--- |
| `stanley_pursuit.k_e` | `1.89 s⁻¹` | `2.44 s⁻¹` | Cross-track lateral error gain |
| `stanley_pursuit.k_pp` | `0.63` | `0.58` | Dimensionless Pure Pursuit scaling weight |
| `stanley_pursuit.lookahead_gain_s` | `0.238 s` | `0.220 s` | Speed-adaptive lookahead time constant |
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
3. **Asynchronous Vision Sampling:** Although the control loop executed at `30 Hz`, the AVIS camera updated at `~17.5 Hz` (**40.8% duplicate frames**). Differentiating stepped $e_1$ and $e_2$ signals injected artificial spikes into $\dot{e}_1$ and $\dot{e}_2$.

### Geometric Hybrid Solution: Stanley + Pure Pursuit
In `control/stanley_pursuit.py`, LQR was replaced by a **derivative-free geometric controller** requiring zero tire-stiffness assumptions:

$$\delta_{\text{raw}}(t) = \underbrace{k_{\text{pp}} \cdot \arctan\!\left(\frac{2 L \sin(e_2)}{L_d(v)}\right)}_{\delta_{\text{pp}}\ (\text{rad})} + \underbrace{\arctan\!\left(\frac{k_e \, e_1}{v + v_{\text{soft}}}\right)}_{\delta_{\text{st}}\ (\text{rad})}$$

$$L_d(v) = L_{d,\min} + k_{d}\, v \quad \left(L = 2.7\text{ m},\; L_{d,\min} = 2.4\text{ m},\; v_{\text{soft}} = 2.5\text{ m/s}\right)$$

- **Dimensional Consistency & Output Mapping:**
  - In $\delta_{\text{pp}}$, $\arctan(2L\sin(e_2)/L_d(v))$ yields an angle in **radians**; $k_{\text{pp}}$ (`0.63` in Race, `0.58` in Obstacle) is a **dimensionless** control scaling weight.
  - In $\delta_{\text{st}}$, since $e_1$ is in meters ($\text{m}$) and $v + v_{\text{soft}}$ is in $\text{m/s}$, the cross-track gain $k_e$ (`1.89 s⁻¹` in Race, `2.44 s⁻¹` in Obstacle) carries units of **$\text{s}^{-1}$ (Hz)** so that $k_e e_1$ is dimensionally consistent ($\text{m/s}$).
  - The combined steering angle $\delta_{\text{raw}}$ is saturated to $\pm\delta_{\max}$ (`0.55 rad`), rate-limited at `2.2 rad/s`, and mapped to the simulator's percentage command:
    $$u_{\text{steer}} = \operatorname{clamp}\!\left(\frac{\delta_{\text{limited}}}{\delta_{\max}} \times 100,\; -100,\; +100\right)\ [\%]$$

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
   - A **moving red lookahead target dot** $(x_t, y_t)$ slides along the green curve at a speed-adaptive lookahead fraction:
     $$\text{look\_frac} = \operatorname{clip}\!\left(0.58 - 0.008\,\max(0,\, v_{\text{km/h}} - 15),\, 0.22,\, 0.58\right)$$
     and is temporally smoothed with EMA (`0.45 × raw + 0.55 × prev`) to prevent pixel jitter.
   - The **cyan Pure Pursuit vector** connects the vehicle's bottom-center reference to $(x_t, y_t)$. Finally, the controller blends the path's **tangent heading** and **pursuit heading** using `curve_blend = min(1.0, |far_x - near_x| / 0.60)` so straightaways track the tangent smoothly while sharp corners engage full lookahead anticipation.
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
- **Phase Lag vs. Equivalent Time Delay:** For a first-order PT1 filter at $f_c = 6.0\text{ Hz}$, the phase lag at $f = 1.0\text{ Hz}$ is $\phi(1\text{ Hz}) = -\arctan(1/6) \approx -9.46^\circ$, which corresponds to an equivalent time delay of $\tau_{\text{eq}} = |\phi| / (2\pi f) \approx \mathbf{26.3\text{ ms}}$ (whereas at higher frequencies near $f_c$, $\tau_{\text{eq}}$ drops to $\approx 20.8\text{ ms}$ at $6\text{ Hz}$ and $\approx 13.7\text{ ms}$ at $10\text{ Hz}$). Removing redundant cascaded filters eliminated the `~150–200 ms` stacked lag of the earlier pipeline.
- **True `dt`-Invariance:** Unlike fixed-`alpha` EMA filters, `PT1Filter` computes $k$ from actual elapsed $\Delta t$. Verified by running identical test inputs (`e1 = 0.3 m`, `e2 = 0.1 rad`, `v = 30 km/h`) at both `20 Hz` ($\Delta t = 0.0500\text{ s}$) and `30 Hz` ($\Delta t = 0.0333\text{ s}$): **both produced the exact same `35.33%` steering output**.
- **Steering Rate Limiter (`2.2 rad/s`):** Caps single-step wheel jumps caused by momentary vision glitches.

![PT1 Frequency Response](media/fig1_pt1_frequency_response.png)

### Smoothstep Lane Re-entry Ramp (Mode 2: Obstacle Avoidance)
When returning from the left lane back to the right lane (`returning_right`), an abrupt lane-target flip causes a step jump in `lateral_error`. Mode 2 applies a `2.8 s` **Smoothstep S-Curve** gain ramp (`0.15 -> 1.0`) so the vehicle glides smoothly back to the main lane:

```mermaid
stateDiagram-v2
    [*] --> idle: target_lane = right
    idle --> avoiding_left: center lt 900cm OR right lt 675cm and left clear
    avoiding_left --> returning_right: clear 0.6s after 1.8s OR max hold 5.5s
    returning_right --> idle: 2.8s Smoothstep S-Curve complete
```

![Smoothstep Return Ramp](media/fig3_obstacle_return_ramp.png)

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
   - Instead of requiring open-loop step tests, `wiener_step_deconv()` estimates an **approximate, normalized closed-loop step response** directly from normal closed-loop driving CSV logs (comparing up to 10 runs simultaneously).
   - **Algorithm:** Splits setpoint $x(t)$ and measurement $y(t)$ into overlapping Hann-windowed segments, computes cross- and auto-power spectra in the FFT domain, and applies Tikhonov-regularized **Wiener Deconvolution**:
     $$H(f) = \frac{S_{xy}(f)}{S_{xx}(f) + \lambda \max(S_{xx})}, \qquad s(t) = \int_0^t \mathcal{F}^{-1}\{H(f)\}(\tau)\, d\tau$$
   - Directly reveals relative overshoot, rise time, and oscillation damping across tuning iterations.
3. **Spectral Analyzer (FFT Noise Floor):**
   - Computes the Fast Fourier Transform (FFT) of `lateral_error`, `heading_error`, and `steering` to identify sensor/vision noise frequency bands, guiding the `PT1Filter` cutoff choice (`6.0 Hz`).

![PID Toolbox Live UDP Monitor](media/pid_toolbox_live.gif)

*Fig. 4b: Live `PID Toolbox` GUI (`29.4 Hz` UDP telemetry, 4-panel Speed / Error / Stanley+PP / PID curves, live gain tuning, and `Auto-Tune Stanley+PP (Live BO)`).*

---

## 9. Live Bayesian Optimization (`autotune_stanley.py`)

```mermaid
flowchart LR
    GP["Gaussian Process<br/>RBF Kernel"] -->|"Expected Improvement"| CAND["Select Candidate<br/>k_e, k_pp, Ld_gain"]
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
  Although $e_1^2 / e_2^2$ is dimensionally heterogeneous ($\text{m}^2 / \text{rad}^2$), it acts as an empirical curvature-normalized tracking ratio so random track segments with sharp vs. gentle bends are weighted fairly, while the floor $\max(\overline{e_2^2},\, 0.004\text{ rad}^2)$ prevents numerical blow-up on mild curves and $\overline{\Delta u^2}$ penalizes steering jerk.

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
| Metric | Tuned Race Benchmark | Logged Run `211917` (90 s CSV) | Notes |
| :--- | :---: | :---: | :--- |
| **Lateral RMSE (`Lat RMSE`)** | **`0.032 m`** | `0.118 m` | Cross-track tracking error |
| **Max Lateral Error (`Max \|e₁\|`)** | — | `0.787 m` | Peak transient excursion |
| **Steering Rate RMS (Jerk proxy)** | — | `35.54 %/s` | Smooth steering without zig-zag |
| **Lane Departures** | `0` | `0` | Full track completion |
| **PT1 Equivalent Delay @ `1 Hz`** | `26.3 ms` (`-9.46°`) | `26.3 ms` (`-9.46°`) | `f_c = 6.0 Hz` (`dt`-invariant) |
| **Frequency Invariance (`20` vs `30 Hz`)** | `35.33%` identical | — | Verified on fixed test vector |

- **Speed Envelope Across AVIS Tracks:** Under the tight racing-circuit preset (`a_lat_max = 3.0 m/s²`), vehicle speed saturates around `44–45 km/h` due to continuous cornering curvature limits and simulator drag; on wider straightaway/urban segments with `a_lat_max = 10.0 m/s²` (AVIS Engine 1.7+ preset), peak speed reaches **`58.0 km/h`** (Fig. 5e).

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
| $e_1$ | Cross-track lateral error | $\text{m}$ |
| $e_2$ | Vehicle heading error relative to path tangent | $\text{rad}$ |
| $\kappa$ | Estimated road curvature | $\text{m}^{-1}$ |
| $L$ | Vehicle wheelbase (`2.7`) | $\text{m}$ |
| $L_d(v)$ | Speed-adaptive Pure Pursuit lookahead distance | $\text{m}$ |
| $k_e$ | Stanley cross-track gain (`1.89` Race / `2.44` Obstacle) | $\text{s}^{-1}$ |
| $k_{\text{pp}}$ | Pure Pursuit dimensionless scaling weight | — |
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
