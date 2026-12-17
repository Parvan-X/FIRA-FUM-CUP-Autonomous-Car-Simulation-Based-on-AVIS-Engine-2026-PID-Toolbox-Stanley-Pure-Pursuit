"""Main autonomous control loop for AVIS Engine (Standalone LQR Edition)."""

from __future__ import annotations

import argparse
import csv
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import yaml

from api import Car, DEFAULT_HOST, DEFAULT_PORT, DEFAULT_TIMEOUT, clamp_speed, clamp_steering
from control import LiveTuningBridge, PIDLongitudinalController
from control.stanley_pursuit import StanleyPursuitController
from perception import (
    BEVAerialVisualizer,
    FriendPipelineAdapter,
    LaneDetector,
    PerceptionOutput,
    SensorProcessor,
    WeightedNURBSPlanner,
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PARAMS_PATH = BASE_DIR / "params.yaml"
LOGS_DIR = BASE_DIR / "logs"

CSV_FIELDS = [
    "timestamp",
    "dt",
    "target_speed_kmh",
    "actual_speed_kmh",
    "throttle",
    "steering",
    "lateral_error",
    "heading_error",
    "lanes_ok",
    "avoid_state",
    "stop_requested",
    "stop_reason",
    "turn_intent",
    "light_state",
    "crosswalk_active",
    "sign_name",
    "lat_k_lat_term",
    "lat_k_hdg_term",
    "lat_k_lat_gain",
    "lat_k_hdg_gain",
    "lon_p",
    "lon_i",
    "lon_d",
]


def load_params(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {path}, got {type(data).__name__}.")
    return data


def create_telemetry_logger(logs_dir: Path) -> tuple[Path, Any, csv.DictWriter]:
    logs_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = logs_dir / f"lqr_telemetry_{stamp}.csv"
    fh = csv_path.open("w", newline="", encoding="utf-8")
    writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
    writer.writeheader()
    return csv_path, fh, writer


def _draw_perception_overlay(
    frame: Any,
    perc: PerceptionOutput,
    steering: float,
    speed_kmh: float,
    target_kmh: float,
) -> Any:
    """Render BEV ROI, detected lane center offset, heading arrow, and HUD."""
    import cv2  # local import so headless tests do not require cv2

    vis = frame.copy()
    h, w = vis.shape[:2]

    # BEV trapezoid matching adapter.py BEV_SRC_FRAC
    pts = [
        (int(0.30 * w), int(0.45 * h)),
        (int(0.72 * w), int(0.45 * h)),
        (int(0.90 * w), int(0.74 * h)),
        (int(0.10 * w), int(0.74 * h)),
    ]
    for i in range(4):
        cv2.line(vis, pts[i], pts[(i + 1) % 4], (255, 200, 0), 1)

    # Vehicle center vs detected lane center + heading arrow
    cx, cy = w // 2, int(h * 0.82)
    cv2.line(vis, (cx, int(h * 0.50)), (cx, h), (0, 220, 0), 1)
    px_per_m = w / 5.0
    lane_x = max(10, min(w - 10, int(cx + perc.lateral_error * px_per_m)))
    dot_color = (0, 255, 0) if perc.lanes_ok else (0, 140, 255)
    cv2.circle(vis, (lane_x, cy), 7, dot_color, -1)
    tip_x = int(lane_x + 55.0 * __import__("math").sin(perc.heading_error))
    tip_y = int(cy - 55.0 * __import__("math").cos(perc.heading_error))
    cv2.arrowedLine(vis, (lane_x, cy), (tip_x, tip_y), (255, 255, 0), 2, tipLength=0.25)

    # Top HUD bar
    cv2.rectangle(vis, (0, 0), (w, 46), (20, 24, 38), -1)
    hud1 = (
        f"LatErr:{perc.lateral_error:+.2f}m  Hdg:{perc.heading_error:+.2f}rad  "
        f"LanesOK:{int(perc.lanes_ok)}  Steer:{steering:+.1f}%"
    )
    hud2 = (
        f"Speed:{speed_kmh:.1f}/{target_kmh:.1f}kmh  Avoid:{perc.avoid_state}  "
        f"Light:{perc.light_state or '-'}  Sign:{perc.sign_name or '-'}"
    )
    cv2.putText(vis, hud1, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 255, 50), 1)
    cv2.putText(vis, hud2, (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 220, 255), 1)
    return vis


def run(
    params_path: Path,
    loop_hz: float = 30.0,
    show_cam: bool = False,
    show_bev: bool = False,
    show_hsv: bool = False,
    show_lane: bool = True,
    drive: bool = False,
    avoid: bool = False,
) -> None:
    params = load_params(params_path)

    sim_cfg = params.get("simulator", {})
    host = str(sim_cfg.get("host", DEFAULT_HOST))
    port = int(sim_cfg.get("port", DEFAULT_PORT))
    timeout = float(sim_cfg.get("timeout", DEFAULT_TIMEOUT))

    base_target_speed_kmh = float(params.get("target_speed_kmh", 28.0))

    perc_cfg = params.get("perception", {})
    perc_mode = str(perc_cfg.get("mode", "friend_pipeline")).lower().strip()
    friend_adapter: FriendPipelineAdapter | None = None
    lane_detector: LaneDetector | None = None

    if drive and perc_mode == 'mock':
        raise ValueError('Mock perception is preview-only')
    if not math.isfinite(loop_hz) or loop_hz < 1:
        raise ValueError('Rate must be at least 1 Hz')
    print('SIMULATOR DRIVE' if drive else 'PREVIEW: sending zero commands; telemetry shows proposed controls')
    if perc_mode == "friend_pipeline":
        fp_cfg = dict(params.get("friend_pipeline", {}))
        for key in ("sign_model_path", "obstacle_model_path", "yolo_barrier_weights"):
            if key in fp_cfg and fp_cfg[key]:
                p = Path(fp_cfg[key])
                if not p.is_absolute():
                    fp_cfg[key] = str(BASE_DIR / p)
        fp_cfg['avoid_enabled'] = avoid
        fp_cfg['bev_horizon_m'] = params.get('nurbs', {}).get('bev_horizon_m', 7.5)
        friend_adapter = FriendPipelineAdapter(config=fp_cfg)
    else:
        lane_detector = LaneDetector(
            mode=perc_mode,
            lane_width_meters=float(perc_cfg.get("lane_width_meters", 3.5)),
            canny_low=int(perc_cfg.get("canny_low", 50)),
            canny_high=int(perc_cfg.get("canny_high", 150)),
            roi_top_ratio=float(perc_cfg.get("roi_top_ratio", 0.55)),
            mock_lateral_amp=float(perc_cfg.get("mock_lateral_amp", 0.4)),
            mock_freq_hz=float(perc_cfg.get("mock_freq_hz", 0.15)),
            target_lane=str(perc_cfg.get("target_lane", "right")),
        )

    from perception.boundary_guard import BoundaryGuard

    boundary_guard = BoundaryGuard(
        wheelbase_m=float(params.get("longitudinal", {}).get("wheelbase_m", 2.7)),
        max_steer_rad=float(params.get("lqr", {}).get("max_steer_rad", 0.55)),
        lane_width_meters=float(perc_cfg.get("lane_width_meters", 3.5)),
    )

    sens_cfg = params.get("sensors", {})
    sensor_processor = SensorProcessor(
        window_size=int(sens_cfg.get("window_size", 5)),
        filter_type=str(sens_cfg.get("filter_type", "median")),
        warning_distance_cm=float(sens_cfg.get("warning_distance_cm", 200.0)),
        emergency_distance_cm=float(sens_cfg.get("emergency_distance_cm", 80.0)),
    )

    beh_cfg = params.get("behavior", {})
    crosswalk_speed_kmh = float(beh_cfg.get("crosswalk_speed_kmh", 15.0))
    turn_speed_kmh = float(beh_cfg.get("turn_speed_kmh", 15.0))
    avoid_speed_kmh = float(beh_cfg.get("avoid_speed_kmh", 16.0))
    obstacle_slow_factor = float(beh_cfg.get("obstacle_slow_speed_factor", 0.5))
    turn_steer_cmd = float(beh_cfg.get("turn_steer_cmd", 45.0))
    side_avoid_steer_cmd = float(beh_cfg.get("side_avoid_steer_cmd", 20.0))
    avoid_offset_to_meters = float(beh_cfg.get("avoid_offset_to_meters", 1.2))
    emergency_brake_cmd = float(beh_cfg.get("emergency_brake_cmd", -100.0))
    stop_brake_cmd = float(beh_cfg.get("stop_brake_cmd", -60.0))

    long_cfg = params.get("longitudinal", {})
    long_ctrl = PIDLongitudinalController(
        kp=float(long_cfg.get("kp", 2.0)),
        ki=float(long_cfg.get("ki", 0.2)),
        kd=float(long_cfg.get("kd", 0.1)),
        filter_alpha=float(long_cfg.get("filter_alpha", 0.3)),
        integral_limit=float(long_cfg.get("integral_limit", 50.0)),
        min_curve_speed_kmh=float(long_cfg.get("min_curve_speed_kmh", 9.0)),
        max_lateral_accel_ms2=float(long_cfg.get("max_lateral_accel_ms2", 2.0)),
        wheelbase_m=float(long_cfg.get("wheelbase_m", 2.7)),
        max_steer_rad=float(long_cfg.get("max_steer_rad", 0.55)),
    )

    sp_cfg = params.get("stanley_pursuit", {})
    lqr_cfg = params.get("lqr", {})
    lat_ctrl = StanleyPursuitController(
        wheelbase_m=float(long_cfg.get("wheelbase_m", 2.7)),
        max_steer_rad=float(sp_cfg.get("max_steer_rad", lqr_cfg.get("max_steer_rad", 0.55))),
        k_e=float(sp_cfg.get("k_e", 1.6)),
        v_soft_ms=float(sp_cfg.get("v_soft_ms", 2.5)),
        k_pp=float(sp_cfg.get("k_pp", 1.0)),
        lookahead_min_m=float(sp_cfg.get("lookahead_min_m", 2.4)),
        lookahead_gain_s=float(sp_cfg.get("lookahead_gain_s", 0.14)),
        input_lpf_hz=float(sp_cfg.get("input_lpf_hz", lqr_cfg.get("input_lpf_hz", 6.0))),
        steer_rate_limit_rad_s=float(sp_cfg.get("steer_rate_limit_rad_s", lqr_cfg.get("steer_rate_limit_rad_s", 2.2))),
        steer_sign=float(sp_cfg.get("steer_sign", 1.0)),
    )

    csv_path, log_fh, writer = create_telemetry_logger(LOGS_DIR)
    car = Car(sensor_angle=int(sens_cfg.get('angle_deg', 40)))
    nurbs_cfg = params.get("nurbs", {})
    nurbs_enabled = bool(nurbs_cfg.get("enabled", True))
    nurbs_planner = WeightedNURBSPlanner(
        lookahead_min_m=float(nurbs_cfg.get("lookahead_min_m", 1.4)),
        lookahead_gain=float(nurbs_cfg.get("lookahead_gain", 0.25)),
        lookahead_max_m=float(nurbs_cfg.get("lookahead_max_m", 4.5)),
        bev_horizon_m=float(nurbs_cfg.get("bev_horizon_m", 7.5)),
        w_p0=float(nurbs_cfg.get("w_p0", 2.0)),
        w_p1=float(nurbs_cfg.get("w_p1", 1.2)),
        w_p2_lane=float(nurbs_cfg.get("w_p2_lane", 1.4)),
        w_p3_lane=float(nurbs_cfg.get("w_p3_lane", 1.0)),
        w_p2_turn_apex=float(nurbs_cfg.get("w_p2_turn_apex", 2.4)),
        turn_lateral_m=float(nurbs_cfg.get("turn_lateral_m", 3.2)),
        turn_forward_m=float(nurbs_cfg.get("turn_forward_m", 5.5)),
        num_samples=int(nurbs_cfg.get("num_samples", 32)),
    )
    bev_visualizer = BEVAerialVisualizer() if (show_bev or show_cam) else None
    hsv_viewer = None
    if show_hsv:
        from hsv_debug_viewer import HSVLiveViewer

        hsv_viewer = HSVLiveViewer(separate=False)
    lap_timer = None
    if show_lane or show_cam or show_bev:
        from lap_timer import LapTimerWindow

        lap_timer = LapTimerWindow()
    bridge_cfg = params.get("live_bridge", {})
    live_bridge = LiveTuningBridge(
        enabled=bool(bridge_cfg.get("enabled", True)),
        host=str(bridge_cfg.get("host", "127.0.0.1")),
        telemetry_port=int(bridge_cfg.get("telemetry_port", 25010)),
        command_port=int(bridge_cfg.get("command_port", 25011)),
    )
    min_period = 1.0 / max(loop_hz, 1.0)

    print(
        f"[main] Perception: {perc_mode} | Controller: Stanley+PurePursuit "
        f"(k_e={lat_ctrl.k_e}, k_pp={lat_ctrl.k_pp}, Ld_min={lat_ctrl.lookahead_min_m}) | "
        f"Target: {base_target_speed_kmh:.1f} km/h | Log: {csv_path}"
    )

    try:
        car.connect(server=host, port=port, timeout=timeout)
        print(f"[main-lqr] Connected to AVIS Engine at {host}:{port}")

        car.setControls(0, 0)
        startup_retries = 5
        consecutive_drops = 0
        max_runtime_drops = 5
        lane_lost_since: float | None = None
        avoid_state = "idle"
        avoid_since = 0.0
        clear_since: float | None = None
        base_target_lane = str(perc_cfg.get("target_lane", "right"))
        obs_warn_cm = float(sens_cfg.get("warning_distance_cm", 650.0))
        prev_steering = 0.0
        prev_time = time.perf_counter() - min_period
        while True:
            cycle_start = time.perf_counter()
            dt = max(cycle_start - prev_time, 1e-4)
            prev_time = cycle_start

            base_target_speed_kmh = live_bridge.poll_commands(
                lat_ctrl=lat_ctrl,
                long_ctrl=long_ctrl,
                base_target_speed_kmh=base_target_speed_kmh,
                params_path=params_path,
            )

            if not car.getData():
                detail = str(car.last_error)
                if startup_retries and detail.startswith('packet chars='):
                    startup_retries -= 1
                    print(f'[AVIS] Waiting for initial telemetry: {detail}')
                    time.sleep(.15)
                    prev_time = time.perf_counter() - min_period
                    continue
                if startup_retries == 0 and consecutive_drops < max_runtime_drops:
                    consecutive_drops += 1
                    print(f'[AVIS] Transient telemetry drop ({consecutive_drops}/{max_runtime_drops}): {detail}')
                    time.sleep(0.05)
                    prev_time = time.perf_counter() - min_period
                    continue
                raise ConnectionError(f'Incomplete or invalid AVIS packet: {detail}')
            startup_retries = 0
            consecutive_drops = 0
            actual_speed_kmh = car.getSpeed()
            raw_sensors = car.getSensors()
            frame = car.getImage()

            sensor_state = sensor_processor.update(raw_sensors)
            filtered_sensors = [sensor_state.left_cm, sensor_state.center_cm, sensor_state.right_cm]

            if lane_detector is not None:
                front_min_cm = min(sensor_state.center_cm, sensor_state.right_cm)
                if avoid_state == "idle":
                    if (sensor_state.center_cm < obs_warn_cm or sensor_state.right_cm < 0.75 * obs_warn_cm) and (
                        sensor_state.left_cm > front_min_cm + 60.0
                    ):
                        avoid_state = "avoiding_left"
                        avoid_since = cycle_start
                        clear_since = None
                        lane_detector.target_lane = "left"
                        print(f"[AVOID] Obstacle ({front_min_cm:.0f}cm) -> switching to LEFT lane")
                elif avoid_state == "avoiding_left":
                    lane_detector.target_lane = "left"
                    elapsed_avoid = cycle_start - avoid_since
                    if elapsed_avoid >= 1.8 and front_min_cm > obs_warn_cm + 150.0:
                        if clear_since is None:
                            clear_since = cycle_start
                        elif (cycle_start - clear_since) >= 0.6:
                            avoid_state = "returning_right"
                            avoid_since = cycle_start
                            clear_since = None
                            lane_detector.target_lane = base_target_lane
                            print("[AVOID] Path clear -> returning to RIGHT lane")
                    else:
                        clear_since = None
                    if elapsed_avoid >= 5.5:
                        avoid_state = "returning_right"
                        avoid_since = cycle_start
                        clear_since = None
                        lane_detector.target_lane = base_target_lane
                        print("[AVOID] Max hold -> returning to RIGHT lane")
                elif avoid_state == "returning_right":
                    lane_detector.target_lane = base_target_lane
                    if (cycle_start - avoid_since) >= 2.8:
                        avoid_state = "idle"

            lane_curvature = 0.0
            if friend_adapter is not None:
                perc = friend_adapter.process(frame=frame, raw_sensors_cm=filtered_sensors, dt=dt)
            else:
                assert lane_detector is not None
                lane = lane_detector.detect(frame=frame, dt=dt, speed_kmh=actual_speed_kmh)
                lane_curvature = float(getattr(lane, "curvature", 0.0))
                perc = PerceptionOutput(
                    lateral_error=lane.lateral_error,
                    heading_error=lane.heading_error,
                    lanes_ok=lane.confidence > 0.7,
                    confidence=lane.confidence,
                    avoid_state=avoid_state,
                    lane_waypoints_m=lane.waypoints_m,
                    sensors_cm=filtered_sensors,
                )

            bg_out = boundary_guard.evaluate(frame=frame, steering_cmd=prev_steering, render=show_lane) if frame is not None else None
            lateral_target_shift = perc.avoid_offset_frac * avoid_offset_to_meters
            nurbs_out = None
            if nurbs_enabled:
                nurbs_out = nurbs_planner.plan(
                    lane_waypoints_m=perc.lane_waypoints_m,
                    lateral_error_m=perc.lateral_error,
                    heading_error_rad=perc.heading_error,
                    speed_kmh=actual_speed_kmh,
                    avoid_shift_m=lateral_target_shift,
                    turn_intent=perc.turn_intent,
                    lanes_ok=perc.lanes_ok,
                    confidence=perc.confidence,
                )
                ctrl_lat_err = nurbs_out.lateral_error_m
                ctrl_hdg_err = nurbs_out.heading_error_rad
            else:
                ctrl_lat_err = perc.lateral_error - lateral_target_shift
                ctrl_hdg_err = perc.heading_error
                if avoid_state == "returning_right":
                    ret_u = min(1.0, max(0.0, (cycle_start - avoid_since) / 2.8))
                    ret_scale = 0.15 + 0.85 * (ret_u * ret_u * (3.0 - 2.0 * ret_u))
                    ctrl_lat_err *= ret_scale
                    ctrl_hdg_err *= ret_scale

            if not nurbs_enabled and perc.turn_intent == "right":
                steering = clamp_steering(turn_steer_cmd)
            elif not nurbs_enabled and perc.turn_intent == "left":
                steering = clamp_steering(-turn_steer_cmd)
            else:
                steering = lat_ctrl.compute(
                    lateral_error=ctrl_lat_err,
                    heading_error=ctrl_hdg_err,
                    speed_kmh=actual_speed_kmh,
                    dt=dt,
                    curvature=nurbs_out.curvature if nurbs_out is not None else lane_curvature,
                )
                if perc.avoid_state == "idle" and perc.side_obstacle_dir != 0:
                    steering = clamp_steering(steering + perc.side_obstacle_dir * side_avoid_steer_cmd)

            effective_target = base_target_speed_kmh
            if perc.speed_limit_kmh is not None:
                effective_target = min(effective_target, perc.speed_limit_kmh)
            if perc.crosswalk_active:
                effective_target = min(effective_target, crosswalk_speed_kmh)
            if perc.turn_intent is not None:
                effective_target = min(effective_target, turn_speed_kmh)
            if perc.avoid_state != "idle":
                effective_target = min(effective_target, avoid_speed_kmh)
            if sensor_state.obstacle_center or perc.vision_obstacle_near:
                effective_target = min(effective_target, base_target_speed_kmh * obstacle_slow_factor)

            active_curv = nurbs_out.curvature if nurbs_out is not None else lane_curvature
            if abs(active_curv) > 1e-4:
                curve_limit = 3.6 * math.sqrt(long_ctrl.max_lateral_accel_ms2 / abs(active_curv))
                effective_target = min(effective_target, curve_limit)
            if not perc.lanes_ok and not perc.turn_intent:
                effective_target = min(effective_target, 10.0)
            effective_target = long_ctrl.compute_effective_target_speed(
                effective_target, steering, ctrl_hdg_err)

            if perc.confidence >= 0.2 or perc.turn_intent:
                lane_lost_since = None
            elif lane_lost_since is None:
                lane_lost_since = cycle_start

            stop_reason = ''
            if sensor_state.emergency_stop:
                stop_reason = 'sensor_emergency'
            elif perc.stop_requested:
                stop_reason = perc.stop_reason or 'perception'
            elif lane_lost_since is not None and (cycle_start - lane_lost_since) >= 1.5:
                stop_reason = 'lane_lost'
            elif effective_target <= 0:
                stop_reason = 'zero_target'
            stop_flag = bool(stop_reason)
            if stop_flag:
                effective_target = 0.0
                brake = emergency_brake_cmd if sensor_state.emergency_stop else stop_brake_cmd
                throttle = clamp_speed(brake) if actual_speed_kmh > 1.0 else 0.0
                steering = 0.0
                long_ctrl.reset()
                lat_ctrl.reset()
            else:
                throttle = long_ctrl.compute(effective_target, actual_speed_kmh, dt)
                if actual_speed_kmh <= 1.0:
                    throttle = max(0.0, throttle)

            car.setControls(throttle if drive else 0, steering if drive else 0)
            prev_steering = 0.0 if stop_flag else float(steering)

            if show_cam and frame is not None:
                import cv2

                vis = _draw_perception_overlay(frame, perc, steering, actual_speed_kmh, effective_target)
                cv2.imshow("AVIS Perception View", vis)
                cv2.waitKey(1)

            if (show_bev or show_cam) and bev_visualizer is not None and nurbs_out is not None:
                bev_visualizer.show(
                    nurbs=nurbs_out,
                    bev_debug=perc.bev_debug,
                    steering_cmd=steering,
                    speed_kmh=actual_speed_kmh,
                    target_kmh=effective_target,
                )

            if hsv_viewer is not None and frame is not None:
                if not hsv_viewer.update(frame, wait_ms=1):
                    print("\n[main-lqr] HSV viewer closed by user. Stopping vehicle...")
                    break

            if show_lane and lane_detector is not None and lane_detector.last_debug_masks:
                import cv2

                masks = lane_detector.last_debug_masks
                if "road_mask" in masks:
                    cv2.imshow("Lane: Road Mask", cv2.resize(masks["road_mask"], (320, 200), interpolation=cv2.INTER_NEAREST))
                if "active_lane" in masks:
                    cv2.imshow("Lane: Active Lane Mask", cv2.resize(masks["active_lane"], (320, 200), interpolation=cv2.INTER_NEAREST))
                if "yellow_tracker" in masks:
                    import numpy as np

                    yt_img = cv2.resize(masks["yellow_tracker"], (420, 220), interpolation=cv2.INTER_LINEAR)
                    header = np.full((30, 420, 3), (20, 24, 34), dtype=np.uint8)
                    meta = masks.get("yellow_tracker_meta")
                    if meta is not None and len(meta) >= 2:
                        hud = f"Target {int(meta[0])}   Yellow {int(meta[1])}   Steering {steering:+.0f}"
                    else:
                        hud = f"Steering {steering:+.0f}"
                    cv2.putText(header, hud, (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
                    cv2.imshow("Lane: Yellow Tracker", np.vstack([header, yt_img]))
                if bg_out is not None and bg_out.vis_frame is not None:
                    cv2.imshow("Lane: Boundary Guard", cv2.resize(bg_out.vis_frame, (420, 240), interpolation=cv2.INTER_LINEAR))
                key = cv2.waitKey(1) & 0xFF
                if lap_timer is not None:
                    lap_timer.update(actual_speed_kmh, key=key)
                if key in (27, ord("q")):
                    print("\n[main-lqr] Lane mask viewer closed by user. Stopping vehicle...")
                    break
            elif lap_timer is not None:
                import cv2

                key = cv2.waitKey(1) & 0xFF
                lap_timer.update(actual_speed_kmh, key=key)
                if key in (27, ord("q")):
                    print("\n[main] Lap timer closed by user. Stopping vehicle...")
                    break

            lt = lat_ctrl.last_terms
            lont = long_ctrl.last_terms
            writer.writerow(
                {
                    "timestamp": f"{time.time():.6f}",
                    "dt": f"{dt:.6f}",
                    "target_speed_kmh": f"{effective_target:.3f}",
                    "actual_speed_kmh": f"{actual_speed_kmh:.3f}",
                    "throttle": f"{throttle:.3f}",
                    "steering": f"{steering:.3f}",
                    "lateral_error": f"{perc.lateral_error:.5f}",
                    "heading_error": f"{perc.heading_error:.5f}",
                    "lanes_ok": int(perc.lanes_ok),
                    "avoid_state": perc.avoid_state,
                    "stop_requested": int(stop_flag),
                    "stop_reason": stop_reason,
                    "turn_intent": perc.turn_intent or "",
                    "light_state": perc.light_state or "",
                    "crosswalk_active": int(perc.crosswalk_active),
                    "sign_name": perc.sign_name,
                    "lat_k_lat_term": f"{lt.k_lat_term:.4f}",
                    "lat_k_hdg_term": f"{lt.k_hdg_term:.4f}",
                    "lat_k_lat_gain": f"{lt.k_lat_gain:.4f}",
                    "lat_k_hdg_gain": f"{lt.k_hdg_gain:.4f}",
                    "lon_p": f"{lont.p:.4f}",
                    "lon_i": f"{lont.i:.4f}",
                    "lon_d": f"{lont.d:.4f}",
                }
            )
            log_fh.flush()

            live_bridge.send_telemetry(
                {
                    "t": time.time(),
                    "dt": dt,
                    "target_speed_kmh": effective_target,
                    "actual_speed_kmh": actual_speed_kmh,
                    "throttle": throttle,
                    "steering": steering,
                    "lateral_error": perc.lateral_error,
                    "heading_error": perc.heading_error,
                    "lat_k_lat_term": lt.k_lat_term,
                    "lat_k_hdg_term": lt.k_hdg_term,
                    "lon_p": lont.p,
                    "lon_i": lont.i,
                    "lon_d": lont.d,
                    "lanes_ok": int(perc.lanes_ok),
                }
            )

            elapsed = time.perf_counter() - cycle_start
            if elapsed < min_period:
                time.sleep(min_period - elapsed)
    except KeyboardInterrupt:
        print("\n[main-lqr] Interrupted by user. Stopping vehicle...")
    finally:
        car.stop()
        live_bridge.close()
        log_fh.close()
        if show_cam or show_bev or show_hsv or show_lane:
            try:
                import cv2

                cv2.destroyAllWindows()
            except Exception:
                pass
        print("[main-lqr] Vehicle stopped and telemetry log closed.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AVIS Engine LQR autonomous control loop.")
    parser.add_argument("--params", type=Path, default=DEFAULT_PARAMS_PATH)
    parser.add_argument("--rate", type=float, default=30.0)
    parser.add_argument("--show-cam", action="store_true", help="Show live camera + aerial BEV/NURBS view.")
    parser.add_argument("--show-bev", action="store_true", help="Show live aerial BEV + Weighted NURBS view.")
    parser.add_argument("--show-hsv", action="store_true", help="Show live 5-panel HSV & Search Strip viewer.")
    parser.add_argument("--show-lane", action="store_true", default=True, help="Show live road/active lane masks (default: on).")
    parser.add_argument("--no-lane", action="store_false", dest="show_lane", help="Disable live lane mask windows.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--drive', action='store_true', help='Enable commands in AVIS simulator')
    mode.add_argument('--preview', action='store_true', help='Zero commands (default)')
    parser.add_argument('--avoid', action='store_true', help='Experimental lateral offset in friend_pipeline')
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(params_path=args.params, loop_hz=args.rate, show_cam=args.show_cam, show_bev=args.show_bev,
        show_hsv=args.show_hsv, show_lane=args.show_lane, drive=args.drive, avoid=args.avoid)
