"""Side-effect-free adapter wrapping the friend's perception pipeline.

Converts raw camera frames and [front_left, front_center, front_right] distance
sensor readings (cm) into a single control-ready `PerceptionOutput` dataclass:
    - Lane tracking: `lateral_error` (m), `heading_error` (rad), `lanes_ok`, `confidence`
    - Obstacle cues: vision barrier bottom/center fractions, CNN score, flags
    - Intent flags: `stop_requested`, `speed_limit_kmh`, `turn_intent`,
      `crosswalk_active`, `light_state`, `avoid_state`, `avoid_offset_frac`,
      `side_obstacle_dir`

Design notes:
    - Does NOT import `drive_with_signs_fixed.py` directly, because that script
      connects to AVIS Engine and runs an infinite loop at import time.
    - Safely guards optional PyTorch imports (`sign_model.py`, `obstacle_model.py`)
      and missing weights (`traffic_sign_cnn.pt`, `obstacle_cnn.pt`) as non-fatal
      with clear `[WARN]` messages.
    - Blue arrow turn signs, traffic lights, crosswalks, BEV lane detection,
      and heuristic barrier detection all run with pure OpenCV even without PyTorch.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# Optional PyTorch & friend CNN model imports (non-fatal if unavailable)
try:
    import torch  # type: ignore
except Exception:  # pragma: no cover
    torch = None

try:
    from .sign_model import TrafficSignCNN, preprocess as sign_preprocess  # type: ignore
except Exception:  # pragma: no cover
    TrafficSignCNN = None
    sign_preprocess = None

try:
    from .obstacle_model import load_obstacle_model, predict_obstacle  # type: ignore
except Exception:  # pragma: no cover
    load_obstacle_model = None
    predict_obstacle = None


# GTSRB class mappings
SIGN_NAMES: Dict[int, str] = {
    0: "Speed 20", 1: "Speed 30", 2: "Speed 50", 3: "Speed 60", 4: "Speed 70",
    5: "Speed 80", 6: "End speed 80", 7: "Speed 100", 8: "Speed 120",
    13: "Yield", 14: "Stop", 17: "No entry", 25: "Road work",
    33: "Turn right", 34: "Turn left", 35: "Ahead only", 36: "Straight/right",
    37: "Straight/left", 38: "Keep right", 39: "Keep left", 40: "Roundabout",
}
SPEED_LIMITS: Dict[int, float] = {
    0: 20.0, 1: 30.0, 2: 50.0, 3: 60.0, 4: 70.0, 5: 80.0, 7: 100.0, 8: 120.0,
}
BLUE_CLASSES = [33, 34, 35, 36, 37, 38, 39, 40]
RED_CLASSES = [
    0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17,
    18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
]
ARROW_TO_CLASS = {"right": 33, "left": 34, "up": 35}
CLASS_TO_TURN = {33: "right", 34: "left", 35: "straight"}

LIGHT_RANGES = {
    "red": [((0, 90, 100), (10, 255, 255)), ((170, 90, 100), (180, 255, 255))],
    "yellow": [((15, 90, 100), (35, 255, 255))],
    "green": [((40, 90, 100), (90, 255, 255))],
}

BEV_SRC_FRAC = ((0.30, 0.45), (0.72, 0.45), (0.90, 0.74), (0.10, 0.74))
BEV_W_FRAC = 0.80
BEV_H_FRAC = 0.40


@dataclass
class PerceptionOutput:
    """Control-ready signals extracted from one perception cycle."""

    # Lane tracking
    lateral_error: float = 0.0        # Meters (positive = lane center is right of vehicle)
    heading_error: float = 0.0        # Radians (positive = lane heading leans right)
    lanes_ok: bool = False
    confidence: float = 0.0
    lane_waypoints_m: List[Tuple[float, float]] = field(default_factory=list)
    bev_debug: Optional[Dict[str, Any]] = None

    # Distance sensors (cm)
    sensors_cm: List[float] = field(default_factory=lambda: [1500.0, 1500.0, 1500.0])

    # Vision obstacle cues
    obstacle_bottom_frac: Optional[float] = None
    obstacle_center_frac: Optional[float] = None
    obstacle_score: Optional[float] = None
    vision_obstacle_near: bool = False
    vision_obstacle_stop: bool = False

    # High-level intent flags (consumed by control layer)
    stop_requested: bool = False
    stop_reason: str = ""
    speed_limit_kmh: Optional[float] = None
    turn_intent: Optional[str] = None     # "left", "right", "straight", or None
    crosswalk_active: bool = False
    light_state: Optional[str] = None     # "red", "yellow", "green", or None
    sign_class: Optional[int] = None
    sign_name: str = ""
    sign_conf: float = 0.0

    # Avoidance state machine cues
    avoid_state: str = "idle"             # "idle", "shift", "hold", "return"
    avoid_offset_frac: float = 0.0        # Target shift fraction in lane space
    avoid_side: int = 0                   # +1 shift left, -1 shift right
    side_obstacle_dir: int = 0            # +1 obstacle left (steer right), -1 right (steer left)


class _AvoidStateMachine:
    """Time-bounded lane-shift avoidance state machine."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.shift_frac = float(cfg.get("shift_frac", 0.42))
        self.shift_time = float(cfg.get("shift_time", 0.9))
        self.clear_cm = float(cfg.get("clear_cm", 175.0))
        self.max_hold = float(cfg.get("max_hold", 5.0))
        self.clear_confirm = float(cfg.get("clear_confirm", 0.45))
        self.return_time = float(cfg.get("return_time", 1.6))
        self.side_cm = float(cfg.get("side_cm", 60.0))
        self.vis_slow_bottom = float(cfg.get("vis_slow_bottom", 0.33))

        self.state = "idle"
        self.offset = 0.0
        self.side = 0
        self.since = 0.0
        self.clear_since: Optional[float] = None
        self.return_since = 0.0
        self.last_update: Optional[float] = None

    def reset(self) -> None:
        self.state = "idle"
        self.offset = 0.0
        self.side = 0
        self.since = 0.0
        self.clear_since = None
        self.return_since = 0.0
        self.last_update = None

    def update(
        self,
        now: float,
        front_cm: Optional[float],
        front_frac: Optional[float],
        left_cm: Optional[float],
        right_cm: Optional[float],
        lanes_ok: bool,
        active: bool = True,
        obstacle_center: Optional[float] = None,
    ) -> Tuple[str, float, int]:
        chosen = left_cm if self.side > 0 else right_cm
        both_close = all(x is not None and x <= self.side_cm for x in (left_cm, right_cm))
        if not active or not lanes_ok or both_close or (self.side and chosen is not None and chosen <= self.side_cm):
            self.reset()
            return 'idle', 0.0, 0
        blocked = (
            (front_cm is not None and front_cm < self.clear_cm)
            or (front_frac is not None and front_frac >= self.vis_slow_bottom)
        )

        if self.state == "idle":
            if blocked and lanes_ok and active:
                if left_cm is not None and right_cm is not None:
                    self.side = 1 if left_cm >= right_cm else -1
                elif left_cm is not None:
                    self.side = -1 if left_cm < self.side_cm else 1
                elif right_cm is not None:
                    self.side = 1 if right_cm < self.side_cm else -1
                elif obstacle_center is not None:
                    self.side = 1 if obstacle_center >= 0.5 else -1
                else:
                    self.side = 1

                self.state = "shift"
                self.since = now
                self.offset = 0.0
                self.clear_since = None

        elif self.state == "shift":
            progress = min(1.0, (now - self.since) / max(0.01, self.shift_time))
            self.offset = self.side * self.shift_frac * progress
            if now - self.since >= self.shift_time:
                self.state = "hold"
                self.since = now

        elif self.state == "hold":
            self.offset = self.side * self.shift_frac
            if blocked:
                self.clear_since = None
            else:
                if self.clear_since is None:
                    self.clear_since = now
                if now - self.clear_since >= self.clear_confirm:
                    self.state = "return"
                    self.return_since = now
                    self.last_update = now
            if self.state == "hold" and now - self.since >= self.max_hold:
                self.state = "return"
                self.return_since = now
                self.last_update = now

        elif self.state == "return":
            dt = 0.03 if self.last_update is None else max(0.0, now - self.last_update)
            self.last_update = now
            decay = min(1.0, dt / max(0.1, self.return_time))
            self.offset *= (1.0 - decay)
            if abs(self.offset) < 0.025 or now - self.return_since >= self.return_time:
                self.offset = 0.0
                self.state = "idle"
                self.side = 0
                self.clear_since = None

        return self.state, self.offset, self.side


class FriendPipelineAdapter:
    """Wraps the friend's BEV lane, sign, traffic light, crosswalk, and obstacle pipeline."""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config or {}
        base_dir = Path(__file__).resolve().parent

        # Lane geometry settings
        self.lane_width_meters = float(cfg.get("lane_width_meters", 3.5))
        self.lane_slope_max = float(cfg.get("lane_slope_max", 3.0))
        self.lane_band_margin = float(cfg.get("lane_band_margin", 0.6))
        self.canny_low = int(cfg.get("canny_low", 50))
        self.canny_high = int(cfg.get("canny_high", 150))

        # Traffic sign settings
        self.sign_conf_threshold = float(cfg.get("sign_conf_threshold", 0.90))
        self.sign_confirm_frames = int(cfg.get("sign_confirm_frames", 2))
        self.crop_margin = float(cfg.get("sign_crop_margin", 0.12))
        self.stop_seconds = float(cfg.get("stop_seconds", 3.0))
        self.stop_ignore_seconds = float(cfg.get("stop_ignore_seconds", 5.0))
        self.turn_trigger_h_frac = float(cfg.get("turn_trigger_h_frac", 0.10))
        self.turn_lost_delay = float(cfg.get("turn_lost_delay", 0.4))
        self.turn_duration = float(cfg.get("turn_duration", 2.0))
        self.straight_duration = float(cfg.get("straight_duration", 1.5))
        self.turn_cooldown_seconds = float(cfg.get("turn_cooldown_seconds", 3.0))
        self.pending_timeout = float(cfg.get("pending_timeout", 8.0))
        self.speed_limit_scale = float(cfg.get("speed_limit_scale", 0.75))

        # Traffic light settings
        self.light_min_d_frac = float(cfg.get("light_min_d_frac", 0.025))
        self.light_hold_seconds = float(cfg.get("light_hold_seconds", 1.5))
        self.light_single_v = float(cfg.get("light_single_v", 195.0))
        self.light_margin = float(cfg.get("light_margin", 8.0))

        # Crosswalk settings
        self.crosswalk_hold_seconds = float(cfg.get("crosswalk_hold_seconds", 1.5))

        # Vision obstacle settings
        self.vis_stop_bottom = float(cfg.get("vis_stop_bottom", 0.55))
        self.vis_slow_bottom = float(cfg.get("vis_slow_bottom", 0.33))
        self.obstacle_model_conf = float(cfg.get("obstacle_model_conf", 0.6))
        self.obstacle_band_bottom = float(cfg.get("obstacle_model_band_bottom", 0.30))
        self.road_hue_tol = float(cfg.get("road_gate_hue_tol", 10.0))
        self.road_sat_tol = float(cfg.get("road_gate_sat_tol", 20.0))
        self.road_val_tol = float(cfg.get("road_gate_val_tol", 25.0))
        self.side_obstacle_cm = float(cfg.get("side_obstacle_cm", 60.0))

        # Avoidance state machine
        avoid_cfg = dict(cfg.get("avoid", {}))
        avoid_cfg.setdefault("side_cm", self.side_obstacle_cm)
        avoid_cfg.setdefault("vis_slow_bottom", self.vis_slow_bottom)
        self.avoid_enabled = bool(cfg.get('avoid_enabled', False))
        self.bev_horizon_m = float(cfg.get('bev_horizon_m', 7.5))
        self._avoid = _AvoidStateMachine(avoid_cfg)

        # Optional CNN weights
        sign_weights = str(cfg.get("sign_model_path", base_dir / "traffic_sign_cnn.pt"))
        obs_weights = str(cfg.get("obstacle_model_path", base_dir / "obstacle_cnn.pt"))
        yolo_weights = str(cfg.get("yolo_barrier_weights", base_dir / "weights" / "best.pt"))
        self._sign_model = self._load_sign_model(sign_weights)
        self._obstacle_model = self._load_obstacle_model(obs_weights)
        self._yolo_barrier = self._load_yolo_barrier(yolo_weights)
        self._class_masks = self._build_class_masks()

        # Stateful perception timers
        self._elapsed: float = 0.0
        self._last_lat_error: float = 0.0
        self._last_hdg_error: float = 0.0
        self._seen_cls: Optional[int] = None
        self._seen_count: int = 0
        self._stop_until: float = 0.0
        self._ignore_stop_until: float = 0.0
        self._pending_turn: Optional[Dict[str, Any]] = None
        self._turn_until: float = 0.0
        self._turn_cooldown: float = 0.0
        self._active_turn_intent: Optional[str] = None
        self._light_stop: bool = False
        self._light_last_seen: float = 0.0
        self._cross_until: float = 0.0
        self._active_speed_limit: Optional[float] = None

    def _build_class_masks(self) -> Dict[str, Any]:
        if torch is None:
            return {}
        masks: Dict[str, Any] = {}
        for name, ids in (("blue", BLUE_CLASSES), ("red", RED_CLASSES)):
            m = torch.full((43,), float("-inf"))
            m[ids] = 0.0
            masks[name] = m
        return masks

    def _load_sign_model(self, path: str) -> Any:
        if torch is None or TrafficSignCNN is None:
            print("[WARN] PyTorch/sign_model unavailable; red-sign CNN disabled (blue arrow OpenCV still active).")
            return None
        if not path or not os.path.exists(path):
            print(f"[WARN] Sign weights not found at '{path}'. Continuing without traffic-sign CNN.")
            return None
        try:
            model = TrafficSignCNN(43)
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            model.eval()
            print(f"[INFO] Loaded traffic sign CNN: {path}")
            return model
        except Exception as exc:
            print(f"[WARN] Could not load traffic sign CNN '{path}': {exc}")
            return None

    def _load_obstacle_model(self, path: str) -> Any:
        if torch is None or load_obstacle_model is None:
            print("[WARN] PyTorch/obstacle_model unavailable; vision obstacle heuristic active without CNN.")
            return None
        if not path or not os.path.exists(path):
            print(f"[WARN] Obstacle weights not found at '{path}'. Continuing with heuristic detector.")
            return None
        model = load_obstacle_model(path)
        if model is not None:
            print(f"[INFO] Loaded obstacle CNN: {path}")
        return model

    def _load_yolo_barrier(self, path: str) -> Any:
        if not path or not os.path.exists(path):
            print(f"[WARN] YOLO barrier weights not found at '{path}'. Using heuristic obstacle detector.")
            return None
        try:
            from .barrier_yolo import BarrierDetector

            det = BarrierDetector(weights=path)
            print(f"[INFO] Loaded YOLO barrier detector: {path}")
            return det
        except Exception as exc:
            print(f"[WARN] Could not load YOLO barrier detector '{path}': {exc}")
            return None

    def reset(self) -> None:
        """Reset all stateful timers and smoothing buffers."""
        self._elapsed = 0.0
        self._last_lat_error = 0.0
        self._last_hdg_error = 0.0
        self._seen_cls = None
        self._seen_count = 0
        self._stop_until = 0.0
        self._ignore_stop_until = 0.0
        self._pending_turn = None
        self._turn_until = 0.0
        self._turn_cooldown = 0.0
        self._active_turn_intent = None
        self._light_stop = False
        self._light_last_seen = 0.0
        self._cross_until = 0.0
        self._active_speed_limit = None
        self._avoid.reset()

    # ---------------- Lane detection (BEV + Hough) ----------------
    def _detect_lanes_bev(self, frame: np.ndarray) -> Tuple[float, float, bool, float]:
        """Return (lateral_error_m, heading_error_rad, lanes_ok, confidence)."""
        self.camera_lanes = []
        h, w = frame.shape[:2]
        bw = max(1, int(BEV_W_FRAC * w))
        bh = max(1, int(BEV_H_FRAC * h))
        src = np.float32([(fx * w, fy * h) for fx, fy in BEV_SRC_FRAC])
        dst = np.float32([(0, 0), (bw - 1, 0), (bw - 1, bh - 1), (0, bh - 1)])
        mat = cv2.getPerspectiveTransform(src, dst)
        bev = cv2.warpPerspective(frame, mat, (bw, bh), flags=cv2.INTER_LINEAR)
        self._bev = bev

        gray = cv2.cvtColor(bev, cv2.COLOR_BGR2GRAY) if bev.ndim == 3 else bev
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), self.canny_low, self.canny_high)
        raw_lines = cv2.HoughLinesP(
            edges, 2, np.pi / 180.0, 50, np.array([]), minLineLength=20, maxLineGap=10
        )

        if raw_lines is None or np.asarray(raw_lines).size == 0:
            self._last_lat_error *= 0.9
            self._last_hdg_error *= 0.9
            return self._last_lat_error, self._last_hdg_error, False, 0.0

        arr = np.asarray(raw_lines)
        lines_iter = [arr] if arr.ndim == 1 else arr
        mid = bw / 2.0
        left: List[Tuple[float, float]] = []
        right: List[Tuple[float, float]] = []

        for seg in lines_iter:
            line = np.asarray(seg).reshape(-1)
            if line.size < 4:
                continue
            x1, y1, x2, y2 = float(line[0]), float(line[1]), float(line[2]), float(line[3])
            if abs(y2 - y1) <= abs(x2 - x1):
                continue
            try:
                m, c = np.polyfit((y1, y2), (x1, x2), 1)
            except Exception:
                continue
            if abs(m) > self.lane_slope_max:
                continue
            x_bottom = m * bh + c
            if x_bottom < -self.lane_band_margin * bw or x_bottom > (1.0 + self.lane_band_margin) * bw:
                continue
            (left if (x1 + x2) / 2.0 < mid else right).append((float(m), float(c)))

        if not left and not right:
            self._last_lat_error *= 0.9
            self._last_hdg_error *= 0.9
            return self._last_lat_error, self._last_hdg_error, False, 0.0

        half_lane_px = bw * 0.30
        if left and right:
            lm, lc = np.average(left, axis=0)
            rm, rc = np.average(right, axis=0)
            lx_bot = lm * bh + lc
            rx_bot = rm * bh + rc
            lane_center_px = 0.5 * (lx_bot + rx_bot)
            min_lane_px = max(0.30 * bw, 20.0)
            raw_width_px = rx_bot - lx_bot
            if raw_width_px < min_lane_px:
                # Crossed or too-narrow lane pair; fall back to nominal lane width
                lane_width_px = 2.0 * half_lane_px
                lanes_ok = False
                confidence = 0.4
            else:
                lane_width_px = raw_width_px
                lanes_ok = True
                confidence = 1.0
                # Project both fitted BEV edges back into the YOLO camera frame.
                edges_bev = np.float32([[[lc, 0], [lx_bot, bh]], [[rc, 0], [rx_bot, bh]]])
                inverse = cv2.getPerspectiveTransform(dst, src)
                self.camera_lanes = cv2.perspectiveTransform(edges_bev, inverse).reshape(2, 4).tolist()
            meters_per_px = self.lane_width_meters / lane_width_px
            avg_slope = 0.5 * (lm + rm)
        elif left:
            lm, lc = np.average(left, axis=0)
            lx_bot = lm * bh + lc
            lane_center_px = lx_bot + half_lane_px
            meters_per_px = self.lane_width_meters / max(2.0 * half_lane_px, 1.0)
            avg_slope = lm
            lanes_ok = False
            confidence = 0.5
        else:
            rm, rc = np.average(right, axis=0)
            rx_bot = rm * bh + rc
            lane_center_px = rx_bot - half_lane_px
            meters_per_px = self.lane_width_meters / max(2.0 * half_lane_px, 1.0)
            avg_slope = rm
            lanes_ok = False
            confidence = 0.5

        max_lat = self.lane_width_meters * 1.5
        lat_err_m = float(np.clip((lane_center_px - mid) * meters_per_px, -max_lat, max_lat))
        # In BEV x = m*y + c; negative m means line leans right going forward (upward y decreases)
        hdg_err_rad = float(math.atan2(-avg_slope * meters_per_px * bh, self.bev_horizon_m))

        self._last_lat_error = lat_err_m
        self._last_hdg_error = hdg_err_rad
        return lat_err_m, hdg_err_rad, lanes_ok, confidence

    def _detect_lanes_sliding_window(
        self, bev: np.ndarray, n_windows: int = 8
    ) -> Tuple[List[Tuple[float, float]], Dict[str, Any]]:
        """Extract curved lane center waypoints from the same warp used for Hough."""
        bh, bw = bev.shape[:2]
        bev_horizon_m = self.bev_horizon_m

        gray = cv2.cvtColor(bev, cv2.COLOR_BGR2GRAY) if bev.ndim == 3 else bev
        # Isolate bright lane markings relative to local road brightness
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh_val = max(140, int(np.percentile(blurred, 88)))
        _, binary = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY)

        # Histogram on bottom half for base left/right peaks
        hist = np.sum(binary[bh // 2 :, :] > 0, axis=0)
        mid = bw // 2
        left_peak = int(np.argmax(hist[:mid])) if np.max(hist[:mid]) > 2 else int(bw * 0.20)
        right_peak = int(np.argmax(hist[mid:]) + mid) if np.max(hist[mid:]) > 2 else int(bw * 0.80)

        win_h = max(4, bh // n_windows)
        margin = max(12, int(0.14 * bw))
        minpix = 12
        nz_y, nz_x = np.nonzero(binary)

        left_cur, right_cur = left_peak, right_peak
        sw_boxes: List[Tuple[int, int, int, int, str]] = []
        left_pts: List[Tuple[int, int]] = []
        right_pts: List[Tuple[int, int]] = []
        mid_pts: List[Tuple[int, int]] = []
        waypoints_m: List[Tuple[float, float]] = []

        nominal_width_px = max(float(right_peak - left_peak), 0.45 * bw)
        meters_per_px = self.lane_width_meters / nominal_width_px

        for win in range(n_windows):
            y_low = bh - (win + 1) * win_h
            y_high = bh - win * win_h
            y_mid = (y_low + y_high) // 2

            lx_low, lx_high = max(0, left_cur - margin), min(bw, left_cur + margin)
            rx_low, rx_high = max(0, right_cur - margin), min(bw, right_cur + margin)

            l_inds = np.where(
                (nz_y >= y_low) & (nz_y < y_high) & (nz_x >= lx_low) & (nz_x < lx_high)
            )[0]
            r_inds = np.where(
                (nz_y >= y_low) & (nz_y < y_high) & (nz_x >= rx_low) & (nz_x < rx_high)
            )[0]

            has_l = len(l_inds) >= minpix
            has_r = len(r_inds) >= minpix
            if has_l:
                left_cur = int(np.mean(nz_x[l_inds]))
                left_pts.append((left_cur, y_mid))
                sw_boxes.append((lx_low, y_low, lx_high, y_high, "L"))
            if has_r:
                right_cur = int(np.mean(nz_x[r_inds]))
                right_pts.append((right_cur, y_mid))
                sw_boxes.append((rx_low, y_low, rx_high, y_high, "R"))

            if has_l and has_r and (right_cur - left_cur) > 0.25 * bw:
                cx_px = 0.5 * (left_cur + right_cur)
                w_px = float(right_cur - left_cur)
                meters_per_px = self.lane_width_meters / w_px
            elif has_l:
                cx_px = float(left_cur) + 0.5 * nominal_width_px
            elif has_r:
                cx_px = float(right_cur) - 0.5 * nominal_width_px
            else:
                continue

            mid_pts.append((int(cx_px), y_mid))
            x_m = float(np.clip((cx_px - mid) * meters_per_px, -self.lane_width_meters, self.lane_width_meters))
            y_m = float(((bh - y_mid) / max(bh, 1)) * bev_horizon_m)
            waypoints_m.append((x_m, y_m))

        bev_debug = {
            "bev_image": bev,
            "sw_boxes": sw_boxes,
            "left_pts": left_pts,
            "right_pts": right_pts,
            "mid_pts": mid_pts,
            "meters_per_px": meters_per_px,
            "bev_horizon_m": bev_horizon_m,
        }
        return waypoints_m, bev_debug

    # ---------------- Traffic lights ----------------
    def _detect_traffic_lights(
        self, frame: np.ndarray
    ) -> Tuple[Optional[str], int, List[Tuple[int, int, int, int]]]:
        h, w = frame.shape[:2]
        y_lim = max(1, int(h * 0.65))
        hsv = cv2.cvtColor(frame[:y_lim], cv2.COLOR_BGR2HSV)
        min_d, max_d = max(4, int(0.007 * w)), max(8, int(0.08 * w))
        lamps = []

        for color, ranges in LIGHT_RANGES.items():
            mask = np.zeros(hsv.shape[:2], np.uint8)
            for lo, hi in ranges:
                mask |= cv2.inRange(hsv, lo, hi)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                x, y, bw, bh = cv2.boundingRect(cnt)
                if bh <= 0 or not (min_d <= bw <= max_d) or not (0.7 < bw / bh < 1.4):
                    continue
                if cv2.contourArea(cnt) / float(bw * bh) < 0.45:
                    continue
                pixels = hsv[y:y + bh, x:x + bw, 2][mask[y:y + bh, x:x + bw] > 0]
                if pixels.size == 0:
                    continue
                lamps.append(
                    {
                        "color": color,
                        "box": (x, y, bw, bh),
                        "cx": x + bw / 2.0,
                        "cy": y + bh / 2.0,
                        "d": bw,
                        "v": float(pixels.mean()),
                    }
                )

        best_group = []
        for ref in lamps:
            grp = [
                lp for lp in lamps
                if abs(lp["cx"] - ref["cx"]) < 0.6 * ref["d"]
                and 0.6 < lp["d"] / ref["d"] < 1.6
                and abs(lp["cy"] - ref["cy"]) < 4.5 * ref["d"]
            ]
            if len({lp["color"] for lp in grp}) >= 2 and len(grp) > len(best_group):
                best_group = grp
        if not best_group:
            glow = [lp for lp in lamps if lp["v"] >= self.light_single_v and lp["d"] >= 8]
            if glow:
                best_group = [max(glow, key=lambda lp: lp["v"])]
        if not best_group:
            return None, 0, []

        best_group.sort(key=lambda lp: lp["v"], reverse=True)
        d = max(lp["d"] for lp in best_group)
        boxes = [lp["box"] for lp in best_group]
        if len(best_group) >= 2 and best_group[0]["v"] - best_group[1]["v"] < self.light_margin:
            return None, d, boxes
        return best_group[0]["color"], d, boxes

    # ---------------- Crosswalk ----------------
    def _detect_crosswalk(self, frame: np.ndarray) -> bool:
        h, w = frame.shape[:2]
        y0, y1, x0, x1 = int(h * 0.5), int(h * 0.85), int(w * 0.1), int(w * 0.9)
        roi = frame[y0:y1, x0:x1]
        if roi.size == 0:
            return False
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        white = cv2.inRange(hsv, (0, 0, 170), (180, 70, 255))
        white = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        rh, rw = white.shape

        hits = 0
        rows = list(range(0, rh, max(1, rh // 12)))
        for r in rows:
            line = (white[r] > 0).astype(np.int8)
            edges = np.diff(np.concatenate(([0], line, [0])))
            starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
            widths = ends - starts
            if np.sum((widths >= 2) & (widths <= 0.15 * rw)) >= 5:
                hits += 1
        if rows and hits >= 0.4 * len(rows):
            return True

        full = (white.mean(axis=1) / 255.0) > 0.5
        edges = np.diff(np.concatenate(([0], full.astype(np.int8), [0])))
        return int(np.sum(edges == 1)) >= 3

    # ---------------- Signs ----------------
    def _arrow_direction(self, crop: np.ndarray) -> Optional[str]:
        if crop.size == 0:
            return None
        crop = cv2.resize(crop, (96, 96), interpolation=cv2.INTER_CUBIC)
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        circle = np.zeros((96, 96), np.uint8)
        cv2.circle(circle, (48, 48), 40, 255, -1)
        white = cv2.inRange(hsv, (0, 0, 150), (180, 90, 255)) & circle
        white = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        ys, xs = np.nonzero(white)
        if len(xs) < 20:
            return None
        w_box, h_box = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        if max(w_box, h_box) < 12:
            return None
        dx = xs.mean() - (xs.max() + xs.min()) / 2.0
        dy = ys.mean() - (ys.max() + ys.min()) / 2.0
        if w_box >= h_box:
            if abs(dx) < 0.02 * w_box:
                return None
            return "right" if dx > 0 else "left"
        if abs(dy) < 0.02 * h_box:
            return None
        return "down" if dy > 0 else "up"

    def _find_sign_candidates(
        self, frame: np.ndarray, exclude: Sequence[Tuple[int, int, int, int]]
    ) -> List[Tuple[int, int, int, int, str]]:
        h, w = frame.shape[:2]
        x0, y1 = w // 3, int(h * 0.7)
        roi = frame[0:y1, x0:w]
        if roi.size == 0:
            return []
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        red = cv2.inRange(hsv, (0, 100, 70), (10, 255, 255)) | cv2.inRange(
            hsv, (170, 100, 70), (180, 255, 255)
        )
        blue = cv2.inRange(hsv, (100, 120, 60), (130, 255, 255))

        def _blobs(mask: np.ndarray, color: str) -> List[Tuple[int, int, int, int, str]]:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            out = []
            for cnt in contours:
                x, y, bw, bh = cv2.boundingRect(cnt)
                if bw < 20 or bh < 20 or bw > w // 2 or bh > h // 2:
                    continue
                if not (0.6 < bw / bh < 1.6):
                    continue
                if cv2.contourArea(cnt) / float(bw * bh) < 0.4:
                    continue
                out.append((x + x0, y, bw, bh, color))
            return out

        boxes = _blobs(red, "red") + _blobs(blue, "blue")
        boxes = [
            b for b in boxes
            if not any(
                b[0] < lx + lw and lx < b[0] + b[2] and b[1] < ly + lh and ly < b[1] + b[3]
                for lx, ly, lw, lh in exclude
            )
        ]
        boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
        return boxes[:3]

    def _detect_sign(
        self, frame: np.ndarray, exclude: Sequence[Tuple[int, int, int, int]]
    ) -> Tuple[Optional[int], float, Optional[Tuple[int, int, int, int, str]]]:
        best: Tuple[Optional[int], float, Optional[Tuple[int, int, int, int, str]]] = (None, 0.0, None)
        h, w = frame.shape[:2]
        for box in self._find_sign_candidates(frame, exclude):
            x, y, bw, bh, color = box
            cls: Optional[int] = None
            conf = 0.0
            if color == "blue":
                direction = self._arrow_direction(frame[y:y + bh, x:x + bw])
                if direction in ARROW_TO_CLASS:
                    cls, conf = ARROW_TO_CLASS[direction], 1.0
            elif self._sign_model is not None and torch is not None and sign_preprocess is not None:
                mx, my = int(bw * self.crop_margin), int(bh * self.crop_margin)
                crop = frame[max(0, y - my):min(h, y + bh + my), max(0, x - mx):min(w, x + bw + mx)]
                if crop.size > 0:
                    crop_rs = cv2.resize(crop, (32, 32))
                    with torch.no_grad():
                        logits = self._sign_model(sign_preprocess(crop_rs[np.newaxis]))[0]
                        mask = self._class_masks.get(color)
                        if mask is not None:
                            logits = logits + mask
                        probs = torch.softmax(logits, dim=0)
                    c_val, c_idx = probs.max(0)
                    cls, conf = int(c_idx), float(c_val)

            if cls is not None and conf >= self.sign_conf_threshold and conf > best[1]:
                best = (cls, conf, box)
        return best

    # ---------------- Vision obstacle detector ----------------
    def _detect_obstacle_vision(
        self, frame: np.ndarray
    ) -> Tuple[Optional[float], Optional[Tuple[int, int, int, int]], Optional[float]]:
        h, w = frame.shape[:2]
        y0, y1, x0, x1 = int(h * 0.25), int(h * 0.85), int(w * 0.25), int(w * 0.75)
        roi = frame[y0:y1, x0:x1]
        if roi.size == 0:
            return None, None, None

        full_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        road_patch = full_hsv[int(h * 0.90):int(h * 0.98), int(w * 0.40):int(w * 0.60)]
        road_h = road_s = road_v = None
        if road_patch.size > 0:
            road_h, road_s, road_v = (float(np.median(road_patch[:, :, c])) for c in range(3))

        roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(roi_gray, (3, 3), 0)
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        raw = roi_gray.astype(np.float32)
        noise = cv2.blur(np.abs(raw - cv2.GaussianBlur(raw, (5, 5), 0)), (9, 9))
        tex = cv2.blur(np.abs(cv2.Laplacian(gray, cv2.CV_32F)), (7, 7))
        mask = (hsv[:, :, 1] < 50) & (hsv[:, :, 2] > 95) & (hsv[:, :, 2] < 240) & (tex < 4.0) & (noise < 1.5)

        if road_h is not None:
            hue_diff = np.minimum(
                np.abs(hsv[:, :, 0].astype(np.float32) - road_h),
                180.0 - np.abs(hsv[:, :, 0].astype(np.float32) - road_h),
            )
            is_road = (
                (hue_diff <= self.road_hue_tol)
                & (np.abs(hsv[:, :, 1].astype(np.float32) - road_s) <= self.road_sat_tol)
                & (np.abs(hsv[:, :, 2].astype(np.float32) - road_v) <= self.road_val_tol)
            )
            mask = mask & ~is_road

        mask_u8 = mask.astype(np.uint8) * 255
        k = max(5, w // 45)
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        n_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask_u8)

        best = None
        for i in range(1, n_labels):
            x, y, bw, bh, area = stats[i]
            full_x, full_y = x0 + x, y0 + y
            bottom = (full_y + bh) / float(h)
            center_x = (full_x + bw / 2.0) / float(w)
            density = area / float(max(1, bw * bh))
            if (
                bw < 0.08 * w
                or bh < 0.035 * h
                or bw > 0.55 * w
                or bh > 0.30 * h
                or bottom < 0.32
                or bottom > 0.88
                or not (0.16 <= center_x <= 0.84)
                or density < 0.68
            ):
                continue
            if best is None or area > best[0]:
                best = (area, int(x), int(y), int(bw), int(bh))

        if best is not None:
            _, x, y, bw, bh = best
            box = (x0 + x, y0 + y, bw, bh)
            bottom = (y0 + y + bh) / float(h)
            score = None
            if self._obstacle_model is not None and predict_obstacle is not None:
                score = predict_obstacle(
                    self._obstacle_model, frame[box[1]:box[1] + box[3], box[0]:box[0] + box[2]]
                )
                if score is not None and score < self.obstacle_model_conf:
                    return None, None, score
            return bottom, box, score

        if self._obstacle_model is not None and predict_obstacle is not None:
            band_y1 = int(h * (1.0 - self.obstacle_band_bottom))
            band_y0 = max(0, int(band_y1 - 0.25 * h))
            bx0, bx1 = int(w * 0.30), int(w * 0.70)
            crop = frame[band_y0:band_y1, bx0:bx1]
            score = predict_obstacle(self._obstacle_model, crop)
            if score is not None and score >= 0.85:
                return band_y1 / float(h), (bx0, band_y0, bx1 - bx0, band_y1 - band_y0), score
            return None, None, score

        return None, None, None

    # ---------------- Main step ----------------
    def process(
        self,
        frame: Optional[np.ndarray],
        raw_sensors_cm: Optional[Sequence[float]],
        dt: float,
    ) -> PerceptionOutput:
        """Process one camera frame + sensor trio into control-ready signals."""
        safe_dt = max(float(dt), 1e-4)
        self._elapsed += safe_dt
        now = self._elapsed

        # Sanitize sensors
        padded = [] if raw_sensors_cm is None else list(raw_sensors_cm)[:3]
        sensors: List[float] = []
        for item in padded:
            try:
                val = float(item)
                sensors.append(val if math.isfinite(val) and val > 0.0 else 1500.0)
            except (TypeError, ValueError):
                sensors.append(1500.0)
        while len(sensors) < 3:
            sensors.append(1500.0)
        left_cm, mid_cm, right_cm = sensors

        # Side obstacle direction cue (+1 obstacle left -> steer right; -1 right -> steer left)
        side_dir = 0
        if left_cm < self.side_obstacle_cm and right_cm >= left_cm:
            side_dir = 1
        elif right_cm < self.side_obstacle_cm:
            side_dir = -1

        out = PerceptionOutput(
            lateral_error=self._last_lat_error,
            heading_error=self._last_hdg_error,
            sensors_cm=sensors,
            side_obstacle_dir=side_dir,
        )

        if not isinstance(frame, np.ndarray) or frame.size == 0 or frame.ndim < 2:
            return out
        if frame.ndim == 2:
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.shape[2] == 4:
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        elif frame.shape[2] == 3:
            frame_bgr = np.ascontiguousarray(frame)
        else:
            return out

        h, w = frame_bgr.shape[:2]

        # 1. Lane tracking (BEV Hough + Sliding Window curve waypoints)
        lat_err, hdg_err, lanes_ok, conf = self._detect_lanes_bev(frame_bgr)
        sw_waypoints, bev_debug = self._detect_lanes_sliding_window(self._bev)
        # Reject sparse, discontinuous, or contradictory window tracks.
        if (len(sw_waypoints) < 4 or sw_waypoints[0][1] > 0.3 * self.bev_horizon_m
                or abs(sw_waypoints[0][0] - lat_err) > 0.9
                or any(abs(a[0] - b[0]) > 0.9 for a, b in zip(sw_waypoints, sw_waypoints[1:]))):
            sw_waypoints = []
        out.lateral_error = lat_err
        out.heading_error = hdg_err
        out.lanes_ok = lanes_ok
        out.confidence = conf
        out.lane_waypoints_m = sw_waypoints
        out.bev_debug = bev_debug

        # 2. Traffic light
        light_state, light_d, lamp_boxes = self._detect_traffic_lights(frame_bgr)
        out.light_state = light_state
        if light_state in ("red", "yellow") and light_d >= self.light_min_d_frac * w:
            self._light_stop = True
            self._light_last_seen = now
        elif light_state == "green":
            self._light_stop = False
        elif self._light_stop and (now - self._light_last_seen) > self.light_hold_seconds:
            self._light_stop = False

        # 3. Crosswalk
        if self._detect_crosswalk(frame_bgr):
            self._cross_until = now + self.crosswalk_hold_seconds
        out.crosswalk_active = now < self._cross_until

        # 4. Signs (blue arrows work via OpenCV; red signs use optional CNN)
        cls, sign_conf, sign_box = self._detect_sign(frame_bgr, lamp_boxes)
        out.sign_class = cls
        out.sign_name = SIGN_NAMES.get(cls, "") if cls is not None else ""
        out.sign_conf = sign_conf

        if cls is not None and cls == self._seen_cls:
            self._seen_count += 1
        else:
            self._seen_cls = cls
            self._seen_count = 1 if cls is not None else 0

        if self._seen_count >= self.sign_confirm_frames and cls is not None:
            if cls in (14, 17) and now > self._ignore_stop_until:
                self._stop_until = now + self.stop_seconds
                self._ignore_stop_until = self._stop_until + self.stop_ignore_seconds
            elif cls in SPEED_LIMITS:
                self._active_speed_limit = SPEED_LIMITS[cls] * self.speed_limit_scale
            elif cls == 6:
                self._active_speed_limit = None
            elif cls in CLASS_TO_TURN and now > self._turn_cooldown and now > self._turn_until:
                if self._pending_turn is None:
                    self._pending_turn = {"cls": cls, "first": now, "last": now}
                else:
                    self._pending_turn["cls"] = cls
                    self._pending_turn["last"] = now

        # 5. Turn intent state machine
        turning = now < self._turn_until
        if self._pending_turn is not None and not turning:
            sign_visible = cls in CLASS_TO_TURN and sign_box is not None
            close_enough = sign_visible and (sign_box[3] / float(h) >= self.turn_trigger_h_frac)
            lost = (not sign_visible) and ((now - self._pending_turn["last"]) >= self.turn_lost_delay)
            if close_enough or lost:
                c = int(self._pending_turn["cls"])
                self._active_turn_intent = CLASS_TO_TURN[c]
                dur = self.straight_duration if c == 35 else self.turn_duration
                self._turn_until = now + dur
                self._turn_cooldown = self._turn_until + self.turn_cooldown_seconds
                self._pending_turn = None
                turning = True
            elif (now - self._pending_turn["first"]) > self.pending_timeout:
                self._pending_turn = None
        if not turning:
            self._active_turn_intent = None
        out.turn_intent = self._active_turn_intent

        # 6. Vision obstacle detection (YOLO barrier if loaded, else heuristic)
        if self._yolo_barrier is not None:
            vb = self._yolo_barrier.process(frame_bgr, frame_bgr.copy(), self.camera_lanes)
            vbox = None
            vscore = self._yolo_barrier.track.score
            out.obstacle_center_frac = self._yolo_barrier.track.center
        else:
            vb, vbox, vscore = self._detect_obstacle_vision(frame_bgr)
        out.obstacle_bottom_frac = vb
        out.obstacle_score = vscore
        if vbox is not None:
            out.obstacle_center_frac = (vbox[0] + vbox[2] / 2.0) / float(w)
        out.vision_obstacle_near = vb is not None and vb >= self.vis_slow_bottom
        out.vision_obstacle_stop = vb is not None and vb >= self.vis_stop_bottom

        # 7. Avoidance state machine
        avoid_state, avoid_offset, avoid_side = self._avoid.update(
            now=now,
            front_cm=mid_cm,
            front_frac=vb,
            left_cm=left_cm,
            right_cm=right_cm,
            lanes_ok=lanes_ok,
            active=self.avoid_enabled and not turning and not self._light_stop and now >= self._stop_until,
            obstacle_center=out.obstacle_center_frac,
        )
        out.avoid_state = avoid_state
        out.avoid_offset_frac = avoid_offset
        out.avoid_side = avoid_side

        # 8. Stop & speed-limit intent flags
        out.speed_limit_kmh = self._active_speed_limit
        if now < self._stop_until:
            out.stop_requested = True
            out.stop_reason = "stop_sign"
        elif self._light_stop:
            out.stop_requested = True
            out.stop_reason = f"traffic_light_{light_state or 'hold'}"
        elif out.vision_obstacle_stop:
            out.stop_requested = True
            out.stop_reason = "vision_obstacle"

        return out
