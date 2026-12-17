"""Modular lane perception returning lateral_error and heading_error.

Supports two modes:
    - 'opencv': Extracts lane markings from a BGR camera frame using grayscale
      thresholding, Canny edge detection, region-of-interest masking, and
      Hough line fitting.
    - 'mock': Generates deterministic synthetic reference errors (e.g. sine wave
      or constant offset) so control algorithms can be tuned and verified
      independently of the simulator camera feed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

BEV_SRC_FRAC = ((0.29, 0.45), (0.71, 0.45), (0.90, 0.74), (0.10, 0.74))


@dataclass
class LaneDetectionResult:
    """Output of a single lane perception step."""

    lateral_error: float  # Meters (or normalized in [-1, 1] when meter_per_pixel is None)
    heading_error: float  # Radians (positive = lane heading points right of vehicle)
    confidence: float     # [0.0, 1.0]
    mode: str             # 'opencv' or 'mock'
    waypoints_m: List[Tuple[float, float]] = field(default_factory=list)
    curvature: float = 0.0


class LaneDetector:
    """Lane detector with OpenCV pipeline and mock/reference generator."""

    def __init__(
        self,
        mode: str = "opencv",
        lane_width_meters: float = 3.5,
        canny_low: int = 50,
        canny_high: int = 150,
        roi_top_ratio: float = 0.55,
        mock_lateral_amp: float = 0.4,
        mock_freq_hz: float = 0.15,
        target_lane: str = "right",
    ) -> None:
        if mode not in ("opencv", "pandas_race", "mock"):
            raise ValueError(f"Unsupported LaneDetector mode: {mode!r}. Use 'opencv', 'pandas_race', or 'mock'.")
        self.mode = mode
        self.lane_width_meters = float(lane_width_meters)
        self.canny_low = int(canny_low)
        self.canny_high = int(canny_high)
        self.roi_top_ratio = float(roi_top_ratio)
        self.mock_lateral_amp = float(mock_lateral_amp)
        self.mock_freq_hz = float(mock_freq_hz)
        self.target_lane = str(target_lane).lower().strip()

        self._elapsed: float = 0.0
        self._last_active_cx_norm: Optional[float] = None
        self._prev_target_px: Optional[Tuple[float, float]] = None
        self._ema_lane_width_px: Optional[float] = None
        self._ema_yellow_cam_x: Optional[float] = None
        self.last_debug_masks: dict[str, np.ndarray] = {}
        self._last_result = LaneDetectionResult(
            lateral_error=0.0,
            heading_error=0.0,
            confidence=0.0,
            mode=mode,
        )

    def detect(
        self,
        frame: Optional[np.ndarray] = None,
        dt: float = 0.0,
        speed_kmh: float = 18.0,
    ) -> LaneDetectionResult:
        """Compute lane lateral and heading error from a camera frame or mock source."""
        self._elapsed += max(0.0, float(dt))

        if self.mode == "mock" or frame is None:
            return self._detect_mock()
        if self.mode == "pandas_race":
            return self._detect_pandas_race(frame)

        return self._detect_opencv(frame, speed_kmh=speed_kmh)

    def _detect_mock(self) -> LaneDetectionResult:
        """Synthetic reference trajectory for isolated controller testing."""
        omega = 2.0 * math.pi * self.mock_freq_hz
        lateral_error = self.mock_lateral_amp * math.sin(omega * self._elapsed)
        # Small correlated heading error (radians)
        heading_error = 0.15 * self.mock_lateral_amp * math.cos(omega * self._elapsed)
        result = LaneDetectionResult(
            lateral_error=lateral_error,
            heading_error=heading_error,
            confidence=1.0,
            mode="mock",
        )
        self._last_result = result
        return result

    def _detect_pandas_race(self, frame: np.ndarray) -> LaneDetectionResult:
        """Pandas-Team FIRA RACE method: asphalt-lane contour + yellow divider in HSV strip."""
        if not isinstance(frame, np.ndarray) or frame.size == 0 or frame.ndim < 2:
            return self._last_result

        h, w = frame.shape[:2]
        if h < 16 or w < 16:
            return self._last_result

        y0 = int(0.40 * h)
        y1 = int(0.61 * h)
        strip = frame[y0:y1, :]
        sh, sw = strip.shape[:2]
        if sh < 8 or sw < 16:
            return self._last_result

        hsv_strip = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        hsv_strip = cv2.medianBlur(hsv_strip, 7)

        # Exact Pandas-Team RACE HSV masks (no neural model used by Panda for lanes)
        road_mask = cv2.inRange(hsv_strip, np.array([110, 10, 25]), np.array([120, 50, 60]))
        road_mask = cv2.medianBlur(road_mask, 17)
        close_kernel = np.ones((7, 7), np.uint8)
        road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, close_kernel)
        yellow_mask = cv2.inRange(hsv_strip, np.array([28, 115, 154]), np.array([31, 180, 255]))

        contours, _ = cv2.findContours(road_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = [c for c in contours if cv2.contourArea(c) > 0.05 * (sh * sw)]
        if not contours:
            self.last_debug_masks = {
                "road_mask": road_mask,
                "active_lane": np.zeros((sh, sw), dtype=np.uint8),
            }
            return LaneDetectionResult(
                lateral_error=self._last_result.lateral_error * 0.9,
                heading_error=self._last_result.heading_error * 0.9,
                confidence=0.0,
                mode="pandas_race",
                waypoints_m=[],
            )

        sorted_lanes = sorted(contours, key=cv2.contourArea, reverse=True)[:3]

        mid = sw * 0.5

        def _bottom_cx(contour: np.ndarray) -> float:
            tmp = np.zeros((sh, sw), dtype=np.uint8)
            cv2.drawContours(tmp, [contour], -1, 255, -1)
            bot_xs = np.where(tmp[int(sh * 0.55) :, :] > 0)[1]
            if len(bot_xs) >= 10:
                return float(np.mean(bot_xs))
            m = cv2.moments(contour)
            return (m["m10"] / m["m00"]) if m["m00"] > 0 else mid

        def _row_cx(contour: np.ndarray, y_frac: float = 0.65) -> float:
            tmp = np.zeros((sh, sw), dtype=np.uint8)
            cv2.drawContours(tmp, [contour], -1, 255, -1)
            ys_xs = np.where(tmp[int(sh * 0.4) :, :] > 0)
            if len(ys_xs[1]) >= 10:
                return float(np.mean(ys_xs[1]))
            return _bottom_cx(contour)

        # Locate yellow center divider in the lower half of the strip
        yx = np.where(yellow_mask[int(sh * 0.4) :, :] > 0)[1]
        yellow_cx: Optional[float] = float(np.median(yx)) if len(yx) >= 15 else None

        cand_info = [(c, _row_cx(c)) for c in sorted_lanes]
        best_contour, best_cx = cand_info[0]

        if self.target_lane == "right" and yellow_cx is not None:
            right_of_yellow = [(c, cx) for (c, cx) in cand_info if cx > yellow_cx + 4.0]
            if right_of_yellow:
                # Closest contour immediately to the right of the yellow center line
                # (avoids jumping onto the outer black shoulder beyond the white edge line)
                best_contour, best_cx = min(right_of_yellow, key=lambda item: item[1] - yellow_cx)
        elif self.target_lane == "left" and yellow_cx is not None:
            left_of_yellow = [(c, cx) for (c, cx) in cand_info if cx < yellow_cx - 4.0]
            if left_of_yellow:
                best_contour, best_cx = min(left_of_yellow, key=lambda item: yellow_cx - item[1])
        elif len(cand_info) >= 2 and self._last_active_cx_norm is not None:
            prev_cx = self._last_active_cx_norm * sw
            best_contour, best_cx = min(cand_info, key=lambda item: abs(item[1] - prev_cx))

        # Guard against single-frame noise jumps across lanes
        if len(cand_info) >= 2 and self._last_active_cx_norm is not None:
            prev_cx = self._last_active_cx_norm * sw
            if abs(best_cx - prev_cx) > 0.25 * sw:
                near_c, near_cx = min(cand_info, key=lambda item: abs(item[1] - prev_cx))
                if abs(near_cx - prev_cx) < 0.12 * sw:
                    best_contour, best_cx = near_c, near_cx

        self._last_active_cx_norm = best_cx / max(float(sw), 1.0)

        active_mask = np.zeros((sh, sw), dtype=np.uint8)
        cv2.drawContours(active_mask, [best_contour], -1, 255, -1)
        self.last_debug_masks = {
            "road_mask": road_mask,
            "active_lane": active_mask,
            "yellow_mask": yellow_mask,
        }

        # Measure contour centroid across 4 vertical bands (bottom -> top) with per-band perspective scale
        n_bands = 4
        band_h = max(2, sh // n_bands)
        bev_horizon_m = 7.5
        waypoints_m: List[Tuple[float, float]] = []

        for b in range(n_bands):
            by1 = sh - b * band_h
            by0 = max(0, by1 - band_h)
            xs = np.where(active_mask[by0:by1, :] > 0)[1]
            if len(xs) < 10:
                continue
            p02 = float(np.percentile(xs, 2))
            p98 = float(np.percentile(xs, 98))
            cx_px = 0.5 * (p02 + p98)
            band_width_px = max(p98 - p02, 0.10 * sw)
            band_mpp = self.lane_width_meters / band_width_px
            y_mid = 0.5 * (by0 + by1)
            x_m = float(np.clip((cx_px - mid) * band_mpp, -self.lane_width_meters, self.lane_width_meters))
            y_m = float(((sh - y_mid) / max(sh, 1)) * bev_horizon_m)
            waypoints_m.append((x_m, y_m))

        if not waypoints_m:
            return LaneDetectionResult(
                lateral_error=self._last_result.lateral_error * 0.9,
                heading_error=self._last_result.heading_error * 0.9,
                confidence=0.0,
                mode="pandas_race",
                waypoints_m=[],
            )

        lat_err_m = float(waypoints_m[0][0])
        if len(waypoints_m) >= 2:
            dx = waypoints_m[-1][0] - waypoints_m[0][0]
            dy = max(waypoints_m[-1][1] - waypoints_m[0][1], 0.5)
            hdg_err_rad = float(math.atan2(dx, dy))
        else:
            hdg_err_rad = 0.0

        result = LaneDetectionResult(
            lateral_error=lat_err_m,
            heading_error=hdg_err_rad,
            confidence=1.0 if len(waypoints_m) >= 3 else 0.7,
            mode="pandas_race",
            waypoints_m=waypoints_m,
        )
        self._last_result = result
        return result

    def _detect_opencv(self, frame: np.ndarray, speed_kmh: float = 18.0) -> LaneDetectionResult:
        """Extract curved lane center waypoints & errors via BEV Yellow+White Sliding Window."""
        if not isinstance(frame, np.ndarray) or frame.size == 0 or frame.ndim < 2:
            return self._last_result

        h, w = frame.shape[:2]
        if h < 16 or w < 16:
            return self._last_result

        bw = max(32, int(0.45 * w))
        bh = max(32, int(0.45 * h))
        src = np.float32([(fx * w, fy * h) for fx, fy in BEV_SRC_FRAC])
        dst = np.float32([(0, 0), (bw - 1, 0), (bw - 1, bh - 1), (0, bh - 1)])
        mat = cv2.getPerspectiveTransform(src, dst)
        bev = cv2.warpPerspective(frame, mat, (bw, bh), flags=cv2.INTER_LINEAR)

        if bev.ndim == 2:
            bev = cv2.cvtColor(bev, cv2.COLOR_GRAY2BGR)
        elif bev.shape[2] == 4:
            bev = cv2.cvtColor(bev, cv2.COLOR_BGRA2BGR)

        hsv = cv2.cvtColor(bev, cv2.COLOR_BGR2HSV)
        yellow_mask = cv2.inRange(hsv, (15, 70, 105), (38, 255, 255))
        white_mask = cv2.inRange(hsv, (0, 0, 185), (180, 55, 255))
        binary = cv2.bitwise_or(yellow_mask, white_mask)
        self.last_debug_masks = {
            "road_mask": binary,
            "active_lane": yellow_mask,
        }

        # Sliding Window on bottom-to-top BEV
        n_windows = 8
        bev_horizon_m = 7.5
        mid = bw // 2
        hist = np.sum(binary[bh // 2 :, :] > 0, axis=0)
        if self.target_lane == "right":
            y_hist = np.sum(yellow_mask[bh // 2 :, :] > 0, axis=0)
            w_hist = np.sum(white_mask[bh // 2 :, :] > 0, axis=0)
            if np.max(y_hist) > 2:
                left_peak = int(np.argmax(y_hist))
            elif np.max(hist[:mid]) > 2:
                left_peak = int(np.argmax(hist[:mid]))
            else:
                left_peak = int(bw * 0.25)
            r_start = min(bw - 2, max(mid, left_peak + int(0.15 * bw)))
            if np.max(w_hist[r_start:]) > 2:
                right_peak = int(np.argmax(w_hist[r_start:]) + r_start)
            elif np.max(hist[r_start:]) > 2:
                right_peak = int(np.argmax(hist[r_start:]) + r_start)
            else:
                right_peak = int(bw * 0.80)
        elif self.target_lane == "left":
            y_hist = np.sum(yellow_mask[bh // 2 :, :] > 0, axis=0)
            w_hist = np.sum(white_mask[bh // 2 :, :] > 0, axis=0)
            if np.max(y_hist) > 2:
                right_peak = int(np.argmax(y_hist))
            elif np.max(hist[mid:]) > 2:
                right_peak = int(np.argmax(hist[mid:]) + mid)
            else:
                right_peak = int(bw * 0.75)
            l_end = max(2, min(mid, right_peak - int(0.15 * bw)))
            if np.max(w_hist[:l_end]) > 2:
                left_peak = int(np.argmax(w_hist[:l_end]))
            elif np.max(hist[:l_end]) > 2:
                left_peak = int(np.argmax(hist[:l_end]))
            else:
                left_peak = int(bw * 0.20)
        else:
            left_peak = int(np.argmax(hist[:mid])) if np.max(hist[:mid]) > 2 else int(bw * 0.20)
            right_peak = int(np.argmax(hist[mid:]) + mid) if np.max(hist[mid:]) > 2 else int(bw * 0.80)

        win_h = max(4, bh // n_windows)
        margin = max(12, int(0.16 * bw))
        minpix = 10
        if self.target_lane == "right":
            l_nz_y, l_nz_x = np.nonzero(yellow_mask)
            r_nz_y, r_nz_x = np.nonzero(white_mask)
        elif self.target_lane == "left":
            l_nz_y, l_nz_x = np.nonzero(white_mask)
            r_nz_y, r_nz_x = np.nonzero(yellow_mask)
        else:
            l_nz_y, l_nz_x = np.nonzero(binary)
            r_nz_y, r_nz_x = l_nz_y, l_nz_x

        left_cur, right_cur = left_peak, right_peak
        nominal_width_px = max(float(right_peak - left_peak), 0.45 * bw)
        meters_per_px = self.lane_width_meters / nominal_width_px

        waypoints_m: List[Tuple[float, float]] = []
        center_pts_px: List[Tuple[float, float]] = []
        both_count = 0
        any_count = 0

        for win in range(n_windows):
            y_low = bh - (win + 1) * win_h
            y_high = bh - win * win_h
            y_mid = (y_low + y_high) // 2

            lx_low, lx_high = max(0, left_cur - margin), min(bw, left_cur + margin)
            rx_low, rx_high = max(0, right_cur - margin), min(bw, right_cur + margin)

            l_inds = np.where((l_nz_y >= y_low) & (l_nz_y < y_high) & (l_nz_x >= lx_low) & (l_nz_x < lx_high))[0]
            r_inds = np.where((r_nz_y >= y_low) & (r_nz_y < y_high) & (r_nz_x >= rx_low) & (r_nz_x < rx_high))[0]

            has_l = len(l_inds) >= minpix
            has_r = len(r_inds) >= minpix
            if has_l:
                left_cur = int(np.mean(l_nz_x[l_inds]))
            if has_r:
                right_cur = int(np.mean(r_nz_x[r_inds]))

            active_width_px = self._ema_lane_width_px if self._ema_lane_width_px is not None else nominal_width_px
            if has_l and has_r and (right_cur - left_cur) > 0.25 * bw:
                w_px = float(right_cur - left_cur)
                self._ema_lane_width_px = w_px if self._ema_lane_width_px is None else (0.2 * w_px + 0.8 * self._ema_lane_width_px)
                active_width_px = self._ema_lane_width_px
                cx_px = 0.5 * (left_cur + right_cur)
                meters_per_px = self.lane_width_meters / w_px
                both_count += 1
            elif has_l:
                cx_px = float(left_cur) + 0.5 * active_width_px
            elif has_r:
                cx_px = float(right_cur) - 0.5 * active_width_px
            else:
                continue

            if self.target_lane == "right" and has_l:
                cx_px = max(cx_px, float(left_cur) + 0.42 * active_width_px)
            elif self.target_lane == "left" and has_r:
                cx_px = min(cx_px, float(right_cur) - 0.42 * active_width_px)

            any_count += 1
            center_pts_px.append((float(cx_px), float(y_mid)))
            x_m = float(np.clip((cx_px - mid) * meters_per_px, -self.lane_width_meters, self.lane_width_meters))
            y_m = float(((bh - y_mid) / max(bh, 1)) * bev_horizon_m)
            waypoints_m.append((x_m, y_m))

        if any_count == 0:
            return LaneDetectionResult(
                lateral_error=self._last_result.lateral_error * 0.9,
                heading_error=self._last_result.heading_error * 0.9,
                confidence=0.0,
                mode="opencv",
                waypoints_m=[],
            )

        # Fit smooth centerline + Pure-Pursuit lookahead target dot
        py_arr = np.array([p[1] for p in center_pts_px], dtype=float)
        px_arr = np.array([p[0] for p in center_pts_px], dtype=float)
        if len(center_pts_px) >= 4:
            poly_px = np.poly1d(np.polyfit(py_arr, px_arr, 2))
        elif len(center_pts_px) >= 2:
            poly_px = np.poly1d(np.polyfit(py_arr, px_arr, 1))
        else:
            poly_px = np.poly1d([float(px_arr[0])])

        look_frac = float(np.clip(0.58 - 0.008 * max(0.0, float(speed_kmh) - 15.0), 0.22, 0.58))
        ty_px = float(np.clip(look_frac * bh, py_arr.min(), py_arr.max()))
        raw_tx_px = float(np.clip(poly_px(ty_px), 0.0, float(bw - 1)))
        if self._prev_target_px is not None:
            tx_px = 0.45 * raw_tx_px + 0.55 * self._prev_target_px[0]
            ty_px = 0.45 * ty_px + 0.55 * self._prev_target_px[1]
        else:
            tx_px = raw_tx_px
        self._prev_target_px = (tx_px, ty_px)

        # Clean BEV centerline + moving lookahead target dot (Active Lane Mask)
        center_vis = np.zeros((bh, bw, 3), dtype=np.uint8)
        center_vis[yellow_mask > 0] = (0, 210, 255)
        center_vis[white_mask > 0] = (235, 235, 235)
        y_samples = np.linspace(float(py_arr.min()), float(py_arr.max()), 16)
        curve_pts = np.array(
            [[int(np.clip(poly_px(ys), 0, bw - 1)), int(ys)] for ys in y_samples],
            dtype=np.int32,
        )
        if len(curve_pts) >= 2:
            cv2.polylines(center_vis, [curve_pts], False, (0, 255, 110), 2, cv2.LINE_AA)
        cv2.line(center_vis, (int(mid), bh - 1), (int(tx_px), int(ty_px)), (255, 220, 60), 1, cv2.LINE_AA)
        cv2.circle(center_vis, (int(tx_px), int(ty_px)), 5, (0, 50, 255), -1, cv2.LINE_AA)
        self.last_debug_masks["active_lane"] = center_vis

        # Separate front-camera perspective Yellow Tracker view + active clearance sync
        cam_crop = frame[int(0.25 * h) : int(0.68 * h), :].copy()
        ch, cw = cam_crop.shape[:2]
        yellow_corr_m = 0.0
        yellow_seen = False
        if ch > 8 and cw > 16:
            cam_hsv = cv2.cvtColor(cam_crop, cv2.COLOR_BGR2HSV)
            cam_ymask = cv2.inRange(cam_hsv, (20, 120, 140), (35, 255, 255))
            look_y = int(0.68 * ch)
            band = cam_ymask[max(0, look_y - 6) : min(ch, look_y + 6), : int(0.75 * cw)]
            y_xs = np.where(band > 0)[1]
            target_cam_x = int(0.35 * cw)
            if len(y_xs) >= 3:
                raw_yx = float(np.median(y_xs))
                self._ema_yellow_cam_x = raw_yx if self._ema_yellow_cam_x is None else (0.30 * raw_yx + 0.70 * self._ema_yellow_cam_x)
                yellow_cam_x = int(round(self._ema_yellow_cam_x))
                yellow_seen = True
                yellow_corr_m = float(
                    np.clip(((self._ema_yellow_cam_x - target_cam_x) / float(cw)) * self.lane_width_meters, -0.8, 0.8)
                )
            else:
                yellow_cam_x = int(round(self._ema_yellow_cam_x)) if self._ema_yellow_cam_x is not None else target_cam_x
            cv2.line(cam_crop, (target_cam_x, 0), (target_cam_x, ch - 1), (255, 255, 0), 2, cv2.LINE_AA)
            cv2.circle(cam_crop, (yellow_cam_x, look_y), 5, (0, 40, 255), -1, cv2.LINE_AA)
            self.last_debug_masks["yellow_tracker"] = cam_crop
            self.last_debug_masks["yellow_tracker_meta"] = np.array([target_cam_x, yellow_cam_x], dtype=np.int32)

        tx_m = float(np.clip((tx_px - mid) * meters_per_px, -self.lane_width_meters, self.lane_width_meters))
        ty_m = float(((bh - ty_px) / max(bh, 1)) * bev_horizon_m)
        near_x_m = float(waypoints_m[0][0])
        far_x_m = float(np.clip((poly_px(float(py_arr.min())) - mid) * meters_per_px, -self.lane_width_meters, self.lane_width_meters))
        dy_span = max(float((py_arr.max() - py_arr.min()) / max(bh, 1)) * bev_horizon_m, 0.8)
        tangent_hdg = math.atan2(far_x_m - near_x_m, dy_span)
        pursuit_hdg = math.atan2(tx_m, max(ty_m, 0.8))
        curve_blend = min(1.0, abs(far_x_m - near_x_m) / 0.60)
        if self.target_lane == "right" and yellow_seen and both_count < 2:
            raw_lat = float(0.80 * near_x_m + 0.20 * yellow_corr_m)
        else:
            raw_lat = near_x_m
        raw_hdg = float((1.0 - curve_blend) * tangent_hdg + curve_blend * pursuit_hdg)
        lat_err_m = raw_lat
        hdg_err_rad = raw_hdg

        curvature = 0.0
        if len(waypoints_m) >= 5 and both_count >= 3:
            wy = np.array([p[1] for p in waypoints_m], dtype=float)
            wx = np.array([p[0] for p in waypoints_m], dtype=float)
            a, b, _ = np.polyfit(wy, wx, 2)
            y_look = float(min(max(wy[0], 1.5), wy[-1]))
            slope = 2.0 * a * y_look + b
            curvature = float(np.clip((2.0 * a) / ((1.0 + slope * slope) ** 1.5), -0.15, 0.15))

        confidence = 1.0 if both_count >= 2 else 0.65
        result = LaneDetectionResult(
            lateral_error=lat_err_m,
            heading_error=hdg_err_rad,
            confidence=confidence,
            mode="opencv",
            waypoints_m=waypoints_m,
            curvature=curvature,
        )
        self._last_result = result
        return result

    def _detect_pandas_race(self, frame: np.ndarray) -> LaneDetectionResult:
        """Pandas-Team FIRA RACE method: asphalt-lane contour + yellow divider in HSV strip."""
        if not isinstance(frame, np.ndarray) or frame.size == 0 or frame.ndim < 2:
            return self._last_result

        h, w = frame.shape[:2]
        if h < 16 or w < 16:
            return self._last_result

        y0 = int(0.40 * h)
        y1 = int(0.61 * h)
        strip = frame[y0:y1, :]
        sh, sw = strip.shape[:2]
        if sh < 8 or sw < 16:
            return self._last_result

        hsv_strip = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        hsv_strip = cv2.medianBlur(hsv_strip, 7)

        # Exact Pandas-Team RACE HSV masks (no neural model used by Panda for lanes)
        road_mask = cv2.inRange(hsv_strip, np.array([110, 10, 25]), np.array([120, 50, 60]))
        road_mask = cv2.medianBlur(road_mask, 17)
        close_kernel = np.ones((7, 7), np.uint8)
        road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, close_kernel)
        yellow_mask = cv2.inRange(hsv_strip, np.array([28, 115, 154]), np.array([31, 180, 255]))

        contours, _ = cv2.findContours(road_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = [c for c in contours if cv2.contourArea(c) > 0.05 * (sh * sw)]
        if not contours:
            self.last_debug_masks = {
                "road_mask": road_mask,
                "active_lane": np.zeros((sh, sw), dtype=np.uint8),
            }
            return LaneDetectionResult(
                lateral_error=self._last_result.lateral_error * 0.9,
                heading_error=self._last_result.heading_error * 0.9,
                confidence=0.0,
                mode="pandas_race",
                waypoints_m=[],
            )

        sorted_lanes = sorted(contours, key=cv2.contourArea, reverse=True)[:3]

        mid = sw * 0.5

        def _bottom_cx(contour: np.ndarray) -> float:
            tmp = np.zeros((sh, sw), dtype=np.uint8)
            cv2.drawContours(tmp, [contour], -1, 255, -1)
            bot_xs = np.where(tmp[int(sh * 0.55) :, :] > 0)[1]
            if len(bot_xs) >= 10:
                return float(np.mean(bot_xs))
            m = cv2.moments(contour)
            return (m["m10"] / m["m00"]) if m["m00"] > 0 else mid

        def _row_cx(contour: np.ndarray, y_frac: float = 0.65) -> float:
            tmp = np.zeros((sh, sw), dtype=np.uint8)
            cv2.drawContours(tmp, [contour], -1, 255, -1)
            ys_xs = np.where(tmp[int(sh * 0.4) :, :] > 0)
            if len(ys_xs[1]) >= 10:
                return float(np.mean(ys_xs[1]))
            return _bottom_cx(contour)

        # Locate yellow center divider in the lower half of the strip
        yx = np.where(yellow_mask[int(sh * 0.4) :, :] > 0)[1]
        yellow_cx: Optional[float] = float(np.median(yx)) if len(yx) >= 15 else None

        cand_info = [(c, _row_cx(c)) for c in sorted_lanes]
        best_contour, best_cx = cand_info[0]

        if self.target_lane == "right" and yellow_cx is not None:
            right_of_yellow = [(c, cx) for (c, cx) in cand_info if cx > yellow_cx + 4.0]
            if right_of_yellow:
                # Closest contour immediately to the right of the yellow center line
                # (avoids jumping onto the outer black shoulder beyond the white edge line)
                best_contour, best_cx = min(right_of_yellow, key=lambda item: item[1] - yellow_cx)
        elif self.target_lane == "left" and yellow_cx is not None:
            left_of_yellow = [(c, cx) for (c, cx) in cand_info if cx < yellow_cx - 4.0]
            if left_of_yellow:
                best_contour, best_cx = min(left_of_yellow, key=lambda item: yellow_cx - item[1])
        elif len(cand_info) >= 2 and self._last_active_cx_norm is not None:
            prev_cx = self._last_active_cx_norm * sw
            best_contour, best_cx = min(cand_info, key=lambda item: abs(item[1] - prev_cx))

        # Guard against single-frame noise jumps across lanes
        if len(cand_info) >= 2 and self._last_active_cx_norm is not None:
            prev_cx = self._last_active_cx_norm * sw
            if abs(best_cx - prev_cx) > 0.25 * sw:
                near_c, near_cx = min(cand_info, key=lambda item: abs(item[1] - prev_cx))
                if abs(near_cx - prev_cx) < 0.12 * sw:
                    best_contour, best_cx = near_c, near_cx

        self._last_active_cx_norm = best_cx / max(float(sw), 1.0)

        active_mask = np.zeros((sh, sw), dtype=np.uint8)
        cv2.drawContours(active_mask, [best_contour], -1, 255, -1)
        self.last_debug_masks = {
            "road_mask": road_mask,
            "active_lane": active_mask,
            "yellow_mask": yellow_mask,
        }

        # Measure contour centroid across 4 vertical bands (bottom -> top) with per-band perspective scale
        n_bands = 4
        band_h = max(2, sh // n_bands)
        bev_horizon_m = 7.5
        waypoints_m: List[Tuple[float, float]] = []

        for b in range(n_bands):
            by1 = sh - b * band_h
            by0 = max(0, by1 - band_h)
            xs = np.where(active_mask[by0:by1, :] > 0)[1]
            if len(xs) < 10:
                continue
            p02 = float(np.percentile(xs, 2))
            p98 = float(np.percentile(xs, 98))
            cx_px = 0.5 * (p02 + p98)
            band_width_px = max(p98 - p02, 0.10 * sw)
            band_mpp = self.lane_width_meters / band_width_px
            y_mid = 0.5 * (by0 + by1)
            x_m = float(np.clip((cx_px - mid) * band_mpp, -self.lane_width_meters, self.lane_width_meters))
            y_m = float(((sh - y_mid) / max(sh, 1)) * bev_horizon_m)
            waypoints_m.append((x_m, y_m))

        if not waypoints_m:
            return LaneDetectionResult(
                lateral_error=self._last_result.lateral_error * 0.9,
                heading_error=self._last_result.heading_error * 0.9,
                confidence=0.0,
                mode="pandas_race",
                waypoints_m=[],
            )

        lat_err_m = float(waypoints_m[0][0])
        if len(waypoints_m) >= 2:
            dx = waypoints_m[-1][0] - waypoints_m[0][0]
            dy = max(waypoints_m[-1][1] - waypoints_m[0][1], 0.5)
            hdg_err_rad = float(math.atan2(dx, dy))
        else:
            hdg_err_rad = 0.0

        result = LaneDetectionResult(
            lateral_error=lat_err_m,
            heading_error=hdg_err_rad,
            confidence=1.0 if len(waypoints_m) >= 3 else 0.7,
            mode="pandas_race",
            waypoints_m=waypoints_m,
        )
        self._last_result = result
        return result
