"""Dynamic car-body boundary corridor & line-touch guard (backup-camera style).

Projects the car's swept left/right wheel boundaries ahead using the current
steering angle (Red = near, Yellow = mid, Green = far) and computes a gentle
lateral push-back correction whenever either boundary approaches the yellow
center divider or white right edge line (preventing left-turn line touches).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class BoundaryGuardResult:
    """Output of one boundary corridor check."""

    correction_m: float = 0.0
    left_touch: bool = False
    right_touch: bool = False
    vis_frame: Optional[np.ndarray] = None


class BoundaryGuard:
    """Projects dynamic Red/Yellow/Green car-body boundaries & prevents line touches."""

    def __init__(
        self,
        wheelbase_m: float = 2.7,
        max_steer_rad: float = 0.55,
        car_half_width_m: float = 0.62,
        lane_width_meters: float = 3.5,
        push_gain_m: float = 0.40,
    ) -> None:
        self.wheelbase_m = max(float(wheelbase_m), 0.5)
        self.max_steer_rad = max(float(max_steer_rad), 0.05)
        self.car_half_width_m = max(float(car_half_width_m), 0.4)
        self.lane_width_meters = max(float(lane_width_meters), 2.0)
        self.push_gain_m = float(push_gain_m)
        self._smooth_corr: float = 0.0

    def _project_ground_to_cam(
        self,
        x_m: float,
        y_m: float,
        cw: int,
        ch: int,
    ) -> Tuple[int, int]:
        """Project short-range ground coordinates (0.6m..2.0m) right in front of the hood."""
        t = float(np.clip((y_m - 0.6) / 1.4, 0.0, 1.0))
        py = int((1.0 - t) * (0.98 * ch) + t * (0.48 * ch))
        px_per_m = (0.26 * cw) / (1.0 + 0.42 * (y_m - 0.6))
        px = int(0.5 * cw + x_m * px_per_m)
        return px, py

    def evaluate(
        self,
        frame: np.ndarray,
        steering_cmd: float,
        render: bool = True,
    ) -> BoundaryGuardResult:
        """Check swept car boundaries against yellow/white lane lines and render HUD."""
        if not isinstance(frame, np.ndarray) or frame.size == 0 or frame.ndim < 2:
            return BoundaryGuardResult()

        h, w = frame.shape[:2]
        if h < 20 or w < 20:
            return BoundaryGuardResult()

        cam_crop = frame[int(0.45 * h) : int(0.72 * h), :].copy()
        ch, cw = cam_crop.shape[:2]
        if ch < 12 or cw < 20:
            return BoundaryGuardResult()

        hsv = cv2.cvtColor(cam_crop, cv2.COLOR_BGR2HSV)
        yellow_mask = cv2.inRange(hsv, (20, 120, 140), (35, 255, 255))
        white_mask = cv2.inRange(hsv, (0, 0, 185), (180, 55, 255))

        # Swept curvature from steering command [-100, 100]
        delta = (float(steering_cmd) / 100.0) * self.max_steer_rad
        kappa = math.tan(delta) / self.wheelbase_m

        # 3 compact short-range zones right in front of the hood: Red, Yellow, Green
        zones = [
            (0.6, 1.05, (0, 50, 255)),     # Red (nearest hood)
            (1.05, 1.50, (0, 220, 255)),   # Yellow (mid)
            (1.50, 2.00, (40, 230, 60)),   # Green (far)
        ]

        left_hits = 0
        right_hits = 0
        left_pts_all = []
        right_pts_all = []

        for y0, y1, color in zones:
            z_left = []
            z_right = []
            for y_m in np.linspace(y0, y1, 5):
                x_center_m = 0.5 * kappa * ((y_m - 0.6) ** 2)
                xl_px, py = self._project_ground_to_cam(x_center_m - self.car_half_width_m, y_m, cw, ch)
                xr_px, _ = self._project_ground_to_cam(x_center_m + self.car_half_width_m, y_m, cw, ch)
                z_left.append((xl_px, py))
                z_right.append((xr_px, py))

                # Check boundary contact only in near/mid zones (y_m <= 1.5m)
                if y_m <= 1.50 and 0 <= py < ch:
                    x0 = max(0, xl_px - 6)
                    x1 = min(cw, xl_px + 6)
                    if x1 > x0 and np.any(yellow_mask[max(0, py - 2) : min(ch, py + 3), x0:x1] > 0):
                        left_hits += 1
                    rx0 = max(0, xr_px - 6)
                    rx1 = min(cw, xr_px + 6)
                    if rx1 > rx0 and np.any(white_mask[max(0, py - 2) : min(ch, py + 3), rx0:rx1] > 0):
                        right_hits += 1

            left_pts_all.append((z_left, color))
            right_pts_all.append((z_right, color))

        left_touch = left_hits >= 1
        right_touch = right_hits >= 1
        raw_corr = 0.0
        if left_touch and not right_touch:
            raw_corr = min(self.push_gain_m, 0.07 * left_hits)
        elif right_touch and not left_touch:
            raw_corr = -min(self.push_gain_m, 0.07 * right_hits)
        self._smooth_corr = 0.25 * raw_corr + 0.75 * self._smooth_corr
        correction_m = self._smooth_corr if abs(self._smooth_corr) > 0.01 else 0.0

        vis = None
        if render:
            for z_left, color in left_pts_all:
                pts = np.array(z_left, dtype=np.int32)
                cv2.polylines(cam_crop, [pts], False, color, 3, cv2.LINE_AA)
                cv2.line(cam_crop, z_left[-1], (z_left[-1][0] + 12, z_left[-1][1]), color, 2, cv2.LINE_AA)
            for z_right, color in right_pts_all:
                pts = np.array(z_right, dtype=np.int32)
                cv2.polylines(cam_crop, [pts], False, color, 3, cv2.LINE_AA)
                cv2.line(cam_crop, z_right[-1], (z_right[-1][0] - 12, z_right[-1][1]), color, 2, cv2.LINE_AA)

            status = "BOUNDARY CLEAR"
            s_color = (60, 235, 90)
            if left_touch and not right_touch:
                status = f"LEFT TOUCH -> PUSH RIGHT (+{correction_m:.2f}m)"
                s_color = (0, 80, 255)
            elif right_touch and not left_touch:
                status = f"RIGHT TOUCH -> PUSH LEFT ({correction_m:.2f}m)"
                s_color = (0, 180, 255)

            header = np.full((28, cw, 3), (20, 24, 34), dtype=np.uint8)
            cv2.putText(header, status, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, s_color, 1, cv2.LINE_AA)
            vis = np.vstack([header, cam_crop])

        return BoundaryGuardResult(
            correction_m=correction_m,
            left_touch=left_touch,
            right_touch=right_touch,
            vis_frame=vis,
        )
