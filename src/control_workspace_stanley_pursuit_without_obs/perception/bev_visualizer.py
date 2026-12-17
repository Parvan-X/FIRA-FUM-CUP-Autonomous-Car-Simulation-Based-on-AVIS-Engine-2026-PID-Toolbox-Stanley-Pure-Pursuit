"""Live aerial Bird's-Eye View (BEV) + Weighted NURBS trajectory visualizer."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from .nurbs_planner import NURBSPathOutput


class BEVAerialVisualizer:
    """Renders a live top-down aerial view of BEV road, Sliding Windows, and NURBS."""

    def __init__(
        self,
        width_px: int = 440,
        height_px: int = 480,
        lateral_range_m: float = 4.5,
        forward_range_m: float = 8.0,
        window_name: str = "AVIS Aerial BEV + Weighted NURBS",
    ) -> None:
        self.width_px = int(width_px)
        self.height_px = int(height_px)
        self.lateral_range_m = float(lateral_range_m)
        self.forward_range_m = float(forward_range_m)
        self.window_name = str(window_name)

    def _xy_to_px(self, x_m: float, y_m: float) -> Tuple[int, int]:
        """Map vehicle-frame (x_right_m, y_forward_m) to aerial pixel (px, py)."""
        px = int((0.5 + x_m / (2.0 * self.lateral_range_m)) * self.width_px)
        py = int((0.92 - (y_m / self.forward_range_m) * 0.80) * self.height_px)
        return (
            max(0, min(self.width_px - 1, px)),
            max(0, min(self.height_px - 1, py)),
        )

    def render(
        self,
        nurbs: NURBSPathOutput,
        bev_debug: Optional[Dict[str, Any]],
        steering_cmd: float,
        speed_kmh: float,
        target_kmh: float,
    ) -> np.ndarray:
        """Render aerial BEV image with Sliding Windows and Weighted NURBS curve."""
        import cv2

        canvas = np.full((self.height_px, self.width_px, 3), (20, 24, 36), dtype=np.uint8)

        # 1. Background warped BEV road image (aligned to forward/lateral metric window)
        if bev_debug and bev_debug.get("bev_image") is not None:
            bev_img = bev_debug["bev_image"]
            bh, bw = bev_img.shape[:2]
            horizon_m = float(bev_debug.get("bev_horizon_m", 7.5))
            mpp = float(bev_debug.get("meters_per_px", 3.5 / max(bw, 1)))
            road_w_m = bw * mpp
            x0, y0 = self._xy_to_px(-0.5 * road_w_m, horizon_m)
            x1, y1 = self._xy_to_px(0.5 * road_w_m, 0.0)
            if x1 > x0 + 10 and y1 > y0 + 10:
                resized = cv2.resize(bev_img, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
                darkened = (resized.astype(np.float32) * 0.65).astype(np.uint8)
                canvas[y0:y1, x0:x1] = darkened

                # Draw Sliding Window boxes & lane dots mapped to aerial canvas
                sx = (x1 - x0) / max(bw, 1)
                sy = (y1 - y0) / max(bh, 1)
                for lx, ly, rx, ry, side in bev_debug.get("sw_boxes", []):
                    col = (255, 190, 40) if side == "L" else (40, 200, 255)
                    cv2.rectangle(
                        canvas,
                        (int(x0 + lx * sx), int(y0 + ly * sy)),
                        (int(x0 + rx * sx), int(y0 + ry * sy)),
                        col,
                        1,
                    )
                for px, py in bev_debug.get("left_pts", []):
                    cv2.circle(canvas, (int(x0 + px * sx), int(y0 + py * sy)), 3, (255, 210, 60), -1)
                for px, py in bev_debug.get("right_pts", []):
                    cv2.circle(canvas, (int(x0 + px * sx), int(y0 + py * sy)), 3, (60, 220, 255), -1)

        # 2. Metric grid lines (1m forward & lateral)
        for xm in range(-4, 5):
            p_top = self._xy_to_px(float(xm), self.forward_range_m)
            p_bot = self._xy_to_px(float(xm), 0.0)
            col = (55, 70, 95) if xm == 0 else (35, 42, 60)
            cv2.line(canvas, p_top, p_bot, col, 1)
        for ym in range(0, int(self.forward_range_m) + 1):
            p_l = self._xy_to_px(-self.lateral_range_m, float(ym))
            p_r = self._xy_to_px(self.lateral_range_m, float(ym))
            cv2.line(canvas, p_l, p_r, (35, 42, 60), 1)

        # 3. Control polygon (P0..P3)
        c_px = [self._xy_to_px(float(x), float(y)) for x, y in nurbs.control_points_xy]
        for i in range(len(c_px) - 1):
            cv2.line(canvas, c_px[i], c_px[i + 1], (100, 180, 255), 1, cv2.LINE_AA)
        for i, pt in enumerate(c_px):
            cv2.circle(canvas, pt, 5, (0, 210, 255), -1)
            cv2.putText(
                canvas,
                f"P{i}({nurbs.weights[i]:.1f})",
                (pt[0] + 6, pt[1] - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (190, 230, 255),
                1,
            )

        # 4. Weighted NURBS curve in front of vehicle
        curve_px = np.array(
            [self._xy_to_px(float(x), float(y)) for x, y in nurbs.curve_xy],
            dtype=np.int32,
        )
        if len(curve_px) >= 2:
            cv2.polylines(canvas, [curve_px], False, (50, 255, 130), 3, cv2.LINE_AA)

        # 5. Lookahead point & vehicle footprint
        la_px = self._xy_to_px(*nurbs.lookahead_xy)
        cv2.circle(canvas, la_px, 7, (60, 80, 255), 2)
        cv2.circle(canvas, la_px, 3, (255, 255, 255), -1)

        vx0, vy0 = self._xy_to_px(-0.85, 0.3)
        vx1, vy1 = self._xy_to_px(0.85, -0.5)
        cv2.rectangle(canvas, (vx0, vy0), (vx1, vy1), (230, 230, 255), 2)
        cv2.arrowedLine(
            canvas,
            self._xy_to_px(0.0, 0.0),
            self._xy_to_px(0.0, 1.0),
            (50, 255, 255),
            2,
            tipLength=0.25,
        )

        # 6. Top HUD
        cv2.rectangle(canvas, (0, 0), (self.width_px, 46), (14, 18, 30), -1)
        cv2.putText(
            canvas,
            f"Mode:{nurbs.mode}  Lat:{nurbs.lateral_error_m:+.2f}m  Hdg:{nurbs.heading_error_rad:+.2f}rad",
            (8, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (235, 255, 50),
            1,
        )
        cv2.putText(
            canvas,
            f"Kappa:{nurbs.curvature:+.3f}/m  Steer:{steering_cmd:+.1f}%  Spd:{speed_kmh:.1f}/{target_kmh:.1f}",
            (8, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (120, 220, 255),
            1,
        )
        return canvas

    def show(
        self,
        nurbs: NURBSPathOutput,
        bev_debug: Optional[Dict[str, Any]],
        steering_cmd: float,
        speed_kmh: float,
        target_kmh: float,
    ) -> None:
        import cv2

        img = self.render(nurbs, bev_debug, steering_cmd, speed_kmh, target_kmh)
        cv2.imshow(self.window_name, img)
        cv2.waitKey(1)
