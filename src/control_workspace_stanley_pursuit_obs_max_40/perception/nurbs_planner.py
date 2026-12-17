"""Weighted Cubic NURBS local path planner for curves and intersections.

Generates a smooth C^2 rational Bezier/NURBS trajectory in vehicle-frame
meters (x = right, y = forward) from BEV lane waypoints, avoidance shift,
and intersection turn intents, then extracts lookahead `lateral_error`,
`heading_error`, and `curvature` for the 4-state LQR controller.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class NURBSPathOutput:
    """Evaluated NURBS trajectory and tracking errors for control + BEV view."""

    curve_xy: np.ndarray               # (N, 2) meters: [x_right, y_forward]
    control_points_xy: np.ndarray      # (4, 2) meters
    weights: Tuple[float, float, float, float]
    lookahead_xy: Tuple[float, float]
    lateral_error_m: float
    heading_error_rad: float
    curvature: float
    mode: str = "lane"                 # "lane", "turn_left", "turn_right"


def _cubic_bernstein(u: np.ndarray) -> np.ndarray:
    """Cubic Bernstein basis matrix B of shape (len(u), 4) (clamped NURBS)."""
    om = 1.0 - u
    return np.stack(
        [
            om ** 3,
            3.0 * u * (om ** 2),
            3.0 * (u ** 2) * om,
            u ** 3,
        ],
        axis=1,
    )


class WeightedNURBSPlanner:
    """Generates a local Weighted NURBS path in front of the vehicle."""

    def __init__(
        self,
        lookahead_min_m: float = 1.4,
        lookahead_gain: float = 0.25,
        lookahead_max_m: float = 4.5,
        bev_horizon_m: float = 7.5,
        w_p0: float = 2.0,
        w_p1: float = 1.2,
        w_p2_lane: float = 1.4,
        w_p3_lane: float = 1.0,
        w_p2_turn_apex: float = 2.4,
        turn_lateral_m: float = 3.2,
        turn_forward_m: float = 5.5,
        num_samples: int = 32,
    ) -> None:
        self.lookahead_min_m = max(0.4, float(lookahead_min_m))
        self.lookahead_gain = max(0.0, float(lookahead_gain))
        self.lookahead_max_m = max(self.lookahead_min_m, float(lookahead_max_m))
        self.bev_horizon_m = max(2.0, float(bev_horizon_m))

        self.w_p0 = max(0.1, float(w_p0))
        self.w_p1 = max(0.1, float(w_p1))
        self.w_p2_lane = max(0.1, float(w_p2_lane))
        self.w_p3_lane = max(0.1, float(w_p3_lane))
        self.w_p2_turn_apex = max(0.1, float(w_p2_turn_apex))

        self.turn_lateral_m = max(1.0, float(turn_lateral_m))
        self.turn_forward_m = max(2.0, float(turn_forward_m))
        self.num_samples = max(12, int(num_samples))

        self._u = np.linspace(0.0, 1.0, self.num_samples)
        self._basis = _cubic_bernstein(self._u)

    def _evaluate_nurbs(
        self,
        pts: np.ndarray,
        weights: Tuple[float, float, float, float],
    ) -> np.ndarray:
        """Evaluate rational cubic NURBS: C(u) = sum(w_i * P_i * B_i(u)) / sum(w_i * B_i(u))."""
        w = np.asarray(weights, dtype=float).reshape(1, 4)
        wb = self._basis * w  # (N, 4)
        denom = np.maximum(np.sum(wb, axis=1, keepdims=True), 1e-8)
        return (wb @ pts) / denom

    @staticmethod
    def _compute_curvature(curve: np.ndarray, idx: int) -> float:
        """Compute signed curvature kappa at sample index `idx`."""
        n = len(curve)
        if n < 5:
            return 0.0
        i0 = max(0, idx - 1)
        i1 = min(n - 1, idx + 1)
        if i1 - i0 < 2:
            return 0.0
        dx = np.gradient(curve[:, 0])
        dy = np.gradient(curve[:, 1])
        ddx = np.gradient(dx)
        ddy = np.gradient(dy)
        denom = (dx[idx] ** 2 + dy[idx] ** 2) ** 1.5
        if denom < 1e-6:
            return 0.0
        # Signed curvature in (x_right, y_forward) frame
        return float((dy[idx] * ddx[idx] - dx[idx] * ddy[idx]) / denom)

    def plan(
        self,
        lane_waypoints_m: Optional[List[Tuple[float, float]]],
        lateral_error_m: float,
        heading_error_rad: float,
        speed_kmh: float,
        avoid_shift_m: float = 0.0,
        turn_intent: Optional[str] = None,
        lanes_ok: bool = True,
        confidence: float = 1.0,
    ) -> NURBSPathOutput:
        """Build Weighted NURBS path and extract LQR-ready tracking errors."""
        h_m = self.bev_horizon_m
        p0 = (0.0, 0.0)

        if turn_intent in ("left", "right"):
            sign = 1.0 if turn_intent == "right" else -1.0
            mode = f"turn_{turn_intent}"
            # Smooth quarter-turn NURBS connecting vehicle heading to intersection exit lane
            p1 = (0.0, 0.38 * self.turn_forward_m)
            p2 = (sign * 0.45 * self.turn_lateral_m, 0.85 * self.turn_forward_m)
            p3 = (sign * self.turn_lateral_m, self.turn_forward_m)
            # Blend slightly toward real exit lane once Sliding Window locks on
            if lanes_ok and confidence >= 0.75:
                p3 = (
                    0.5 * p3[0] + 0.5 * (lateral_error_m - avoid_shift_m),
                    p3[1],
                )
            weights = (self.w_p0, self.w_p1, self.w_p2_turn_apex, self.w_p3_lane)
        else:
            mode = "lane"
            if lane_waypoints_m and len(lane_waypoints_m) >= 3:
                # Use near, mid, far Sliding Window lane centers shifted by avoidance
                n_wp = len(lane_waypoints_m)
                wp_near = lane_waypoints_m[0]
                wp_mid = lane_waypoints_m[n_wp // 2]
                wp_far = lane_waypoints_m[-1]
                p1 = (wp_near[0] - avoid_shift_m, max(0.6, wp_near[1]))
                p2 = (wp_mid[0] - avoid_shift_m, max(p1[1] + 0.8, wp_mid[1]))
                p3 = (wp_far[0] - avoid_shift_m, max(p2[1] + 0.8, wp_far[1]))
            else:
                # Construct smooth control polygon from scalar lateral + heading error
                lat = float(lateral_error_m) - float(avoid_shift_m)
                hdg = float(heading_error_rad)
                p1 = (lat * 0.45, 0.30 * h_m)
                p2 = (lat * 0.85 + 0.35 * h_m * math.tan(max(-0.8, min(0.8, hdg))), 0.65 * h_m)
                p3 = (lat + 0.65 * h_m * math.tan(max(-0.8, min(0.8, hdg))), h_m)

            conf_scale = max(0.4, min(1.3, float(confidence) + 0.2))
            weights = (
                self.w_p0,
                self.w_p1 * conf_scale,
                self.w_p2_lane * conf_scale,
                self.w_p3_lane,
            )

        pts = np.array([p0, p1, p2, p3], dtype=float)
        curve = self._evaluate_nurbs(pts, weights)

        # Speed-adaptive lookahead distance along the NURBS curve
        speed_ms = max(0.0, float(speed_kmh) / 3.6)
        lookahead_m = max(
            self.lookahead_min_m,
            min(self.lookahead_max_m, self.lookahead_min_m + self.lookahead_gain * speed_ms),
        )
        dists = np.hypot(curve[:, 0], curve[:, 1])
        idx = int(np.argmin(np.abs(dists - lookahead_m)))
        idx = max(2, min(len(curve) - 2, idx))

        lx, ly = float(curve[idx, 0]), float(curve[idx, 1])
        tx = float(curve[min(len(curve) - 1, idx + 1), 0] - curve[max(0, idx - 1), 0])
        ty = float(curve[min(len(curve) - 1, idx + 1), 1] - curve[max(0, idx - 1), 1])

        # Near-field lateral offset + tangent heading error
        near_idx = max(1, min(len(curve) - 1, int(0.25 * len(curve))))
        lat_err_out = float(0.6 * curve[near_idx, 0] + 0.4 * lx)
        hdg_err_out = float(math.atan2(tx, max(ty, 1e-4)))
        curvature = self._compute_curvature(curve, idx)

        return NURBSPathOutput(
            curve_xy=curve,
            control_points_xy=pts,
            weights=weights,
            lookahead_xy=(lx, ly),
            lateral_error_m=lat_err_out,
            heading_error_rad=hdg_err_out,
            curvature=curvature,
            mode=mode,
        )
