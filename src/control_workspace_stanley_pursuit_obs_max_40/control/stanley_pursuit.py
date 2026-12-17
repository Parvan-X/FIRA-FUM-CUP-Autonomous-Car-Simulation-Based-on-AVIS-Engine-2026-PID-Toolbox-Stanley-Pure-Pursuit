"""Clean geometric Stanley + Pure Pursuit lateral controller for AVIS Engine.

Replaces model-dependent LQR with a derivative-free geometric hybrid:
    - Pure Pursuit lookahead term: delta_pp = atan(2 * L * sin(e2) / L_d(v))
    - Stanley cross-track term:   delta_st = atan(k_e * e1 / (v + v_soft))

Naturally speed-scheduled by v + v_soft without tire stiffness (Cf/Cr) or
noisy state derivatives (e1_dot/e2_dot).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from api.config import clamp_steering
from .filters import PT1Filter

KMH_TO_MS: float = 1.0 / 3.6


@dataclass(frozen=True)
class LateralTerms:
    """Per-step lateral contribution breakdown for telemetry & toolbox."""

    k_lat_term: float = 0.0
    k_hdg_term: float = 0.0
    k_lat_gain: float = 0.0
    k_hdg_gain: float = 0.0
    steering_sum: float = 0.0


class StanleyPursuitController:
    """Derivative-free Stanley + Pure Pursuit hybrid lateral controller."""

    def __init__(
        self,
        wheelbase_m: float = 2.7,
        max_steer_rad: float = 0.55,
        k_e: float = 1.6,
        v_soft_ms: float = 2.5,
        k_pp: float = 1.0,
        lookahead_min_m: float = 2.4,
        lookahead_gain_s: float = 0.14,
        input_lpf_hz: float = 6.0,
        steer_rate_limit_rad_s: float = 2.2,
        steer_sign: float = 1.0,
    ) -> None:
        self.wheelbase_m = max(float(wheelbase_m), 0.5)
        self.max_steer_rad = max(float(max_steer_rad), 0.05)
        self.k_e = max(float(k_e), 0.05)
        self.v_soft_ms = max(float(v_soft_ms), 0.5)
        self.k_pp = max(float(k_pp), 0.1)
        self.lookahead_min_m = max(float(lookahead_min_m), 1.0)
        self.lookahead_gain_s = max(float(lookahead_gain_s), 0.0)
        self.steer_rate_limit_rad_s = max(0.0, float(steer_rate_limit_rad_s))
        self.steer_sign = float(steer_sign)

        self._lat_lpf = PT1Filter(cutoff_hz=input_lpf_hz)
        self._hdg_lpf = PT1Filter(cutoff_hz=input_lpf_hz)
        self._prev_steer_rad: float = 0.0
        self.last_terms: LateralTerms = LateralTerms()

        # Compatibility aliases for live_bridge
        self.q_lat: float = self.k_e
        self.q_hdg: float = self.k_pp
        self.q_e1_dot: float = 0.0
        self.q_e2_dot: float = 0.0
        self.r_steer: float = 1.0

    def reset(self) -> None:
        self._lat_lpf.reset()
        self._hdg_lpf.reset()
        self._prev_steer_rad = 0.0
        self.last_terms = LateralTerms()

    def invalidate_cache(self) -> None:
        """Sync live_bridge updates cleanly."""
        self.k_e = max(0.05, float(self.q_lat))
        self.k_pp = max(0.1, float(self.q_hdg))

    def compute(
        self,
        lateral_error: float,
        heading_error: float,
        speed_kmh: float,
        dt: float,
        curvature: float = 0.0,
    ) -> float:
        safe_dt = max(float(dt), 1e-4)
        vx_mps = max(0.0, float(speed_kmh) * KMH_TO_MS)

        e1 = self._lat_lpf.apply(float(lateral_error), safe_dt)
        e2 = self._hdg_lpf.apply(float(heading_error), safe_dt)

        # Pure Pursuit lookahead steering
        lookahead_m = self.lookahead_min_m + self.lookahead_gain_s * vx_mps
        sin_alpha = math.sin(max(-1.2, min(1.2, e2)))
        delta_pp = self.k_pp * math.atan2(2.0 * self.wheelbase_m * sin_alpha, lookahead_m)

        # Stanley cross-track steering (naturally scales down with speed)
        delta_st = math.atan2(self.k_e * e1, vx_mps + self.v_soft_ms)

        steer_rad = delta_pp + delta_st
        if not math.isfinite(steer_rad):
            steer_rad = 0.0

        steer_rad = max(-self.max_steer_rad, min(self.max_steer_rad, steer_rad))
        if self.steer_rate_limit_rad_s > 0.0:
            max_delta = self.steer_rate_limit_rad_s * safe_dt
            steer_rad = max(
                self._prev_steer_rad - max_delta,
                min(self._prev_steer_rad + max_delta, steer_rad),
            )
        self._prev_steer_rad = steer_rad

        avis_cmd = clamp_steering(self.steer_sign * (steer_rad / self.max_steer_rad) * 100.0)
        lat_pct = self.steer_sign * (delta_st / self.max_steer_rad) * 100.0
        hdg_pct = self.steer_sign * (delta_pp / self.max_steer_rad) * 100.0

        self.last_terms = LateralTerms(
            k_lat_term=lat_pct,
            k_hdg_term=hdg_pct,
            k_lat_gain=self.k_e / (vx_mps + self.v_soft_ms),
            k_hdg_gain=self.k_pp * (2.0 * self.wheelbase_m / lookahead_m),
            steering_sum=avis_cmd,
        )
        return avis_cmd
