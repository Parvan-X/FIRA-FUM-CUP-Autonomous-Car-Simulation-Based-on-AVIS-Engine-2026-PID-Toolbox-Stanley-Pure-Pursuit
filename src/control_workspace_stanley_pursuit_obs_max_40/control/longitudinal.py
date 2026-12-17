"""Clean longitudinal speed PID controller with physics-based curve slowdown."""

from __future__ import annotations

import math
from dataclasses import dataclass

from api.config import clamp_speed
from .filters import FilteredDerivative


@dataclass(frozen=True)
class LongitudinalTerms:
    p: float = 0.0
    i: float = 0.0
    d: float = 0.0
    sum: float = 0.0


class PIDLongitudinalController:
    """PID speed controller with anti-windup and lateral-accel curve speed limit."""

    def __init__(
        self,
        kp: float = 2.0,
        ki: float = 0.2,
        kd: float = 0.1,
        filter_alpha: float = 0.3,
        integral_limit: float = 50.0,
        min_curve_speed_kmh: float = 9.0,
        max_lateral_accel_ms2: float = 2.0,
        wheelbase_m: float = 2.7,
        max_steer_rad: float = 0.55,
        output_min: float = -100.0,
        output_max: float = 100.0,
    ) -> None:
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.integral_limit = abs(float(integral_limit))
        self.min_curve_speed_kmh = max(0.0, float(min_curve_speed_kmh))
        self.max_lateral_accel_ms2 = max(0.2, float(max_lateral_accel_ms2))
        self.wheelbase_m = max(0.5, float(wheelbase_m))
        self.max_steer_rad = max(0.05, float(max_steer_rad))
        self.output_min = float(output_min)
        self.output_max = float(output_max)

        self._integral: float = 0.0
        self._derivative = FilteredDerivative(alpha=filter_alpha)
        self.last_terms: LongitudinalTerms = LongitudinalTerms()

    def reset(self) -> None:
        self._integral = 0.0
        self._derivative.reset()
        self.last_terms = LongitudinalTerms()

    def compute_effective_target_speed(
        self,
        target_speed_kmh: float,
        steering_cmd: float = 0.0,
        heading_error_rad: float = 0.0,
    ) -> float:
        """Compute curve-limited speed (km/h) via v_max = sqrt(a_lat_max / kappa)."""
        base_kmh = float(target_speed_kmh)
        # Ignore small straight-line steering corrections (<16%) so high target speeds are reachable
        eff_steer_cmd = max(0.0, abs(float(steering_cmd)) - 14.0)
        steer_rad = (eff_steer_cmd / 100.0) * self.max_steer_rad
        kappa_steer = abs(math.tan(steer_rad)) / self.wheelbase_m
        eff_hdg = max(0.0, abs(float(heading_error_rad)) - 0.05)
        kappa_heading = abs(math.sin(min(eff_hdg, 1.2))) / (2.0 * self.wheelbase_m)
        kappa = max(kappa_steer, kappa_heading)
        if kappa < 1e-4:
            return base_kmh
        v_max_kmh = math.sqrt(self.max_lateral_accel_ms2 / kappa) * 3.6
        return max(min(base_kmh, self.min_curve_speed_kmh), min(base_kmh, v_max_kmh))

    def compute(
        self,
        target_speed_kmh: float,
        measured_speed_kmh: float,
        dt: float,
        steering_cmd: float = 0.0,
        heading_error_rad: float = 0.0,
    ) -> float:
        safe_dt = max(float(dt), 1e-4)
        eff_target = self.compute_effective_target_speed(
            target_speed_kmh=target_speed_kmh,
            steering_cmd=steering_cmd,
            heading_error_rad=heading_error_rad,
        )
        error = eff_target - float(measured_speed_kmh)
        deriv = self._derivative.update(error, safe_dt)

        candidate_i = max(
            -self.integral_limit,
            min(self.integral_limit, self._integral + error * safe_dt),
        )
        p_term = self.kp * error
        i_term = self.ki * candidate_i
        d_term = self.kd * deriv
        raw_output = p_term + i_term + d_term
        saturated = max(self.output_min, min(self.output_max, raw_output))

        if raw_output == saturated or (error * (raw_output - saturated) < 0.0):
            self._integral = candidate_i

        self.last_terms = LongitudinalTerms(
            p=p_term,
            i=self.ki * self._integral,
            d=d_term,
            sum=saturated,
        )
        return clamp_speed(saturated)
