"""Lightweight discrete-time first-order filters for LQR control."""

from __future__ import annotations

import math
from typing import Optional


class PT1Filter:
    """First-order low-pass filter parameterized by cutoff frequency (Hz) and `dt`."""

    def __init__(self, cutoff_hz: float = 0.0) -> None:
        self.cutoff_hz = max(float(cutoff_hz), 0.0)
        self.state: float = 0.0
        self._initialized: bool = False

    def reset(self, initial: float = 0.0) -> None:
        self.state = float(initial)
        self._initialized = False

    def apply(self, sample: float, dt: float) -> float:
        x = float(sample)
        if self.cutoff_hz <= 0.0:
            self.state = x
            self._initialized = True
            return x
        if not self._initialized:
            self.state = x
            self._initialized = True
            return x
        safe_dt = max(float(dt), 1e-4)
        rc = 1.0 / (2.0 * math.pi * self.cutoff_hz)
        k = safe_dt / (rc + safe_dt)
        self.state = self.state + k * (x - self.state)
        return self.state


class LowPassFilter:
    """Discrete first-order low-pass filter (used by perception/longitudinal)."""

    def __init__(self, alpha: float = 0.3, cutoff_hz: Optional[float] = None) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError("alpha must be in (0, 1].")
        self.alpha = float(alpha)
        self.cutoff_hz = None if cutoff_hz is None else float(cutoff_hz)
        self._value: Optional[float] = None

    def reset(self, initial: Optional[float] = None) -> None:
        self._value = None if initial is None else float(initial)

    def update(self, sample: float, dt: float) -> float:
        x = float(sample)
        if self._value is None:
            self._value = x
            return x
        if self.cutoff_hz is not None and self.cutoff_hz > 0.0 and dt > 0.0:
            tau = 1.0 / (2.0 * math.pi * self.cutoff_hz)
            alpha = dt / (tau + dt)
        else:
            alpha = self.alpha
        self._value = alpha * x + (1.0 - alpha) * self._value
        return self._value


class FilteredDerivative:
    """Discrete derivative block with first-order low-pass filtering."""

    def __init__(self, alpha: float = 0.3, cutoff_hz: Optional[float] = None) -> None:
        self._lpf = LowPassFilter(alpha=alpha, cutoff_hz=cutoff_hz)
        self._prev_sample: Optional[float] = None

    def reset(self) -> None:
        self._prev_sample = None
        self._lpf.reset()

    def update(self, sample: float, dt: float) -> float:
        x = float(sample)
        safe_dt = max(float(dt), 1e-4)
        if self._prev_sample is None:
            self._prev_sample = x
            self._lpf.reset(0.0)
            return 0.0
        raw_deriv = (x - self._prev_sample) / safe_dt
        self._prev_sample = x
        return self._lpf.update(raw_deriv, safe_dt)
