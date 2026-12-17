"""Distance sensor filtering and obstacle proximity detection.

Processes front-left, front-center, and front-right ultrasonic/range sensor
readings (in cm) using sliding-window median or moving-average filtering.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Sequence

import numpy as np


@dataclass
class SensorState:
    """Filtered distance sensor readings (cm) and obstacle flags."""

    left_cm: float
    center_cm: float
    right_cm: float
    obstacle_left: bool
    obstacle_center: bool
    obstacle_right: bool
    emergency_stop: bool


class SensorProcessor:
    """Filters [front_left, front_center, front_right] distances in cm."""

    def __init__(
        self,
        window_size: int = 5,
        filter_type: str = "median",
        warning_distance_cm: float = 200.0,
        emergency_distance_cm: float = 80.0,
        max_valid_cm: float = 1500.0,
    ) -> None:
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        if filter_type not in ("median", "mean"):
            raise ValueError("filter_type must be 'median' or 'mean'")

        self.window_size = int(window_size)
        self.filter_type = filter_type
        self.warning_distance_cm = float(warning_distance_cm)
        self.emergency_distance_cm = float(emergency_distance_cm)
        self.max_valid_cm = float(max_valid_cm)

        self._buffers: list[Deque[float]] = [
            deque(maxlen=self.window_size),
            deque(maxlen=self.window_size),
            deque(maxlen=self.window_size),
        ]

    def reset(self) -> None:
        """Clear all sensor filter history buffers."""
        for buf in self._buffers:
            buf.clear()

    def _sanitize(self, raw_cm: float) -> float:
        """Clamp invalid or negative distance readings to [0, max_valid_cm]."""
        try:
            value = float(raw_cm)
        except (TypeError, ValueError):
            return self.max_valid_cm
        if not np.isfinite(value) or value < 0.0:
            return self.max_valid_cm
        return float(min(value, self.max_valid_cm))

    def _filter_channel(self, index: int, value: float) -> float:
        buf = self._buffers[index]
        buf.append(self._sanitize(value))
        arr = np.asarray(buf, dtype=float)
        if self.filter_type == "median":
            return float(np.median(arr))
        return float(np.mean(arr))

    def update(self, raw_sensors_cm: Sequence[float] | None) -> SensorState:
        """Ingest raw [left, center, right] readings (cm) and return filtered state."""
        padded = [] if raw_sensors_cm is None else list(raw_sensors_cm)[:3]
        while len(padded) < 3:
            padded.append(self.max_valid_cm)

        left_cm = self._filter_channel(0, padded[0])
        center_cm = self._filter_channel(1, padded[1])
        right_cm = self._filter_channel(2, padded[2])

        obs_left = left_cm < self.warning_distance_cm
        obs_center = center_cm < self.warning_distance_cm
        obs_right = right_cm < self.warning_distance_cm
        # Never delay a sudden close reading behind the median window.
        emergency = min(center_cm, self._sanitize(padded[1])) <= self.emergency_distance_cm

        return SensorState(
            left_cm=left_cm,
            center_cm=center_cm,
            right_cm=right_cm,
            obstacle_left=obs_left,
            obstacle_center=obs_center,
            obstacle_right=obs_right,
            emergency_stop=emergency,
        )
