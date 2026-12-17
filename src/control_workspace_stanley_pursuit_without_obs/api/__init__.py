"""AVIS Engine API client package."""

from .config import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    DEFAULT_TIMEOUT,
    MAX_SPEED_CMD,
    MIN_SPEED_CMD,
    MAX_STEERING_CMD,
    MIN_STEERING_CMD,
    clamp_speed,
    clamp_steering,
)


def __getattr__(name: str):
    if name == "Car":
        from .avisengine import Car
        return Car
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "Car",
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "DEFAULT_TIMEOUT",
    "MAX_SPEED_CMD",
    "MIN_SPEED_CMD",
    "MAX_STEERING_CMD",
    "MIN_STEERING_CMD",
    "clamp_speed",
    "clamp_steering",
]
