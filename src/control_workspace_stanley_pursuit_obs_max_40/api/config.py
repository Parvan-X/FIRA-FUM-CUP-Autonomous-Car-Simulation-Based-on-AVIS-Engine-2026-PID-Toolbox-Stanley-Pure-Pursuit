"""Connection settings and actuator safety bounds for AVIS Engine."""

# Network defaults
DEFAULT_HOST: str = "127.0.0.1"
DEFAULT_PORT: int = 25001
DEFAULT_TIMEOUT: float = 5.0  # seconds (matches official AVIS Engine Python API)

# Simulator actuator command bounds
MIN_SPEED_CMD: float = -100.0
MAX_SPEED_CMD: float = 100.0
MIN_STEERING_CMD: float = -100.0
MAX_STEERING_CMD: float = 100.0

# Compatibility aliases matching common AVIS Engine example scripts
SIMULATOR_IP: str = DEFAULT_HOST
SIMULATOR_PORT: int = DEFAULT_PORT


def clamp(value: float, low: float, high: float) -> float:
    """Clamp a scalar value to the inclusive range [low, high]."""
    if value < low:
        return low
    if value > high:
        return high
    return float(value)


def clamp_speed(value: float) -> float:
    """Clamp throttle/speed command to safe bounds [-100, 100]."""
    return clamp(value, MIN_SPEED_CMD, MAX_SPEED_CMD)


def clamp_steering(value: float) -> float:
    """Clamp steering command to safe bounds [-100, 100]."""
    return clamp(value, MIN_STEERING_CMD, MAX_STEERING_CMD)
