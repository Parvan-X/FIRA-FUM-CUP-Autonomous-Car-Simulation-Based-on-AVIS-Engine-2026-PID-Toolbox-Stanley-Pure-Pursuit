"""TCP socket client implementing the official AVIS Engine 2.3.1 wire protocol.

Protocol (matched against https://github.com/AvisEngine/AVIS-Engine-Python-API):
    Request (UTF-8):
        "Speed:{speed},Steering:{steering},ImageStatus:{0|1},SensorStatus:{0|1},GetSpeed:{0|1},SensorAngle:{angle}"
    Response (UTF-8, terminated by `<EOF>`):
        <image>{base64_encoded_image}</image>
        <sensor>{left},{middle},{right}</sensor>
        <speed>{speed_kmh}</speed>
        <EOF>
    Shutdown:
        Sends `Speed:0,Steering:0,...`, then `"stop"`, then closes socket.
"""

from __future__ import annotations

import base64
import re
import socket
import time
from typing import List, Optional

import cv2
import numpy as np

from .config import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    DEFAULT_TIMEOUT,
    clamp_speed,
    clamp_steering,
)

_EOF_MARKER: bytes = b"<EOF>"
_IMAGE_RE = re.compile(r"<image>(.*?)</image>", re.DOTALL)
_SENSOR_RE = re.compile(r"<sensor>(.*?)</sensor>", re.DOTALL)
_SPEED_RE = re.compile(r"<speed>(.*?)</speed>", re.DOTALL)
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")

_REQUEST_FORMAT = (
    "Speed:{speed},Steering:{steering},"
    "ImageStatus:{image_status},SensorStatus:{sensor_status},"
    "GetSpeed:{get_speed},SensorAngle:{sensor_angle}"
)


class Car:
    """AVIS Engine 2.3.1 compatible TCP `Car` client.

    Fixes several edge cases present in the upstream script:
        - Per-instance socket (upstream shares a class-level socket).
        - Guards `recvall` against empty reads / closed connections and timeouts.
        - Raw regex strings to avoid Python 3.12+ SyntaxWarnings.
        - Clamps speed and steering commands to [-100, 100].
        - Safe `stop()` / `disconnect()` when not connected.
    """

    def __init__(
        self,
        buffer_size: int = 131072,
        sensor_angle: int = 30,
        command_delay: float = 0.01,
    ) -> None:
        self._sock: Optional[socket.socket] = None
        self._host: str = DEFAULT_HOST
        self._port: int = DEFAULT_PORT
        self._timeout: float = DEFAULT_TIMEOUT
        self._buffer_size: int = int(buffer_size)
        self._command_delay: float = max(0.0, float(command_delay))

        # Protocol state fields
        self.speed_value: float = 0.0
        self.steering_value: float = 0.0
        self.image_mode: int = 1
        self.sensor_status: int = 1
        self.get_Speed: int = 1
        self.sensor_angle: int = int(sensor_angle)
        self.data_str: str = ""

        # Latest telemetry
        self.image: Optional[np.ndarray] = None
        self.sensors: List[float] = [1500.0, 1500.0, 1500.0]
        self.current_speed: float = 0.0
        self._rx = bytearray()
        self.last_error = ''
        self._connected: bool = False

        self.updateData()

    @property
    def is_connected(self) -> bool:
        """Return True if the TCP socket is currently connected."""
        return self._connected and self._sock is not None

    def connect(
        self,
        server: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> bool:
        """Establish a TCP connection to the AVIS Engine simulator."""
        self.disconnect()
        self._rx.clear()
        self._host = str(server)
        self._port = int(port)
        self._timeout = float(timeout)

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(self._timeout)
        sock.connect((self._host, self._port))
        self._sock = sock
        self._connected = True
        return True

    def disconnect(self) -> None:
        """Close the simulator socket connection safely."""
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            finally:
                self._sock = None
        self._connected = False

    def updateData(self) -> str:
        """Rebuild the formatted AVIS Engine command string."""
        self.data_str = _REQUEST_FORMAT.format(
            speed=int(round(self.speed_value)),
            steering=int(round(self.steering_value)),
            image_status=int(self.image_mode),
            sensor_status=int(self.sensor_status),
            get_speed=int(self.get_Speed),
            sensor_angle=int(self.sensor_angle),
        )
        return self.data_str

    def _send_raw(self, text: str) -> None:
        if not self.is_connected or self._sock is None:
            raise ConnectionError("Not connected to AVIS Engine simulator.")
        self._sock.sendall(text.encode("utf-8"))

    def recvall(self, sock: Optional[socket.socket] = None) -> str:
        """Receive bytes from the simulator until `<EOF>` is encountered."""
        target = self._sock if sock is None else sock
        if target is None:
            raise ConnectionError("Not connected to AVIS Engine simulator.")

        data = self._rx
        while (end := data.find(_EOF_MARKER)) < 0:
            part = target.recv(self._buffer_size)
            if not part:
                self._connected = False
                raise ConnectionError(f'AVIS closed socket before EOF ({len(data)} bytes)')
            data.extend(part)
            if len(data) > 16_777_216:
                raise ConnectionError('AVIS packet exceeded 16 MiB')
        end += len(_EOF_MARKER)
        packet = data[:end]
        del data[:end]
        return packet.decode('utf-8', errors='replace')

    def setControls(self, speed: float, steering: float) -> None:
        """Queue both controls for the next getData request, without extra replies."""
        self.speed_value = clamp_speed(float(speed))
        self.steering_value = clamp_steering(float(steering))

    def setSteering(self, steering: float) -> None:
        """Set steering command clamped to [-100, 100] (sent as int)."""
        self.steering_value = clamp_steering(float(steering))
        self.image_mode = 0
        self.sensor_status = 0
        self.updateData()
        if self.is_connected:
            self._send_raw(self.data_str)
            if self._command_delay > 0.0:
                time.sleep(self._command_delay)

    def setSpeed(self, speed: float) -> None:
        """Set throttle/speed command clamped to [-100, 100] (sent as int)."""
        self.speed_value = clamp_speed(float(speed))
        self.image_mode = 0
        self.sensor_status = 0
        self.updateData()
        if self.is_connected:
            self._send_raw(self.data_str)
            if self._command_delay > 0.0:
                time.sleep(self._command_delay)

    def setSensorAngle(self, angle: int) -> None:
        """Set the angle (degrees) between distance sensor rays."""
        self.image_mode = 0
        self.sensor_status = 0
        self.sensor_angle = int(angle)
        self.updateData()
        if self.is_connected:
            self._send_raw(self.data_str)

    def getData(self) -> bool:
        """Request and parse camera image, distance sensors, and speed."""
        self.image = None
        self.last_error = 'not connected'
        if not self.is_connected:
            return False

        self.image_mode = 1
        self.sensor_status = 1
        self.get_Speed = 1
        self.updateData()
        try:
            self._send_raw(self.data_str)
            receive = self.recvall()
            # Some AVIS Engine builds split <image><EOF> and <sensor><speed><EOF>
            if self._sock is not None and not (
                _IMAGE_RE.search(receive) and _SENSOR_RE.search(receive) and _SPEED_RE.search(receive)
            ):
                self._sock.settimeout(0.15)
                try:
                    for _ in range(2):
                        if _IMAGE_RE.search(receive) and _SENSOR_RE.search(receive) and _SPEED_RE.search(receive):
                            break
                        receive += self.recvall()
                except (TimeoutError, socket.timeout):
                    pass
                finally:
                    if self._sock is not None:
                        self._sock.settimeout(self._timeout)
        except OSError as exc:
            self.last_error = f'{exc} ({len(self._rx)} bytes buffered)'
            return False

        self.last_error = 'missing EOF marker'
        if not receive or '<EOF>' not in receive:
            return False

        image_match = _IMAGE_RE.search(receive)
        sensor_match = _SENSOR_RE.search(receive)
        speed_match = _SPEED_RE.search(receive)

        if image_match:
            image_b64 = image_match.group(1).strip()
            if image_b64:
                try:
                    im_bytes = base64.b64decode(image_b64)
                    im_arr = np.frombuffer(im_bytes, dtype=np.uint8)
                    decoded = cv2.imdecode(im_arr, flags=cv2.IMREAD_COLOR)
                    if decoded is not None:
                        self.image = decoded
                except (ValueError, cv2.error):
                    pass

        self.last_error = (
            f'packet chars={len(receive)}, image={"decoded" if self.image is not None else "invalid" if image_match else "missing"}, '
            f'sensor={sensor_match.group(1)[:80] if sensor_match else "missing"!r}, '
            f'speed={speed_match.group(1)[:32] if speed_match else "missing"!r}'
        )
        if self.image is None or not sensor_match or not speed_match:
            return False
        try:
            parsed = [float(x) for x in _NUM_RE.findall(sensor_match.group(1))]
            speed = float(speed_match.group(1).strip())
        except ValueError:
            return False
        if len(parsed) != 3 or not np.isfinite(speed) or not all(np.isfinite(x) and x > 0 for x in parsed):
            return False
        self.last_error = ''
        self.sensors = parsed
        self.current_speed = speed

        return True

    def getImage(self) -> Optional[np.ndarray]:
        """Return the latest BGR camera frame as a NumPy array, or None."""
        return None if self.image is None else self.image.copy()

    def getSensors(self) -> List[float]:
        """Return [front_left, front_center, front_right] distances in cm."""
        return list(self.sensors)

    def getSpeed(self) -> float:
        """Return the latest measured vehicle speed in km/h."""
        return self.current_speed

    def stop(self) -> None:
        """Safely zero speed/steering, send `stop`, and close the socket."""
        if self.is_connected:
            try:
                self.setSpeed(0.0)
                self.setSteering(0.0)
                self._send_raw("stop")
            except OSError:
                pass
        else:
            self.speed_value = 0.0
            self.steering_value = 0.0
            self.updateData()
        self.disconnect()

    def __del__(self) -> None:
        try:
            self.disconnect()
        except Exception:
            pass
