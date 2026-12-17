"""Non-blocking UDP live telemetry & tuning bridge for LQR MATLAB Toolbox."""

from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from .longitudinal import PIDLongitudinalController
from .stanley_pursuit import StanleyPursuitController


class LiveTuningBridge:
    """Streams live telemetry over UDP and applies live LQR weight updates from MATLAB."""

    def __init__(
        self,
        enabled: bool = True,
        host: str = "127.0.0.1",
        telemetry_port: int = 25010,
        command_port: int = 25011,
    ) -> None:
        self.enabled = bool(enabled)
        self.host = str(host)
        self.telemetry_port = int(telemetry_port)
        self.command_port = int(command_port)

        self._tx_sock: Optional[socket.socket] = None
        self._rx_sock: Optional[socket.socket] = None

        if self.enabled:
            self._tx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._rx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._rx_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._rx_sock.bind((self.host, self.command_port))
            self._rx_sock.setblocking(False)

    def close(self) -> None:
        if self._tx_sock is not None:
            self._tx_sock.close()
            self._tx_sock = None
        if self._rx_sock is not None:
            self._rx_sock.close()
            self._rx_sock = None

    def send_telemetry(self, payload: Dict[str, Any]) -> None:
        if not self.enabled or self._tx_sock is None:
            return
        try:
            data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self._tx_sock.sendto(data, (self.host, self.telemetry_port))
        except OSError:
            pass

    def poll_commands(
        self,
        lat_ctrl: StanleyPursuitController,
        long_ctrl: PIDLongitudinalController,
        base_target_speed_kmh: float,
        params_path: Optional[Path] = None,
    ) -> float:
        if not self.enabled or self._rx_sock is None:
            return base_target_speed_kmh

        updated_speed = base_target_speed_kmh
        while True:
            try:
                raw, _ = self._rx_sock.recvfrom(8192)
            except (BlockingIOError, OSError):
                break

            try:
                cmd = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if not isinstance(cmd, dict):
                continue

            if "target_speed_kmh" in cmd:
                updated_speed = max(0.0, min(120.0, float(cmd["target_speed_kmh"])))
            if "max_lateral_accel_ms2" in cmd:
                long_ctrl.max_lateral_accel_ms2 = max(0.2, float(cmd["max_lateral_accel_ms2"]))

            changed_sp = False
            if "sp_k_e" in cmd:
                lat_ctrl.k_e = max(0.05, float(cmd["sp_k_e"]))
                lat_ctrl.q_lat = lat_ctrl.k_e
                changed_sp = True
            if "sp_k_pp" in cmd:
                lat_ctrl.k_pp = max(0.1, float(cmd["sp_k_pp"]))
                lat_ctrl.q_hdg = lat_ctrl.k_pp
                changed_sp = True
            if "sp_v_soft" in cmd:
                lat_ctrl.v_soft_ms = max(0.5, float(cmd["sp_v_soft"]))
                changed_sp = True
            if "sp_lookahead_min" in cmd:
                lat_ctrl.lookahead_min_m = max(1.0, float(cmd["sp_lookahead_min"]))
                changed_sp = True
            if "sp_lookahead_gain" in cmd:
                lat_ctrl.lookahead_gain_s = max(0.0, float(cmd["sp_lookahead_gain"]))
                changed_sp = True
            if "steer_rate_limit_rad_s" in cmd:
                lat_ctrl.steer_rate_limit_rad_s = max(0.0, float(cmd["steer_rate_limit_rad_s"]))
            if changed_sp:
                lat_ctrl.invalidate_cache()
            if "input_lpf_hz" in cmd:
                hz = max(0.0, float(cmd["input_lpf_hz"]))
                lat_ctrl._lat_lpf.cutoff_hz = hz
                lat_ctrl._hdg_lpf.cutoff_hz = hz

            for src_key, attr in (("lon_kp", "kp"), ("lon_ki", "ki"), ("lon_kd", "kd")):
                if src_key in cmd:
                    setattr(long_ctrl, attr, max(0.0, float(cmd[src_key])))

            print(
                f"[live_bridge] Applied -> speed={updated_speed:.1f} | "
                f"k_e={lat_ctrl.k_e:.2f}, k_pp={lat_ctrl.k_pp:.2f}, Ld_gain={lat_ctrl.lookahead_gain_s:.2f} | "
                f"a_lat_max={long_ctrl.max_lateral_accel_ms2:.2f}"
            )

            if cmd.get("save_params") and params_path is not None and params_path.exists():
                self._persist_params(params_path, lat_ctrl, long_ctrl, updated_speed)
                print(f"[live_bridge] Saved LQR config to {params_path.name}")

        return updated_speed

    @staticmethod
    def _persist_params(
        params_path: Path,
        lat_ctrl: StanleyPursuitController,
        long_ctrl: PIDLongitudinalController,
        target_speed_kmh: float,
    ) -> None:
        with params_path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        data["target_speed_kmh"] = round(float(target_speed_kmh), 3)
        lon = data.setdefault("longitudinal", {})
        lon["kp"] = round(float(long_ctrl.kp), 4)
        lon["ki"] = round(float(long_ctrl.ki), 4)
        lon["kd"] = round(float(long_ctrl.kd), 4)
        lon["max_lateral_accel_ms2"] = round(float(long_ctrl.max_lateral_accel_ms2), 3)

        sp = data.setdefault("stanley_pursuit", {})
        sp["k_e"] = round(float(lat_ctrl.k_e), 4)
        sp["k_pp"] = round(float(lat_ctrl.k_pp), 4)
        sp["v_soft_ms"] = round(float(lat_ctrl.v_soft_ms), 4)
        sp["lookahead_min_m"] = round(float(lat_ctrl.lookahead_min_m), 4)
        sp["lookahead_gain_s"] = round(float(lat_ctrl.lookahead_gain_s), 4)
        sp["steer_rate_limit_rad_s"] = round(float(lat_ctrl.steer_rate_limit_rad_s), 3)
        sp["input_lpf_hz"] = round(float(lat_ctrl._lat_lpf.cutoff_hz), 3)

        with params_path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(data, fh, sort_keys=False, allow_unicode=True)
