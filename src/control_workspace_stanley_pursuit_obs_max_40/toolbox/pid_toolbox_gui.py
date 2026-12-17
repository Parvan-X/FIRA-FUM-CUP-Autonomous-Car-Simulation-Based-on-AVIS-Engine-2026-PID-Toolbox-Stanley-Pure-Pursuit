"""Minimal MATLAB-style Python PID & LQR Toolbox GUI (Tkinter + Matplotlib).

Features:
    1. Live LQR & PID Monitor (UDP 127.0.0.1:25010/25011):
       - Speed Tracking (Target vs Actual km/h)
       - Lateral Error (m) & Heading Error (rad)
       - LQR Contributions (K_lat*e_lat, K_hdg*e_hdg, Steering %)
       - Longitudinal PID Curves (P, I, D, Throttle %)
       - Live parameter tuning + Save to params.yaml + Export CSV
    2. Step Response & Log Comparison (up to 10 CSV logs, Wiener deconvolution)
    3. Spectral Analyzer (FFT noise floor for filter tuning)

Usage:
    python -m toolbox.pid_toolbox_gui
"""

from __future__ import annotations

import csv
import json
import socket
import threading
import time
import tkinter as tk
from collections import deque
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Deque, Dict, List

import matplotlib
import numpy as np
import yaml

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent.parent
LOGS_DIR = BASE_DIR / "logs"
PARAMS_PATH = BASE_DIR / "params.yaml"


def wiener_step_deconv(
    setpoint: np.ndarray,
    measurement: np.ndarray,
    fs_hz: float,
    window_ms: float = 5000.0,
    reg_frac: float = 0.002,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute normalized step response via Hann-windowed Wiener deconvolution."""
    n_total = len(setpoint)
    win_n = min(n_total, max(32, int((window_ms / 1000.0) * fs_hz)))
    if win_n < 16 or n_total < 16:
        return np.array([]), np.array([]), 0

    hop = max(8, win_n // 2)
    starts = list(range(0, max(1, n_total - win_n + 1), hop)) or [0]
    hann = np.hanning(win_n)
    sxy = np.zeros(win_n, dtype=np.complex128)
    sxx = np.zeros(win_n, dtype=np.float64)
    n_win = 0

    for s in starts:
        x = setpoint[s : s + win_n]
        y = measurement[s : s + win_n]
        if np.std(x) < 1e-4:
            continue
        xf = np.fft.fft((x - np.mean(x)) * hann)
        yf = np.fft.fft((y - np.mean(y)) * hann)
        sxy += yf * np.conj(xf)
        sxx += np.abs(xf) ** 2
        n_win += 1

    if n_win == 0 or np.max(sxx) <= 0.0:
        return np.array([]), np.array([]), 0

    h = sxy / (sxx + reg_frac * np.max(sxx))
    impulse = np.real(np.fft.ifft(h))
    sr = np.cumsum(impulse)[: win_n // 2]
    if len(sr) >= 3:
        sr = np.convolve(sr, np.ones(3) / 3.0, mode="same")
    t_ms = np.arange(len(sr)) * (1000.0 / max(fs_hz, 1.0))
    return t_ms, sr, n_win


class PIDToolboxApp:
    """MATLAB-style minimal GUI for AVIS LQR + PID monitoring and tuning."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("AVIS · LQR & PID Toolbox (Python)")
        self.root.geometry("1360x820")
        self.root.configure(bg="#f0f2f5")

        self.logs_dir = LOGS_DIR
        self.connected = False
        self.rx_sock: socket.socket | None = None
        self.tx_sock: socket.socket | None = None
        self.t0 = time.perf_counter()
        self._bo_lock = threading.Lock()
        self._bo_recording = False
        self._bo_samples: List[tuple[float, float, float]] = []

        max_pts = 300
        self.buf: Dict[str, Deque[float]] = {
            k: deque(maxlen=max_pts)
            for k in (
                "t",
                "dt",
                "target_speed",
                "actual_speed",
                "steering",
                "throttle",
                "lat_err",
                "hdg_err",
                "k_lat_term",
                "k_hdg_term",
                "lon_p",
                "lon_i",
                "lon_d",
            )
        }

        self._build_ui()
        self._load_defaults_from_yaml()
        self._refresh_logs()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        self.nb = ttk.Notebook(self.root)
        self.nb.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        self.tab_live = ttk.Frame(self.nb)
        self.tab_step = ttk.Frame(self.nb)
        self.tab_fft = ttk.Frame(self.nb)
        self.nb.add(self.tab_live, text="Live LQR & PID")
        self.nb.add(self.tab_step, text="Step Response & Logs")
        self.nb.add(self.tab_fft, text="Spectral Analyzer (FFT)")

        self._build_live_tab()
        self._build_step_tab()
        self._build_fft_tab()

    def _build_live_tab(self) -> None:
        left = ttk.Frame(self.tab_live)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4, pady=4)

        self.fig_live = Figure(figsize=(9.5, 7.2), dpi=90, facecolor="#f8f9fb")
        self.ax_spd = self.fig_live.add_subplot(2, 2, 1)
        self.ax_err = self.fig_live.add_subplot(2, 2, 2)
        self.ax_lqr = self.fig_live.add_subplot(2, 2, 3)
        self.ax_lon = self.fig_live.add_subplot(2, 2, 4)

        # Pre-create Line2D artists once (20x faster than cla() + legend() each tick)
        (self.ln_spd_tgt,) = self.ax_spd.plot([], [], "--k", label="Target")
        (self.ln_spd_act,) = self.ax_spd.plot([], [], "b", linewidth=1.4, label="Actual")
        self.ax_spd.set_title("Speed Tracking (km/h)")
        self.ax_spd.grid(True)
        self.ax_spd.legend(loc="upper left", fontsize=8)

        (self.ln_err_lat,) = self.ax_err.plot([], [], "r", linewidth=1.3, label="Lat Err (m)")
        (self.ln_err_hdg,) = self.ax_err.plot([], [], "c", linewidth=1.3, label="Hdg Err (rad)")
        self.ax_err.axhline(0.0, color="k", linestyle=":", linewidth=0.8)
        self.ax_err.set_title("Lateral & Heading Error")
        self.ax_err.grid(True)
        self.ax_err.legend(loc="upper left", fontsize=8)

        (self.ln_lqr_lat,) = self.ax_lqr.plot([], [], "b", linewidth=1.2, label="Stanley (e1)")
        (self.ln_lqr_hdg,) = self.ax_lqr.plot([], [], "g", linewidth=1.2, label="PurePursuit (e2)")
        (self.ln_lqr_str,) = self.ax_lqr.plot([], [], "--k", linewidth=1.2, label="Steer (%)")
        self.ax_lqr.set_title("Stanley + Pure Pursuit Contributions")
        self.ax_lqr.grid(True)
        self.ax_lqr.legend(loc="upper left", fontsize=8)

        (self.ln_lon_p,) = self.ax_lon.plot([], [], "y", linewidth=1.2, label="Lon P")
        (self.ln_lon_i,) = self.ax_lon.plot([], [], "c", linewidth=1.2, label="Lon I")
        (self.ln_lon_d,) = self.ax_lon.plot([], [], "r", linewidth=1.2, label="Lon D")
        (self.ln_lon_thr,) = self.ax_lon.plot([], [], "--k", linewidth=1.1, label="Throttle (%)")
        self.ax_lon.set_title("Longitudinal PID Curves")
        self.ax_lon.grid(True)
        self.ax_lon.legend(loc="upper left", fontsize=8)

        self.fig_live.tight_layout(pad=2.2)

        self.canvas_live = FigureCanvasTkAgg(self.fig_live, master=left)
        self.canvas_live.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        NavigationToolbar2Tk(self.canvas_live, left)

        right = ttk.LabelFrame(self.tab_live, text="Live UDP Bridge (Stanley+PP + PID)", padding=8)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=6, pady=4)

        btn_row = ttk.Frame(right)
        btn_row.pack(fill=tk.X, pady=(0, 6))
        self.btn_connect = tk.Button(
            btn_row,
            text="Connect Live",
            bg="#2373c7",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            command=self._toggle_live,
        )
        self.btn_connect.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(btn_row, text="Export CSV", command=self._export_live_csv).pack(
            side=tk.LEFT, fill=tk.X, expand=True
        )

        self.vars: Dict[str, tk.StringVar] = {}
        fields = [
            ("rx_port", "Telemetry Port:", "25010"),
            ("tx_port", "Command Port:", "25011"),
            ("target_speed", "Target Speed (km/h):", "50.0"),
            ("max_lat_accel", "Max Lat Accel (m/s2):", "3.0"),
            ("k_e", "Stanley k_e:", "1.6"),
            ("v_soft", "Stanley v_soft (m/s):", "2.5"),
            ("k_pp", "PurePursuit k_pp:", "1.0"),
            ("ld_gain", "Lookahead Gain (s):", "0.14"),
            ("input_lpf", "Input LPF (Hz, 0=off):", "6.0"),
            ("steer_rate", "Steer Rate Lim (rad/s):", "2.2"),
            ("lon_kp", "Lon Kp:", "3.2"),
            ("lon_ki", "Lon Ki:", "0.8"),
            ("lon_kd", "Lon Kd:", "0.0"),
        ]
        grid_frm = ttk.Frame(right)
        grid_frm.pack(fill=tk.X)
        for row_i, (key, label, default) in enumerate(fields):
            ttk.Label(grid_frm, text=label).grid(row=row_i, column=0, sticky="w", pady=2, padx=(0, 6))
            var = tk.StringVar(value=default)
            self.vars[key] = var
            ttk.Entry(grid_frm, textvariable=var, width=12, justify="right").grid(
                row=row_i, column=1, sticky="e", pady=2
            )

        act_row = ttk.Frame(right)
        act_row.pack(fill=tk.X, pady=(8, 4))
        tk.Button(
            act_row,
            text="Apply Live",
            bg="#2e8b57",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            command=lambda: self._send_gains(save_yaml=False),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(
            act_row, text="Save params.yaml", command=lambda: self._send_gains(save_yaml=True)
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.btn_autotune = tk.Button(
            right,
            text="Auto-Tune Stanley+PP (Live BO)",
            bg="#1f6feb",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            command=self._auto_tune_lqr,
        )
        self.btn_autotune.pack(fill=tk.X, pady=(4, 2))

        ttk.Button(right, text="Clear Buffer", command=self._clear_live).pack(fill=tk.X, pady=3)
        self.lbl_live = ttk.Label(
            right,
            text="Disconnected.\nStart AVIS + python main.py, then click Connect Live.",
            wraplength=230,
            justify="left",
        )
        self.lbl_live.pack(fill=tk.X, pady=(8, 0))

    def _build_step_tab(self) -> None:
        left = ttk.Frame(self.tab_step)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4, pady=4)

        self.fig_step = Figure(figsize=(9.5, 7.2), dpi=100, facecolor="#f8f9fb")
        self.ax_cmp_lat = self.fig_step.add_subplot(2, 1, 1)
        self.ax_cmp_spd = self.fig_step.add_subplot(2, 1, 2)
        self.fig_step.tight_layout(pad=2.4)

        self.canvas_step = FigureCanvasTkAgg(self.fig_step, master=left)
        self.canvas_step.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        NavigationToolbar2Tk(self.canvas_step, left)

        right = ttk.LabelFrame(self.tab_step, text="select files (max 10)", padding=8)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=6, pady=4)

        self.listbox = tk.Listbox(right, selectmode=tk.EXTENDED, width=30, height=18)
        self.listbox.pack(fill=tk.BOTH, expand=True, pady=(0, 6))

        r1 = ttk.Frame(right)
        r1.pack(fill=tk.X, pady=2)
        tk.Button(
            r1,
            text="Run",
            bg="#2e8b57",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            command=self._run_step_analysis,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(r1, text="Reset", command=self._reset_step_plots).pack(
            side=tk.LEFT, fill=tk.X, expand=True
        )

        r2 = ttk.Frame(right)
        r2.pack(fill=tk.X, pady=2)
        ttk.Button(r2, text="Refresh Logs", command=self._refresh_logs).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4)
        )
        ttk.Button(r2, text="Folder...", command=self._pick_folder).pack(
            side=tk.LEFT, fill=tk.X, expand=True
        )

        prm = ttk.Frame(right)
        prm.pack(fill=tk.X, pady=6)
        ttk.Label(prm, text="Window (ms):").grid(row=0, column=0, sticky="w")
        self.var_win_ms = tk.StringVar(value="5000")
        ttk.Entry(prm, textvariable=self.var_win_ms, width=10, justify="right").grid(
            row=0, column=1, sticky="e"
        )
        ttk.Label(prm, text="Reg (lambda):").grid(row=1, column=0, sticky="w", pady=2)
        self.var_reg = tk.StringVar(value="0.002")
        ttk.Entry(prm, textvariable=self.var_reg, width=10, justify="right").grid(
            row=1, column=1, sticky="e", pady=2
        )

        self.lbl_step = ttk.Label(right, text="Ready.", wraplength=220)
        self.lbl_step.pack(fill=tk.X, pady=(4, 0))

    def _build_fft_tab(self) -> None:
        left = ttk.Frame(self.tab_fft)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4, pady=4)

        self.fig_fft = Figure(figsize=(9.5, 6.8), dpi=100, facecolor="#f8f9fb")
        self.ax_fft = self.fig_fft.add_subplot(1, 1, 1)
        self.fig_fft.tight_layout(pad=2.4)

        self.canvas_fft = FigureCanvasTkAgg(self.fig_fft, master=left)
        self.canvas_fft.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        NavigationToolbar2Tk(self.canvas_fft, left)

        right = ttk.LabelFrame(self.tab_fft, text="Spectral Analyzer", padding=8)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=6, pady=4)

        ttk.Label(right, text="Signal (1st selected log):").pack(anchor="w")
        self.var_fft_sig = tk.StringVar(value="lateral_error")
        ttk.Combobox(
            right,
            textvariable=self.var_fft_sig,
            values=["lateral_error", "heading_error", "steering", "actual_speed_kmh"],
            state="readonly",
            width=22,
        ).pack(fill=tk.X, pady=6)
        tk.Button(
            right,
            text="Compute FFT",
            bg="#2e8b57",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            command=self._run_fft,
        ).pack(fill=tk.X, pady=4)
        self.lbl_fft = ttk.Label(right, text="Select a log in Tab 2 and click Compute FFT.", wraplength=210)
        self.lbl_fft.pack(fill=tk.X, pady=(8, 0))

    def _load_defaults_from_yaml(self) -> None:
        if not PARAMS_PATH.exists():
            return
        try:
            cfg = yaml.safe_load(PARAMS_PATH.read_text(encoding="utf-8")) or {}
        except Exception:
            return
        br = cfg.get("live_bridge", {})
        lon = cfg.get("longitudinal", {})
        sp = cfg.get("stanley_pursuit", {})
        mapping = {
            "rx_port": br.get("telemetry_port", 25010),
            "tx_port": br.get("command_port", 25011),
            "target_speed": cfg.get("target_speed_kmh", 50.0),
            "max_lat_accel": lon.get("max_lateral_accel_ms2", 3.0),
            "k_e": sp.get("k_e", 1.6),
            "v_soft": sp.get("v_soft_ms", 2.5),
            "k_pp": sp.get("k_pp", 1.0),
            "ld_gain": sp.get("lookahead_gain_s", 0.14),
            "input_lpf": sp.get("input_lpf_hz", 6.0),
            "steer_rate": sp.get("steer_rate_limit_rad_s", 2.2),
            "lon_kp": lon.get("kp", 3.2),
            "lon_ki": lon.get("ki", 0.8),
            "lon_kd": lon.get("kd", 0.0),
        }
        for k, v in mapping.items():
            if k in self.vars:
                self.vars[k].set(str(v))

    def _toggle_live(self) -> None:
        if not self.connected:
            try:
                rx_port = int(float(self.vars["rx_port"].get()))
                self.rx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                self.rx_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                self.rx_sock.bind(("127.0.0.1", rx_port))
                self.rx_sock.setblocking(False)
                self.tx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                self.connected = True
                self.btn_connect.configure(text="Disconnect", bg="#bf3838")
                self.lbl_live.configure(text=f"Listening on UDP {rx_port}...")
                self.root.after(150, self._poll_live)
            except OSError as exc:
                messagebox.showerror("UDP Error", str(exc))
        else:
            self._stop_live()

    def _stop_live(self) -> None:
        self.connected = False
        if self.rx_sock is not None:
            self.rx_sock.close()
            self.rx_sock = None
        if self.tx_sock is not None:
            self.tx_sock.close()
            self.tx_sock = None
        self.btn_connect.configure(text="Connect Live", bg="#2373c7")
        self.lbl_live.configure(text="Disconnected.")

    def _poll_live(self) -> None:
        if not self.connected or self.rx_sock is None:
            return
        got_packet = False
        while True:
            try:
                raw, _ = self.rx_sock.recvfrom(8192)
            except (BlockingIOError, OSError):
                break
            try:
                pkt = json.loads(raw.decode("utf-8"))
            except Exception:
                continue
            self.buf["t"].append(time.perf_counter() - self.t0)
            self.buf["dt"].append(float(pkt.get("dt", 0.033)))
            self.buf["target_speed"].append(float(pkt.get("target_speed_kmh", 0.0)))
            self.buf["actual_speed"].append(float(pkt.get("actual_speed_kmh", 0.0)))
            self.buf["steering"].append(float(pkt.get("steering", 0.0)))
            self.buf["throttle"].append(float(pkt.get("throttle", 0.0)))
            self.buf["lat_err"].append(float(pkt.get("lateral_error", 0.0)))
            self.buf["hdg_err"].append(float(pkt.get("heading_error", 0.0)))
            self.buf["k_lat_term"].append(float(pkt.get("lat_k_lat_term", 0.0)))
            self.buf["k_hdg_term"].append(float(pkt.get("lat_k_hdg_term", 0.0)))
            self.buf["lon_p"].append(float(pkt.get("lon_p", 0.0)))
            self.buf["lon_i"].append(float(pkt.get("lon_i", 0.0)))
            self.buf["lon_d"].append(float(pkt.get("lon_d", 0.0)))
            if self._bo_recording and float(pkt.get("actual_speed_kmh", 0.0)) > 1.5:
                with self._bo_lock:
                    self._bo_samples.append(
                        (
                            float(pkt.get("lateral_error", 0.0)),
                            float(pkt.get("heading_error", 0.0)),
                            float(pkt.get("steering", 0.0)),
                        )
                    )
            got_packet = True

        if got_packet and len(self.buf["t"]) > 1 and self.nb.index(self.nb.select()) == 0:
            self._redraw_live()

        self.root.after(150, self._poll_live)

    def _redraw_live(self) -> None:
        t = list(self.buf["t"])

        self.ln_spd_tgt.set_data(t, list(self.buf["target_speed"]))
        self.ln_spd_act.set_data(t, list(self.buf["actual_speed"]))

        self.ln_err_lat.set_data(t, list(self.buf["lat_err"]))
        self.ln_err_hdg.set_data(t, list(self.buf["hdg_err"]))

        self.ln_lqr_lat.set_data(t, list(self.buf["k_lat_term"]))
        self.ln_lqr_hdg.set_data(t, list(self.buf["k_hdg_term"]))
        self.ln_lqr_str.set_data(t, list(self.buf["steering"]))

        self.ln_lon_p.set_data(t, list(self.buf["lon_p"]))
        self.ln_lon_i.set_data(t, list(self.buf["lon_i"]))
        self.ln_lon_d.set_data(t, list(self.buf["lon_d"]))
        self.ln_lon_thr.set_data(t, list(self.buf["throttle"]))

        for ax in (self.ax_spd, self.ax_err, self.ax_lqr, self.ax_lon):
            ax.relim()
            ax.autoscale_view()

        self.canvas_live.draw_idle()

        dt_tail = list(self.buf["dt"])[-30:]
        hz = 1.0 / max(float(np.mean(dt_tail)), 1e-4)
        lat_rmse = float(np.sqrt(np.mean(np.square(list(self.buf["lat_err"])))))
        self.lbl_live.configure(
            text=f"LIVE | {hz:.1f} Hz | Samples: {len(t)}\nLat RMSE: {lat_rmse:.3f} m | Speed: {self.buf['actual_speed'][-1]:.1f} km/h"
        )

    def _send_gains(self, save_yaml: bool) -> None:
        if not self.connected or self.tx_sock is None:
            self.lbl_live.configure(text="Connect Live first to send gains.")
            return
        try:
            tx_port = int(float(self.vars["tx_port"].get()))
            cmd = {
                "target_speed_kmh": float(self.vars["target_speed"].get()),
                "max_lateral_accel_ms2": float(self.vars["max_lat_accel"].get()),
                "sp_k_e": float(self.vars["k_e"].get()),
                "sp_v_soft": float(self.vars["v_soft"].get()),
                "sp_k_pp": float(self.vars["k_pp"].get()),
                "sp_lookahead_gain": float(self.vars["ld_gain"].get()),
                "input_lpf_hz": float(self.vars["input_lpf"].get()),
                "steer_rate_limit_rad_s": float(self.vars["steer_rate"].get()),
                "lon_kp": float(self.vars["lon_kp"].get()),
                "lon_ki": float(self.vars["lon_ki"].get()),
                "lon_kd": float(self.vars["lon_kd"].get()),
                "save_params": bool(save_yaml),
            }
            self.tx_sock.sendto(json.dumps(cmd).encode("utf-8"), ("127.0.0.1", tx_port))
            msg = f"Applied & saved (port {tx_port})!" if save_yaml else f"Sent live gains to port {tx_port}!"
            self.lbl_live.configure(text=msg)
        except Exception as exc:
            messagebox.showerror("Send Error", str(exc))

    def _auto_tune_lqr(self) -> None:
        import sys
        import threading

        if str(BASE_DIR) not in sys.path:
            sys.path.insert(0, str(BASE_DIR))
        from autotune_stanley import run_bayesian_live_autotune

        self.btn_autotune.configure(state=tk.DISABLED)
        self.lbl_live.configure(text="Starting Live Bayesian Stanley+PP Auto-Tune...")

        def _collect_from_gui_buf(dur_s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            with self._bo_lock:
                self._bo_samples.clear()
                self._bo_recording = True
            time.sleep(dur_s)
            with self._bo_lock:
                self._bo_recording = False
                snap = list(self._bo_samples)
                self._bo_samples.clear()
            if not snap:
                return np.array([]), np.array([]), np.array([])
            arr = np.array(snap, dtype=float)
            return arr[:, 0], arr[:, 1], arr[:, 2]

        collector = _collect_from_gui_buf if self.connected else None

        def _worker() -> None:
            try:
                out = run_bayesian_live_autotune(
                    params_path=PARAMS_PATH,
                    window_s=10.0,
                    settle_s=1.5,
                    n_iters=8,
                    on_progress=lambda msg: self.root.after(0, lambda m=msg: self.lbl_live.configure(text=m)),
                    sample_collector=collector,
                    apply=True,
                )

                def _done() -> None:
                    self.vars["k_e"].set(out["k_e"])
                    self.vars["k_pp"].set(out["k_pp"])
                    self.vars["ld_gain"].set(out["lookahead_gain_s"])
                    self.lbl_live.configure(
                        text=(
                            f"BO Done ({out['iters']} runs):\n"
                            f"k_e={out['k_e']:.2f}, k_pp={out['k_pp']:.2f}, Ld={out['lookahead_gain_s']:.3f}\n"
                            f"J: {out['cur_cost']:.3f} -> {out['best_cost']:.3f} | RMSE={out['best_rmse']:.3f}m"
                        )
                    )
                    self.btn_autotune.configure(state=tk.NORMAL)

                self.root.after(0, _done)
            except Exception as exc:
                def _err(e: Exception = exc) -> None:
                    self.btn_autotune.configure(state=tk.NORMAL)
                    self.lbl_live.configure(text=f"Auto-Tune failed: {e}")
                    messagebox.showerror("Auto-Tune Error", str(e))

                self.root.after(0, _err)

        threading.Thread(target=_worker, daemon=True).start()

    def _clear_live(self) -> None:
        for dq in self.buf.values():
            dq.clear()
        self.t0 = time.perf_counter()
        for ln in (
            self.ln_spd_tgt,
            self.ln_spd_act,
            self.ln_err_lat,
            self.ln_err_hdg,
            self.ln_lqr_lat,
            self.ln_lqr_hdg,
            self.ln_lqr_str,
            self.ln_lon_p,
            self.ln_lon_i,
            self.ln_lon_d,
            self.ln_lon_thr,
        ):
            ln.set_data([], [])
        self.canvas_live.draw_idle()

    def _export_live_csv(self) -> None:
        if not self.buf["t"]:
            self.lbl_live.configure(text="Live buffer is empty.")
            return
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = self.logs_dir / f"lqr_live_{stamp}.csv"
        keys = [
            "dt",
            "target_speed",
            "actual_speed",
            "throttle",
            "steering",
            "lat_err",
            "hdg_err",
            "k_lat_term",
            "k_hdg_term",
            "lon_p",
            "lon_i",
            "lon_d",
        ]
        headers = [
            "dt",
            "target_speed_kmh",
            "actual_speed_kmh",
            "throttle",
            "steering",
            "lateral_error",
            "heading_error",
            "lat_k_lat_term",
            "lat_k_hdg_term",
            "lon_p",
            "lon_i",
            "lon_d",
        ]
        with out.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(headers)
            for row in zip(*(self.buf[k] for k in keys)):
                w.writerow(row)
        self._refresh_logs()
        self.lbl_live.configure(text=f"Exported: {out.name}")

    def _refresh_logs(self) -> None:
        self.listbox.delete(0, tk.END)
        if not self.logs_dir.exists():
            return
        files = sorted(
            (p for p in self.logs_dir.glob("*.csv") if p.stat().st_size > 120),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for p in files:
            self.listbox.insert(tk.END, p.name)
        for i in range(min(3, len(files))):
            self.listbox.selection_set(i)

    def _pick_folder(self) -> None:
        chosen = filedialog.askdirectory(initialdir=str(self.logs_dir))
        if chosen:
            self.logs_dir = Path(chosen)
            self._refresh_logs()

    def _reset_step_plots(self) -> None:
        self.ax_cmp_lat.cla()
        self.ax_cmp_spd.cla()
        self.ax_cmp_lat.grid(True)
        self.ax_cmp_spd.grid(True)
        self.canvas_step.draw_idle()

    def _read_csv_cols(self, path: Path) -> Dict[str, np.ndarray]:
        cols: Dict[str, List[float]] = {}
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                for k, v in row.items():
                    try:
                        cols.setdefault(k, []).append(float(v))
                    except (TypeError, ValueError):
                        pass
        return {k: np.asarray(v, dtype=float) for k, v in cols.items()}

    def _run_step_analysis(self) -> None:
        sel = [self.listbox.get(i) for i in self.listbox.curselection()][:10]
        if not sel:
            self.lbl_step.configure(text="Select at least 1 CSV file.")
            return
        self._reset_step_plots()
        win_ms = float(self.var_win_ms.get())
        reg = float(self.var_reg.get())

        for fname in sel:
            data = self._read_csv_cols(self.logs_dir / fname)
            if "dt" not in data or len(data["dt"]) < 10:
                continue
            t = np.cumsum(data["dt"]) - data["dt"][0]
            fs = 1.0 / max(float(np.mean(data["dt"])), 1e-4)
            if "lateral_error" in data:
                lat = data["lateral_error"]
                rmse = float(np.sqrt(np.mean(lat ** 2)))
                self.ax_cmp_lat.plot(t, lat, linewidth=1.3, label=f"{fname} (RMSE={rmse:.3f}m)")
            if "target_speed_kmh" in data and "actual_speed_kmh" in data:
                t_ms, sr, nw = wiener_step_deconv(
                    data["target_speed_kmh"], data["actual_speed_kmh"], fs, win_ms, reg
                )
                if len(t_ms) > 0:
                    self.ax_cmp_spd.plot(t_ms, sr, linewidth=1.5, label=f"{fname} (n={nw})")

        self.ax_cmp_lat.axhline(0.0, color="k", linestyle="--", linewidth=0.9)
        self.ax_cmp_lat.set_title("Lateral Error Comparison (m)")
        self.ax_cmp_lat.set_xlabel("Time (s)")
        self.ax_cmp_lat.legend(loc="best", fontsize=8)

        self.ax_cmp_spd.axhline(1.0, color="k", linestyle="--", linewidth=0.9)
        self.ax_cmp_spd.set_title("Speed Step Response (Wiener Deconvolution)")
        self.ax_cmp_spd.set_xlabel("Time (ms)")
        self.ax_cmp_spd.legend(loc="best", fontsize=8)

        self.canvas_step.draw_idle()
        self.lbl_step.configure(text=f"Analyzed {len(sel)} log(s).")

    def _run_fft(self) -> None:
        indices = self.listbox.curselection()
        if not indices:
            self.lbl_fft.configure(text="Select a log in Tab 2 first.")
            return
        fname = self.listbox.get(indices[0])
        data = self._read_csv_cols(self.logs_dir / fname)
        sig = self.var_fft_sig.get()
        if sig not in data or len(data[sig]) < 16 or "dt" not in data:
            self.lbl_fft.configure(text=f"Signal {sig} unavailable.")
            return
        x = data[sig]
        fs = 1.0 / max(float(np.mean(data["dt"])), 1e-4)
        n = len(x)
        win = np.hanning(n)
        spec = np.fft.rfft((x - np.mean(x)) * win)
        freqs = np.fft.rfftfreq(n, d=1.0 / fs)
        mags = (2.0 / max(np.sum(win), 1e-6)) * np.abs(spec)

        self.ax_fft.cla()
        self.ax_fft.plot(freqs, mags, "b", linewidth=1.4)
        self.ax_fft.set_title(f"FFT Amplitude Spectrum: {sig} ({fname})")
        self.ax_fft.set_xlabel("Frequency (Hz)")
        self.ax_fft.set_ylabel("Magnitude")
        self.ax_fft.set_xlim(0.0, fs / 2.0)
        self.ax_fft.grid(True)
        self.canvas_fft.draw_idle()
        self.lbl_fft.configure(text=f"Analyzed {fname} @ {fs:.1f} Hz")

    def _on_close(self) -> None:
        self._stop_live()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    PIDToolboxApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
