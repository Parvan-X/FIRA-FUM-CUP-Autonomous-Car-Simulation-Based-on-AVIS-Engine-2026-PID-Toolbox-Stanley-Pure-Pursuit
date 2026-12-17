"""Live Bayesian Optimization (GP + Expected Improvement) Auto-Tuner for Stanley + Pure Pursuit.

Tunes theta = (k_e, k_pp, lookahead_gain_s) on live closed-loop AVIS runs via
live_bridge UDP telemetry, using curve-invariant lateral tracking + smoothness cost.

Usage:
    python autotune_stanley.py --window 10 --iters 8 --apply
"""

from __future__ import annotations

import argparse
import json
import socket
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import yaml
from scipy.stats import norm

BASE_DIR = Path(__file__).resolve().parent

BOUNDS = np.array(
    [
        [0.5, 3.5],    # k_e (Stanley cross-track gain)
        [0.5, 2.0],    # k_pp (Pure Pursuit heading gain)
        [0.05, 0.30],  # lookahead_gain_s
    ],
    dtype=float,
)


def compute_empirical_cost(
    lat_errs: np.ndarray,
    hdg_errs: np.ndarray,
    steers: np.ndarray,
) -> Tuple[float, Dict[str, float]]:
    """Empirical closed-loop cost emphasizing curve tracking & steering smoothness."""
    if len(lat_errs) < 10:
        return 1e6, {"lat_rmse": 9.9, "curve_rmse": 9.9, "max_lat": 9.9, "jerk": 99.9}

    curve_mask = (np.abs(hdg_errs) > 0.04) | (np.abs(steers) > 8.0)
    u_norm = steers / 100.0
    du = np.diff(steers)
    u_mse = float(np.mean(u_norm ** 2))
    jerk_mse = float(np.mean(du ** 2)) if len(du) > 0 else 0.0

    if np.sum(curve_mask) >= 15:
        lat_c = lat_errs[curve_mask]
        hdg_c = hdg_errs[curve_mask]
        lat_mse = float(np.mean(lat_c ** 2))
        hdg_mse = float(np.mean(hdg_c ** 2))
        max_lat_sq = float(np.max(np.abs(lat_c)) ** 2)
        curve_rmse = float(np.sqrt(lat_mse))
        cost = 0.35 * (lat_mse / max(hdg_mse, 0.004)) + 0.10 * (max_lat_sq / max(hdg_mse, 0.004)) + 0.8 * u_mse + 0.06 * jerk_mse
    else:
        lat_mse = float(np.mean(lat_errs ** 2))
        max_lat_sq = float(np.max(np.abs(lat_errs)) ** 2)
        curve_rmse = float(np.sqrt(lat_mse))
        cost = 10.0 * lat_mse + 3.0 * max_lat_sq + 0.8 * u_mse + 0.06 * jerk_mse

    metrics = {
        "lat_rmse": float(np.sqrt(np.mean(lat_errs ** 2))),
        "curve_rmse": curve_rmse,
        "max_lat": float(np.max(np.abs(lat_errs))),
        "jerk": float(np.sqrt(jerk_mse)),
    }
    return float(cost), metrics


class _GaussianProcessBO:
    """Compact RBF-kernel Gaussian Process + Expected Improvement acquisition."""

    def __init__(self, lengthscale: float = 0.28, noise_var: float = 1e-3) -> None:
        self.lengthscale = float(lengthscale)
        self.noise_var = float(noise_var)
        self.X: List[np.ndarray] = []
        self.y: List[float] = []

    @staticmethod
    def _to_unit(theta: np.ndarray) -> np.ndarray:
        return (theta - BOUNDS[:, 0]) / (BOUNDS[:, 1] - BOUNDS[:, 0])

    @staticmethod
    def _from_unit(u: np.ndarray) -> np.ndarray:
        return BOUNDS[:, 0] + u * (BOUNDS[:, 1] - BOUNDS[:, 0])

    def _kernel(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        d2 = np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=2)
        return np.exp(-0.5 * d2 / (self.lengthscale ** 2))

    def observe(self, theta: np.ndarray, cost: float) -> None:
        self.X.append(self._to_unit(np.asarray(theta, dtype=float)))
        self.y.append(float(cost))

    def suggest_next(self, rng: np.random.Generator, n_cand: int = 1200) -> np.ndarray:
        if len(self.X) < 3:
            pts = np.array([[0.25, 0.35, 0.55], [0.65, 0.55, 0.25], [0.45, 0.70, 0.45]])
            return self._from_unit(pts[len(self.X)])

        X_train = np.vstack(self.X)
        y_raw = np.array(self.y, dtype=float)
        y_mean = float(np.mean(y_raw))
        y_std = max(float(np.std(y_raw)), 1e-6)
        y_norm = (y_raw - y_mean) / y_std

        K = self._kernel(X_train, X_train) + self.noise_var * np.eye(len(X_train))
        K_inv = np.linalg.inv(K)
        alpha = K_inv @ y_norm

        C = rng.uniform(0.05, 0.95, size=(n_cand, 3))
        Ks = self._kernel(C, X_train)
        mu = Ks @ alpha
        var = np.maximum(1.0 - np.sum((Ks @ K_inv) * Ks, axis=1), 1e-9)
        sigma = np.sqrt(var)

        best_y = float(np.min(y_norm))
        imp = best_y - mu - 0.01
        z = imp / sigma
        ei = imp * norm.cdf(z) + sigma * norm.pdf(z)
        return self._from_unit(C[int(np.argmax(ei))])


def _send_sp_cmd(
    tx_sock: socket.socket,
    tx_port: int,
    k_e: float,
    k_pp: float,
    ld_gain: float,
    save_params: bool = False,
) -> None:
    cmd = {
        "sp_k_e": float(k_e),
        "sp_k_pp": float(k_pp),
        "sp_lookahead_gain": float(ld_gain),
        "save_params": bool(save_params),
    }
    tx_sock.sendto(json.dumps(cmd).encode("utf-8"), ("127.0.0.1", tx_port))


def run_bayesian_live_autotune(
    params_path: Path,
    window_s: float = 10.0,
    settle_s: float = 1.5,
    n_iters: int = 8,
    on_progress: Optional[Callable[[str], None]] = None,
    sample_collector: Optional[Callable[[float], Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    apply: bool = True,
) -> Dict[str, object]:
    """Run live closed-loop Bayesian Optimization for Stanley + Pure Pursuit."""
    params = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    lb_cfg = params.get("live_bridge", {})
    rx_port = int(lb_cfg.get("telemetry_port", 25010))
    tx_port = int(lb_cfg.get("command_port", 25011))

    sp_cfg = params.get("stanley_pursuit", {})
    cur_theta = np.array(
        [
            float(sp_cfg.get("k_e", 1.6)),
            float(sp_cfg.get("k_pp", 1.0)),
            float(sp_cfg.get("lookahead_gain_s", 0.14)),
        ],
        dtype=float,
    )

    tx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx_sock: Optional[socket.socket] = None
    if sample_collector is None:
        rx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        rx_sock.bind(("127.0.0.1", rx_port))
        rx_sock.settimeout(0.2)

    def _collect_window(dur_s: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if sample_collector is not None:
            return sample_collector(dur_s)
        assert rx_sock is not None
        while True:
            try:
                rx_sock.recvfrom(8192)
            except OSError:
                break
        lats, hdgs, steers = [], [], []
        deadline = time.perf_counter() + dur_s
        while time.perf_counter() < deadline:
            try:
                raw, _ = rx_sock.recvfrom(8192)
                pkt = json.loads(raw.decode("utf-8"))
                if float(pkt.get("actual_speed_kmh", 0.0)) > 1.5:
                    lats.append(float(pkt["lateral_error"]))
                    hdgs.append(float(pkt["heading_error"]))
                    steers.append(float(pkt["steering"]))
            except OSError:
                continue
        return (
            np.array(lats, dtype=float),
            np.array(hdgs, dtype=float),
            np.array(steers, dtype=float),
        )

    gp = _GaussianProcessBO()
    rng = np.random.default_rng(42)
    history: List[Tuple[np.ndarray, float, Dict[str, float]]] = []

    try:
        for i in range(max(4, int(n_iters))):
            theta = cur_theta.copy() if i == 0 else gp.suggest_next(rng)
            k_e, k_pp, ld_gain = round(float(theta[0]), 2), round(float(theta[1]), 2), round(float(theta[2]), 3)
            _send_sp_cmd(tx_sock, tx_port, k_e, k_pp, ld_gain, save_params=False)
            if on_progress:
                on_progress(f"BO Iter {i + 1}/{n_iters}: k_e={k_e:.2f}, k_pp={k_pp:.2f}, Ld_gain={ld_gain:.3f}...")

            time.sleep(max(0.2, float(settle_s)))
            lats, hdgs, steers = _collect_window(float(window_s))
            if len(lats) < 10:
                raise TimeoutError(
                    f"No live telemetry from AVIS on UDP {rx_port}. Start 'python main.py --drive' first."
                )

            cost, metrics = compute_empirical_cost(lats, hdgs, steers)
            gp.observe(np.array([k_e, k_pp, ld_gain]), cost)
            history.append((np.array([k_e, k_pp, ld_gain]), cost, metrics))
            if on_progress:
                on_progress(
                    f"Iter {i + 1}/{n_iters} -> J={cost:.3f} | RMSE={metrics['lat_rmse']:.3f}m | Jerk={metrics['jerk']:.2f}"
                )

        best_theta, best_cost, best_metrics = min(history, key=lambda item: item[1])
        best_ke, best_kpp, best_ld = round(float(best_theta[0]), 2), round(float(best_theta[1]), 2), round(float(best_theta[2]), 3)
        _send_sp_cmd(tx_sock, tx_port, best_ke, best_kpp, best_ld, save_params=False)

        if apply:
            params.setdefault("stanley_pursuit", {})
            params["stanley_pursuit"]["k_e"] = best_ke
            params["stanley_pursuit"]["k_pp"] = best_kpp
            params["stanley_pursuit"]["lookahead_gain_s"] = best_ld
            params_path.write_text(yaml.safe_dump(params, sort_keys=False), encoding="utf-8")

        return {
            "k_e": best_ke,
            "k_pp": best_kpp,
            "lookahead_gain_s": best_ld,
            "best_cost": best_cost,
            "best_rmse": best_metrics["lat_rmse"],
            "best_jerk": best_metrics["jerk"],
            "cur_cost": history[0][1],
            "cur_rmse": history[0][2]["lat_rmse"],
            "iters": len(history),
        }
    finally:
        tx_sock.close()
        if rx_sock is not None:
            rx_sock.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Bayesian Optimization Auto-Tuner for Stanley + Pure Pursuit.")
    parser.add_argument("--params", type=Path, default=BASE_DIR / "params.yaml")
    parser.add_argument("--window", type=float, default=10.0, help="Seconds per live evaluation.")
    parser.add_argument("--settle", type=float, default=1.5, help="Settle seconds before recording.")
    parser.add_argument("--iters", type=int, default=8, help="Number of Bayesian Optimization trials.")
    parser.add_argument("--apply", action="store_true", help="Save best gains to params.yaml.")
    args = parser.parse_args()

    out = run_bayesian_live_autotune(
        params_path=args.params,
        window_s=args.window,
        settle_s=args.settle,
        n_iters=args.iters,
        on_progress=lambda msg: print(f"[bo-sp] {msg}"),
        apply=args.apply,
    )
    print(
        f"[bo-sp] BEST ({out['iters']} live runs): "
        f"k_e={out['k_e']:.2f}, k_pp={out['k_pp']:.2f}, Ld_gain={out['lookahead_gain_s']:.3f} | "
        f"J: {out['cur_cost']:.3f} -> {out['best_cost']:.3f} | RMSE={out['best_rmse']:.3f}m"
    )


if __name__ == "__main__":
    main()
