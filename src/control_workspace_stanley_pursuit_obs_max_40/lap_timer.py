"""Lightweight OpenCV Lap Timer window with mouse buttons & hotkeys."""

from __future__ import annotations

import time
from typing import List, Optional

import cv2
import numpy as np


def _fmt_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    mins = int(sec // 60)
    rem = sec - mins * 60.0
    return f"{mins:02d}:{rem:05.2f}"


class LapTimerWindow:
    """Non-blocking OpenCV stopwatch for timing full race laps."""

    def __init__(self, win_name: str = "Lap Timer") -> None:
        self.win_name = win_name
        self.running = False
        self.auto_started = False
        self._lap_start: float = time.perf_counter()
        self._elapsed_paused: float = 0.0
        self.laps: List[float] = []
        self._initialized = False

        # Button rects: (x0, y0, x1, y1)
        self._btn_start = (14, 188, 126, 224)
        self._btn_lap = (136, 188, 248, 224)
        self._btn_reset = (258, 188, 366, 224)

    def _init_window(self) -> None:
        if self._initialized:
            return
        cv2.namedWindow(self.win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_name, 380, 240)
        cv2.setMouseCallback(self.win_name, self._on_mouse)
        self._initialized = True

    @staticmethod
    def _in_rect(x: int, y: int, rect: tuple[int, int, int, int]) -> bool:
        return rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]

    def _on_mouse(self, event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if self._in_rect(x, y, self._btn_start):
            self.toggle()
        elif self._in_rect(x, y, self._btn_lap):
            self.record_lap()
        elif self._in_rect(x, y, self._btn_reset):
            self.reset()

    def current_elapsed(self) -> float:
        if self.running:
            return self._elapsed_paused + (time.perf_counter() - self._lap_start)
        return self._elapsed_paused

    def toggle(self) -> None:
        now = time.perf_counter()
        if self.running:
            self._elapsed_paused += now - self._lap_start
            self.running = False
        else:
            self._lap_start = now
            self.running = True
            self.auto_started = True

    def record_lap(self) -> None:
        t = self.current_elapsed()
        if t > 0.5:
            self.laps.append(t)
        self._elapsed_paused = 0.0
        self._lap_start = time.perf_counter()

    def reset(self) -> None:
        self.running = False
        self.auto_started = False
        self._elapsed_paused = 0.0
        self._lap_start = time.perf_counter()
        self.laps.clear()

    def update(self, speed_kmh: float, key: Optional[int] = None) -> None:
        self._init_window()
        if not self.auto_started and speed_kmh > 2.0:
            self.running = True
            self.auto_started = True
            self._lap_start = time.perf_counter()
            self._elapsed_paused = 0.0

        if key is not None:
            if key == 32:  # Space
                self.toggle()
            elif key in (ord("l"), ord("L")):
                self.record_lap()
            elif key in (ord("r"), ord("R")):
                self.reset()

        canvas = np.full((240, 380, 3), (20, 24, 34), dtype=np.uint8)
        cur = self.current_elapsed()
        best = min(self.laps) if self.laps else None
        last = self.laps[-1] if self.laps else None

        cv2.putText(canvas, f"LAP {len(self.laps) + 1}", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (140, 210, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"Speed: {speed_kmh:4.1f} km/h", (210, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (220, 220, 220), 1, cv2.LINE_AA)

        timer_col = (60, 245, 130) if self.running else (0, 200, 255)
        cv2.putText(canvas, _fmt_time(cur), (45, 92), cv2.FONT_HERSHEY_SIMPLEX, 1.85, timer_col, 3, cv2.LINE_AA)

        best_txt = f"Best: {_fmt_time(best)}" if best is not None else "Best: --:--.--"
        last_txt = f"Last: {_fmt_time(last)}" if last is not None else "Last: --:--.--"
        cv2.putText(canvas, best_txt, (18, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (120, 255, 160), 1, cv2.LINE_AA)
        cv2.putText(canvas, last_txt, (200, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (230, 230, 230), 1, cv2.LINE_AA)

        if self.laps:
            recent = " | ".join(f"L{i+1}:{_fmt_time(t)}" for i, t in enumerate(self.laps[-3:]))
            cv2.putText(canvas, recent, (18, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (175, 185, 205), 1, cv2.LINE_AA)
        else:
            cv2.putText(canvas, "Keys: [SPACE] Start/Pause  [L] Lap  [R] Reset", (18, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (175, 185, 205), 1, cv2.LINE_AA)

        # Draw clickable buttons
        start_lbl = "Pause" if self.running else "Start"
        start_bg = (45, 135, 70) if not self.running else (40, 120, 190)
        for rect, lbl, bg in (
            (self._btn_start, start_lbl, start_bg),
            (self._btn_lap, "Lap [L]", (170, 105, 35)),
            (self._btn_reset, "Reset [R]", (60, 60, 165)),
        ):
            cv2.rectangle(canvas, (rect[0], rect[1]), (rect[2], rect[3]), bg, -1)
            cv2.putText(canvas, lbl, (rect[0] + 18, rect[1] + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow(self.win_name, canvas)
