"""Live HSV & Search-Strip Debug Viewer for AVIS Engine (or static image).

Displays 5 synchronized views in HSV color space with live trackbars:
    1. Camera + Search Strip ROI
    2. Hue (H)
    3. Saturation (S)
    4. Value (V)
    5. Yellow Mask + Vertical-only filter (ex-vertical)

Usage:
    python hsv_debug_viewer.py              # Live from AVIS Engine (127.0.0.1:25001)
    python hsv_debug_viewer.py --separate   # Open 5 separate OpenCV windows
    python hsv_debug_viewer.py --image frame.jpg
"""

from __future__ import annotations

import argparse
import threading
from pathlib import Path

import cv2
import numpy as np

from api import Car, DEFAULT_HOST, DEFAULT_PORT, DEFAULT_TIMEOUT


def _nothing(_: int) -> None:
    return


def _make_panel(img: np.ndarray, title: str, size: tuple[int, int] = (420, 260)) -> np.ndarray:
    if img.ndim == 2:
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        bgr = img.copy()
    resized = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
    cv2.rectangle(resized, (0, 0), (size[0], 24), (20, 24, 34), -1)
    cv2.putText(resized, title, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 255, 60), 1, cv2.LINE_AA)
    return resized


def build_views(
    frame: np.ndarray,
    h_min: int,
    h_max: int,
    s_min: int,
    s_max: int,
    v_min: int,
    v_max: int,
    strip_top_pct: int,
    strip_bot_pct: int,
) -> dict[str, np.ndarray]:
    """Compute the 5 HSV debug views from one BGR frame."""
    h, w = frame.shape[:2]
    y0 = max(0, min(h - 2, int(h * (strip_top_pct / 100.0))))
    y1 = max(y0 + 1, min(h, int(h * (strip_bot_pct / 100.0))))

    # 1. Camera + Search Strip overlay
    cam_strip = frame.copy()
    dimmed = (cam_strip.astype(np.float32) * 0.35).astype(np.uint8)
    dimmed[y0:y1, :] = cam_strip[y0:y1, :]
    cv2.rectangle(dimmed, (0, y0), (w - 1, y1 - 1), (0, 255, 180), 2)

    # Convert to HSV color space
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)

    # 2. Hue (scaled 0..179 -> 0..255 for clear visual contrast)
    h_vis = cv2.applyColorMap(((h_ch.astype(np.float32) / 179.0) * 255.0).astype(np.uint8), cv2.COLORMAP_HSV)

    # 3. Saturation & 4. Value
    s_vis = s_ch
    v_vis = v_ch

    # 5. Yellow Mask inside Search Strip + ex-vertical (keep vertical lane edges, suppress horizontal bars)
    strip_mask = np.zeros((h, w), dtype=np.uint8)
    strip_mask[y0:y1, :] = 255

    yellow_mask = cv2.inRange(hsv, (h_min, s_min, v_min), (h_max, s_max, v_max))
    yellow_strip = cv2.bitwise_and(yellow_mask, strip_mask)

    # Ex-vertical filter: emphasize vertical / steep structures using horizontal Sobel + vertical morph
    sobel_x = np.abs(cv2.Sobel(yellow_strip, cv2.CV_32F, 1, 0, ksize=3))
    sobel_y = np.abs(cv2.Sobel(yellow_strip, cv2.CV_32F, 0, 1, ksize=3))
    vert_edges = ((sobel_x > sobel_y * 0.8) & (sobel_x > 20)).astype(np.uint8) * 255
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 9))
    yellow_vert = cv2.morphologyEx(yellow_strip, cv2.MORPH_OPEN, vert_kernel)
    ex_vertical = cv2.bitwise_or(yellow_vert, cv2.bitwise_and(yellow_strip, vert_edges))

    return {
        "1_camera_strip": dimmed,
        "2_hue": h_vis,
        "3_saturation": s_vis,
        "4_value": v_vis,
        "5_yellow_ex_vertical": ex_vertical,
    }


def _make_status_canvas(title: str, subtitle: str, size: tuple[int, int] = (1260, 520)) -> np.ndarray:
    canvas = np.full((size[1], size[0], 3), (20, 24, 34), dtype=np.uint8)
    cv2.putText(canvas, title, (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (120, 220, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, subtitle, (40, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "Keys: [p] Print HSV values   |   [q] / [ESC] Quit",
        (40, 230),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (235, 255, 60),
        1,
        cv2.LINE_AA,
    )
    return canvas


class HSVLiveViewer:
    """Reusable OpenCV HSV + Search Strip viewer (can be driven by main.py or standalone)."""

    def __init__(self, separate: bool = False) -> None:
        self.separate = separate
        self.main_win = "AVIS HSV & Search Strip Viewer"
        self.ctrl_win = "HSV Controls" if separate else self.main_win
        self._initialized = False

    def init_windows(self) -> None:
        if self._initialized:
            return
        cv2.namedWindow(self.ctrl_win, cv2.WINDOW_NORMAL)
        if self.separate:
            cv2.resizeWindow(self.ctrl_win, 460, 260)
        else:
            cv2.resizeWindow(self.ctrl_win, 1260, 680)
        cv2.createTrackbar("H_min", self.ctrl_win, 15, 179, _nothing)
        cv2.createTrackbar("H_max", self.ctrl_win, 38, 179, _nothing)
        cv2.createTrackbar("S_min", self.ctrl_win, 70, 255, _nothing)
        cv2.createTrackbar("S_max", self.ctrl_win, 255, 255, _nothing)
        cv2.createTrackbar("V_min", self.ctrl_win, 105, 255, _nothing)
        cv2.createTrackbar("V_max", self.ctrl_win, 255, 255, _nothing)
        cv2.createTrackbar("Strip_Top%", self.ctrl_win, 45, 95, _nothing)
        cv2.createTrackbar("Strip_Bot%", self.ctrl_win, 78, 100, _nothing)
        self._initialized = True

    def read_trackbars(self) -> tuple[int, int, int, int, int, int, int, int]:
        self.init_windows()
        h_min = cv2.getTrackbarPos("H_min", self.ctrl_win)
        h_max = max(h_min, cv2.getTrackbarPos("H_max", self.ctrl_win))
        s_min = cv2.getTrackbarPos("S_min", self.ctrl_win)
        s_max = max(s_min, cv2.getTrackbarPos("S_max", self.ctrl_win))
        v_min = cv2.getTrackbarPos("V_min", self.ctrl_win)
        v_max = max(v_min, cv2.getTrackbarPos("V_max", self.ctrl_win))
        s_top = cv2.getTrackbarPos("Strip_Top%", self.ctrl_win)
        s_bot = max(s_top + 2, cv2.getTrackbarPos("Strip_Bot%", self.ctrl_win))
        return h_min, h_max, s_min, s_max, v_min, v_max, s_top, s_bot

    def show_waiting(self, cur_status: str) -> int:
        self.init_windows()
        waiting_img = _make_status_canvas("Waiting for AVIS camera frame...", cur_status)
        cv2.imshow(self.ctrl_win, waiting_img)
        return cv2.waitKey(30) & 0xFF

    def update(self, frame: np.ndarray, wait_ms: int = 1) -> bool:
        """Render the 5 HSV views for `frame`. Returns False if user pressed q/ESC."""
        h_min, h_max, s_min, s_max, v_min, v_max, s_top, s_bot = self.read_trackbars()
        views = build_views(frame, h_min, h_max, s_min, s_max, v_min, v_max, s_top, s_bot)

        if self.separate:
            cv2.imshow(
                self.ctrl_win,
                _make_status_canvas(
                    "HSV Controls Active",
                    f"HSV: ({h_min},{s_min},{v_min}) - ({h_max},{s_max},{v_max}) | Strip: {s_top}%..{s_bot}%",
                    size=(460, 140),
                ),
            )
            cv2.imshow("1. Camera / Search Strip", views["1_camera_strip"])
            cv2.imshow("2. Hue (H)", views["2_hue"])
            cv2.imshow("3. Saturation (S)", views["3_saturation"])
            cv2.imshow("4. Value (V)", views["4_value"])
            cv2.imshow("5. Yellow Mask / Ex-Vertical", views["5_yellow_ex_vertical"])
        else:
            p1 = _make_panel(views["1_camera_strip"], "1. Camera / Search Strip")
            p2 = _make_panel(views["2_hue"], "2. Hue (H)")
            p3 = _make_panel(views["3_saturation"], "3. Saturation (S)")
            p4 = _make_panel(views["4_value"], "4. Value (V)")
            p5 = _make_panel(views["5_yellow_ex_vertical"], "5. Yellow Mask / Ex-Vertical")
            p6 = np.full_like(p1, (20, 24, 34))
            cv2.putText(
                p6,
                f"HSV: ({h_min},{s_min},{v_min}) - ({h_max},{s_max},{v_max})",
                (18, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (120, 220, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                p6,
                f"Strip: {s_top}% .. {s_bot}%  |  [p]=Print  [q]=Quit",
                (18, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (235, 255, 60),
                1,
                cv2.LINE_AA,
            )
            grid = np.vstack([np.hstack([p1, p2, p3]), np.hstack([p4, p5, p6])])
            cv2.imshow(self.main_win, grid)

        key = cv2.waitKey(wait_ms) & 0xFF
        if key in (27, ord("q")):
            return False
        if key == ord("p"):
            print(
                f"HSV_LOWER=({h_min}, {s_min}, {v_min})  "
                f"HSV_UPPER=({h_max}, {s_max}, {v_max})  "
                f"STRIP=({s_top}%, {s_bot}%)"
            )
        return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Live HSV & Yellow Ex-Vertical Debug Viewer")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--image", type=Path, default=None, help="Optional static image path instead of AVIS.")
    parser.add_argument("--separate", action="store_true", help="Open 5 separate OpenCV windows.")
    args = parser.parse_args()

    viewer = HSVLiveViewer(separate=args.separate)
    viewer.init_windows()

    car: Car | None = None
    latest_frame: list[np.ndarray | None] = [None]
    status_text: list[str] = ["Initializing..."]
    stop_event = threading.Event()
    frame_lock = threading.Lock()

    if args.image is not None:
        img = cv2.imread(str(args.image))
        if img is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
        latest_frame[0] = img
        status_text[0] = f"Loaded image: {args.image}"
    else:
        car = Car()
        car.connect(server=args.host, port=args.port, timeout=args.timeout)
        status_text[0] = f"Connected to {args.host}:{args.port}. Waiting for first camera frame..."
        print(f"[hsv_viewer] Connected to AVIS at {args.host}:{args.port}. Press 'p' to print HSV, 'q'/ESC to quit.")

        def _grab_loop() -> None:
            assert car is not None
            frames_ok = 0
            while not stop_event.is_set():
                try:
                    car.setControls(0, 0)
                    if car.getData():
                        img = car.getImage()
                        if img is not None:
                            frames_ok += 1
                            with frame_lock:
                                latest_frame[0] = img
                                status_text[0] = f"Live ({frames_ok} frames)"
                        else:
                            with frame_lock:
                                status_text[0] = f"Connected, packet received but image=None ({car.last_error or 'no detail'})"
                    else:
                        with frame_lock:
                            status_text[0] = f"getData() returned False ({car.last_error or 'waiting for <EOF>'})"
                except Exception as exc:
                    with frame_lock:
                        status_text[0] = f"AVIS read error: {exc}"
                    stop_event.wait(0.1)

        threading.Thread(target=_grab_loop, daemon=True).start()

    try:
        while True:
            with frame_lock:
                frame = latest_frame[0]
                cur_status = status_text[0]

            if frame is None:
                if viewer.show_waiting(cur_status) in (27, ord("q")):
                    break
                continue

            if not viewer.update(frame, wait_ms=30):
                break
    finally:
        stop_event.set()
        if car is not None:
            car.disconnect()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
