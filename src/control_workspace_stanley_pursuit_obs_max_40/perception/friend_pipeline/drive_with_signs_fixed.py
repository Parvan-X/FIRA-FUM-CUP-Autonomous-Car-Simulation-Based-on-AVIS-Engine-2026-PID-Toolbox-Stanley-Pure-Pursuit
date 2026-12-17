import avisengine
import cv2
import numpy as np
import time
import os
import torch
from sign_model import TrafficSignCNN, preprocess

# NEW: obstacle CNN (optional - the driver works without it)
try:
    from obstacle_model import load_obstacle_model, predict_obstacle
except Exception as _obs_err:                            # pragma: no cover
    load_obstacle_model = predict_obstacle = None
    _OBS_IMPORT_ERROR = _obs_err

# --- Configuration ---
IP = "127.0.0.1"
PORT = 25001
TARGET_SPEED = 60      # cruising speed (-100..100)
STEER_GAIN = 24        # how strongly the car reacts to lane offset
MAX_STEER = 100

# --- Turning behaviour ---
TURN_TRIGGER_H = 0.10   # sign height / frame height at which the manoeuvre starts (bigger = later)
TURN_LOST_DELAY = 0.4   # if the sign leaves the view, start the manoeuvre after this many seconds
TURN_STEER = 60         # steering during a turn (positive = right). Flip sign if car turns the wrong way
TURN_SPEED = 30         # speed during the manoeuvre
TURN_DURATION = 2.0     # seconds of forced steering for left/right
STRAIGHT_DURATION = 1.5 # seconds of straight driving for 'ahead only'
PENDING_TIMEOUT = 8.0   # forget a sign if the manoeuvre did not start in this time


# ---------------- Lane detection (from the notebook) ----------------
def canny_edge(image):
    """Gray -> Gaussian blur -> Canny."""
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    return cv2.Canny(blur, 50, 150)


def reg_of_interest(image):
    """Mask everything except a triangle in front of the car.
    The polygon is relative to the frame size so it works at any resolution."""
    h, w = image.shape[:2]
    polygons = np.array([[(int(0.05 * w), h),
                          (int(0.95 * w), h),
                          (int(0.50 * w), int(0.45 * h))]], dtype=np.int32)
    mask = np.zeros_like(image)
    cv2.fillPoly(mask, polygons, 255)
    return cv2.bitwise_and(image, mask)


def show_lines(image, lines):
    """Draw detected lines on a black image of the same size."""
    lines_image = np.zeros_like(image)
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = np.array(line).reshape(4).astype(int)
            cv2.line(lines_image, (x1, y1), (x2, y2), (255, 0, 0), 10)
    return lines_image


# ---------------- Bird's-eye view (used ONLY for lane detection / steering) ----------------
BEV_SRC_FRAC = ((0.30, 0.45), (0.72, 0.45), (0.90, 0.74), (0.10, 0.74))   # TL, TR, BR, BL (fractions of w, h); bottom stays ABOVE the car hood
BEV_W_FRAC, BEV_H_FRAC = 0.80, 0.40    # BEV image size as a fraction of the frame (~ the source quad's own size)


def bev_size(frame):
    h, w = frame.shape[:2]
    return max(1, int(BEV_W_FRAC * w)), max(1, int(BEV_H_FRAC * h))


def birdseye(frame):
    """Warp a COPY of the frame to a top-down view. Returns (bev, (bev_w, bev_h), M)."""
    h, w = frame.shape[:2]
    bw, bh = bev_size(frame)
    src = np.float32([(fx * w, fy * h) for fx, fy in BEV_SRC_FRAC])
    dst = np.float32([(0, 0), (bw - 1, 0), (bw - 1, bh - 1), (0, bh - 1)])
    M = cv2.getPerspectiveTransform(src, dst)
    bev = cv2.warpPerspective(frame, M, (bw, bh), flags=cv2.INTER_LINEAR)
    return bev, (bw, bh), M


def lines_to_frame(lines, M):
    """Map BEV line endpoints back to original-frame pixels (for drawing only)."""
    if len(lines) == 0:
        return []
    Minv = np.linalg.inv(M)
    pts = np.float32([[l[0], l[1]] for l in lines] + [[l[2], l[3]] for l in lines]).reshape(-1, 1, 2)
    out = cv2.perspectiveTransform(pts, Minv).reshape(-1, 2)
    n = len(lines)
    return [np.array([out[i][0], out[i][1], out[n + i][0], out[n + i][1]]) for i in range(n)]


def make_coordinates(image, params):
    """In the BEV lanes are near-vertical, so the fit is x = m*y + c."""
    m, c = params
    y1 = image.shape[0]
    y2 = int(y1 * 0.6)
    return np.array([int(m * y1 + c), y1, int(m * y2 + c), y2])


# Lane-line plausibility gate (used by average_lines) to reject high-contrast
# shoulder/dirt-boundary segments that would otherwise be averaged in as a
# real lane edge after an avoidance maneuver shifts the car toward the edge.
LANE_SLOPE_MAX = 3.0       # max |dx/dy| in BEV space for a plausible lane edge
LANE_BAND_MARGIN = 0.6     # fraction of half-width tolerance beyond the road band


def average_lines(image, lines):
    """Merge Hough segments (BEV coordinates) into one left and one right lane line.
    Left/right is decided by which half of the BEV the segment lies in.

    Segments are rejected before averaging if their slope is implausibly steep
    (LANE_SLOPE_MAX) or if the line's x-position at the bottom of the image falls
    far outside the image width (LANE_BAND_MARGIN), which screens out high-contrast
    shoulder/dirt edges that are not actual lane lines."""
    left, right = [], []
    if lines is None:
        return []
    width = image.shape[1]
    height = image.shape[0]
    mid = width / 2.0
    for line in lines:
        x1, y1, x2, y2 = np.array(line).reshape(4)
        if abs(y2 - y1) <= abs(x2 - x1):          # not vertical-ish (e.g. crosswalk bars)
            continue
        m, c = np.polyfit((y1, y2), (x1, x2), 1)
        if abs(m) > LANE_SLOPE_MAX:
            continue
        x_at_bottom = m * height + c
        if x_at_bottom < -LANE_BAND_MARGIN * width or x_at_bottom > (1.0 + LANE_BAND_MARGIN) * width:
            continue
        (left if (x1 + x2) / 2.0 < mid else right).append((m, c))
    result = []
    for group in (left, right):
        if group:
            result.append(make_coordinates(image, np.average(group, axis=0)))
    return result



def detect_lanes(frame):
    """Returns (original frame with lanes drawn, lines in BEV coordinates, BEV edge image)."""
    bev, _, M = birdseye(frame)
    edges = canny_edge(bev)
    hough = cv2.HoughLinesP(edges, 2, np.pi / 180, 50, np.array([]),
                            minLineLength=20, maxLineGap=10)
    try:
        lines = average_lines(bev, hough)
    except Exception:
        lines = []
    line_img = show_lines(frame, lines_to_frame(lines, M))
    combo = cv2.addWeighted(frame, 0.8, line_img, 1, 1)
    return combo, lines, edges


def compute_steering(frame, lines, offset_frac=0.0):
    """Midpoint between the two lane lines in BEV space. Returns None unless both are seen.

    NEW: ``offset_frac`` shifts the target by that fraction of half the road width.
    Used by :class:`AvoidController` to steer around an obstacle (target right
    when offset > 0 -> the error decreases -> the car steers left to reach the
    freer side).
    """
    if len(lines) < 2:
        return None
    bev_w = bev_size(frame)[0]
    target_x = (lines[0][0] + lines[1][0]) / 2.0
    desired_x = bev_w / 2.0 + offset_frac * bev_w / 2.0
    error = (target_x - desired_x) / (bev_w / 2.0)     # -1 .. 1
    return int(np.clip(error * STEER_GAIN, -MAX_STEER, MAX_STEER))


# ---------------- Traffic sign recognition (PyTorch) ----------------
MODEL_PATH = "traffic_sign_cnn.pt"
CONF_THRESHOLD = 0.90      # minimum softmax confidence to accept a sign
CONFIRM_FRAMES = 2         # same sign must be seen this many frames in a row
STOP_SECONDS = 3.0         # how long to wait at a stop sign
SIGN_NAMES = {
    0: "Speed 20", 1: "Speed 30", 2: "Speed 50", 3: "Speed 60", 4: "Speed 70",
    5: "Speed 80", 6: "End speed 80", 7: "Speed 100", 8: "Speed 120",
    13: "Yield", 14: "Stop", 17: "No entry", 25: "Road work",
    33: "Turn right", 34: "Turn left", 35: "Ahead only", 36: "Straight/right",
    37: "Straight/left", 38: "Keep right", 39: "Keep left", 40: "Roundabout",
}
SPEED_LIMITS = {0: 20, 1: 30, 2: 50, 3: 60, 4: 70, 5: 80, 7: 100, 8: 120}


def load_sign_model(path=MODEL_PATH):
    if not os.path.exists(path):
        print(f"[WARN] {path} not found. Run train_sign.py first. Driving without sign recognition.")
        return None
    model = TrafficSignCNN(43)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model


# GTSRB classes grouped by sign colour. The CNN is gray-only, so the colour found
# by the blob detector is used to restrict which classes are allowed.
BLUE_CLASSES = [33, 34, 35, 36, 37, 38, 39, 40]
RED_CLASSES = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17,
               18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]
CLASS_MASKS = {}
for _name, _ids in (("blue", BLUE_CLASSES), ("red", RED_CLASSES)):
    _m = torch.full((43,), float("-inf"))
    _m[_ids] = 0.0
    CLASS_MASKS[_name] = _m
CROP_MARGIN = 0.12         # extra border around the sign, like GTSRB photos have


def _blobs(mask, color, offset_x, w, h):
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        if bw < 20 or bh < 20 or bw > w // 2 or bh > h // 2:
            continue
        if not 0.6 < bw / bh < 1.6:
            continue
        if cv2.contourArea(c) / float(bw * bh) < 0.4:      # too sparse -> not a sign
            continue
        out.append((x + offset_x, y, bw, bh, color))
    return out


def find_sign_candidates(frame, exclude=()):
    """Find red/blue blobs in the upper-right part of the image.
    Returns a list of (x, y, w, h, color), color is 'red' or 'blue'."""
    h, w = frame.shape[:2]
    x0, y1 = w // 3, int(h * 0.7)
    hsv = cv2.cvtColor(frame[0:y1, x0:w], cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 100, 70), (10, 255, 255)) | cv2.inRange(hsv, (170, 100, 70), (180, 255, 255))
    blue = cv2.inRange(hsv, (100, 120, 60), (130, 255, 255))
    boxes = _blobs(red, "red", x0, w, h) + _blobs(blue, "blue", x0, w, h)
    # drop blobs that are traffic-light lamps
    boxes = [b for b in boxes if not any(
        b[0] < lx + lw and lx < b[0] + b[2] and b[1] < ly + lh and ly < b[1] + b[3]
        for lx, ly, lw, lh in exclude)]
    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)   # biggest (closest) first
    return boxes[:3]


def arrow_direction(crop):
    """Read the direction of a white arrow inside a blue sign with plain OpenCV.
    The arrow head is the heavy end, so the centroid of the white pixels is shifted
    toward the head compared with the middle of their bounding box.
    Returns 'right', 'left', 'up', 'down' or None."""
    crop = cv2.resize(crop, (96, 96), interpolation=cv2.INTER_CUBIC)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    circle = np.zeros((96, 96), np.uint8)
    cv2.circle(circle, (48, 48), 40, 255, -1)               # ignore the border / background
    white = cv2.inRange(hsv, (0, 0, 150), (180, 90, 255)) & circle
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    ys, xs = np.nonzero(white)
    if len(xs) < 20:
        return None
    w_box, h_box = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    if max(w_box, h_box) < 12:
        return None
    dx = xs.mean() - (xs.max() + xs.min()) / 2.0
    dy = ys.mean() - (ys.max() + ys.min()) / 2.0
    if w_box >= h_box:                                     # horizontal arrow
        if abs(dx) < 0.02 * w_box:
            return None
        return "right" if dx > 0 else "left"
    if abs(dy) < 0.02 * h_box:
        return None
    return "down" if dy > 0 else "up"


ARROW_TO_CLASS = {"right": 33, "left": 34, "up": 35}


def classify_sign(model, frame, box):
    """Blue signs: direction comes from the arrow geometry (OpenCV).
    Everything else: CNN restricted to classes of the sign colour.
    Returns (class_id, confidence)."""
    x, y, bw, bh, color = box
    H, W = frame.shape[:2]
    if color == "blue":
        direction = arrow_direction(frame[y:y + bh, x:x + bw])
        if direction in ARROW_TO_CLASS:
            return ARROW_TO_CLASS[direction], 1.0
        return None, 0.0                                   # unknown blue sign -> ignore
    mx, my = int(bw * CROP_MARGIN), int(bh * CROP_MARGIN)
    crop = frame[max(0, y - my):min(H, y + bh + my), max(0, x - mx):min(W, x + bw + mx)]
    if crop.size == 0:
        return None, 0.0
    crop = cv2.resize(crop, (32, 32))
    with torch.no_grad():
        logits = model(preprocess(crop[np.newaxis]))[0] + CLASS_MASKS[color]
        probs = torch.softmax(logits, dim=0)
    conf, cls = probs.max(0)
    return int(cls), float(conf)


def detect_sign(model, frame, exclude=()):
    """Returns (class_id, confidence, box) of the best confident sign, or (None, 0, None)."""
    if model is None:
        return None, 0.0, None
    best = (None, 0.0, None)
    for box in find_sign_candidates(frame, exclude):
        cls, conf = classify_sign(model, frame, box)
        if cls is not None and conf >= CONF_THRESHOLD and conf > best[1]:
            best = (cls, conf, box)
    return best

# ---------------- Traffic lights ----------------
LIGHT_MIN_D_FRAC = 0.025   # lamp diameter / frame width at which the light counts as "near" (smaller = stops earlier)
LIGHT_HOLD = 1.5           # keep stopping this long after the red/yellow lamp was last seen
LIGHT_SINGLE_V = 195       # a lone lamp must be at least this bright to count as lit
LIGHT_MARGIN = 8           # lit lamp must be this much brighter (V) than the others
LIGHT_RANGES = {
    "red": [((0, 100, 60), (10, 255, 255)), ((170, 100, 60), (180, 255, 255))],
    "yellow": [((15, 100, 60), (35, 255, 255))],
    "green": [((40, 80, 60), (90, 255, 255))],
}


def detect_traffic_lights(frame):
    """Find a vertical stack of 2-3 round saturated lamps (red above yellow above green).
    In the AVIS sim all lamps are coloured; the lit one is the brightest.
    Returns (state, diameter_px, lamp_boxes)."""
    h, w = frame.shape[:2]
    y_lim = int(h * 0.65)
    hsv = cv2.cvtColor(frame[:y_lim], cv2.COLOR_BGR2HSV)
    min_d, max_d = max(4, int(0.007 * w)), int(0.08 * w)
    lamps = []
    for color, ranges in LIGHT_RANGES.items():
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in ranges:
            mask |= cv2.inRange(hsv, (lo[0], 90, 100), hi)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)
            if not (min_d <= bw <= max_d) or not 0.7 < bw / bh < 1.4:
                continue
            if cv2.contourArea(c) / float(bw * bh) < 0.45:
                continue
            v = float(hsv[y:y + bh, x:x + bw, 2][mask[y:y + bh, x:x + bw] > 0].mean())
            lamps.append({"color": color, "box": (x, y, bw, bh), "cx": x + bw / 2.0,
                          "cy": y + bh / 2.0, "d": bw, "v": v})
    best_group = []
    for ref in lamps:
        grp = [l for l in lamps if abs(l["cx"] - ref["cx"]) < 0.6 * ref["d"]
               and 0.6 < l["d"] / ref["d"] < 1.6 and abs(l["cy"] - ref["cy"]) < 4.5 * ref["d"]]
        if len({l["color"] for l in grp}) >= 2 and len(grp) > len(best_group):
            best_group = grp
    if not best_group:                      # single clearly glowing lamp
        glow = [l for l in lamps if l["v"] >= LIGHT_SINGLE_V and l["d"] >= 8]
        if glow:
            best_group = [max(glow, key=lambda l: l["v"])]
    if not best_group:
        return None, 0, []
    best_group.sort(key=lambda l: l["v"], reverse=True)
    d = max(l["d"] for l in best_group)
    boxes = [l["box"] for l in best_group]
    if len(best_group) >= 2 and best_group[0]["v"] - best_group[1]["v"] < LIGHT_MARGIN:
        return None, d, boxes
    return best_group[0]["color"], d, boxes


# ---------------- Crosswalk ----------------
CROSSWALK_SPEED = 25       # speed while a crosswalk is ahead
CROSSWALK_HOLD = 1.5       # keep slow this long after the stripes left the view


def detect_crosswalk(frame):
    """Zebra crossing = many white stripes in a row. Works for stripes along the road
    (several narrow white bars side by side) and across the road (several wide bars above each other).
    Returns True if a crosswalk is in view."""
    h, w = frame.shape[:2]
    y0, y1, x0, x1 = int(h * 0.5), int(h * 0.85), int(w * 0.1), int(w * 0.9)
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 170), (180, 70, 255))
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    rh, rw = white.shape

    # (a) bars side by side: count white runs along many rows
    hits = 0
    rows = range(0, rh, max(1, rh // 12))
    for r in rows:
        line = (white[r] > 0).astype(np.int8)
        edges = np.diff(np.concatenate(([0], line, [0])))
        starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
        widths = ends - starts
        if np.sum((widths >= 2) & (widths <= 0.15 * rw)) >= 5:
            hits += 1
    if hits >= 0.4 * len(list(rows)):
        return True

    # (b) bars above each other: wide white rows separated by dark gaps
    full = (white.mean(axis=1) / 255.0) > 0.5
    edges = np.diff(np.concatenate(([0], full.astype(np.int8), [0])))
    return int(np.sum(edges == 1)) >= 3


# ---------------- Obstacles (AVIS distance sensors) ----------------
SENSOR_ANGLE = 40          # same as the original code
OBSTACLE_STOP_CM = 40      # stop when something is closer than this in front
OBSTACLE_SLOW_CM = 120     # slow down proportionally between STOP and SLOW distance
OBSTACLE_SIDE_CM = 60      # steer away when a side sensor is closer than this
AVOID_STEER = 25           # steering added to move away from a side obstacle
MIN_SLOW_SPEED = 12        # lowest speed while approaching an obstacle

# NEW: camera obstacle parameters (from config.json -> obstacle)
VIS_STOP_BOTTOM = 0.55     # obstacle bottom edge below this fraction of frame height -> stop
VIS_SLOW_BOTTOM = 0.33     # ... below this -> slow down
VIS_MIN_AREA = 0.12        # obstacle must cover this fraction of the check zone
OBSTACLE_MODEL_PATH = "obstacle_cnn.pt"
OBSTACLE_MODEL_CONF = 0.6  # model score below this vetoes the heuristic's box
OBSTACLE_MODEL_BAND_BOTTOM = 0.30  # lower band scanned when the heuristic finds nothing
# HSV distance tolerances for excluding pixels that match the road surface
ROAD_GATE_HUE_TOL = 10
ROAD_GATE_SAT_TOL = 20
ROAD_GATE_VAL_TOL = 25

# NEW: avoidance state machine parameters (config.json -> obstacle.avoid)
AVOID_SHIFT_FRAC = 0.42       # avoid an unnecessarily large move toward the shoulder
AVOID_SHIFT_TIME = 0.9
AVOID_CLEAR_CM = 175
AVOID_SPEED = 22
AVOID_MAX_HOLD = 5.0
AVOID_CLEAR_CONFIRM = 0.45     # obstacle must remain clear this long before returning
AVOID_RETURN_TIME = 1.6
AVOID_RECOVERY_STEER = 26      # used briefly if lane markings disappear during recovery
AVOID_RECOVERY_PULSE = 1.15

# NEW: recorder for training crops (config.json -> recorder.obstacle_crop_every)
OBSTACLE_CROP_DIR = "recordings/crops/obstacle"
OBSTACLE_CROP_EVERY = 15


def read_sensors(car):
    """Returns (left, middle, right) in cm. A missing or non-positive reading becomes None."""
    try:
        vals = list(car.getSensors())[:3]
        vals += [None] * (3 - len(vals))
        return tuple(float(v) if v is not None and float(v) > 0 else None for v in vals)
    except Exception:
        return (None, None, None)


def obstacle_control(sensors, cruise):
    """Returns (speed_limit, steering_offset, status text)."""
    left, mid, right = sensors
    speed, avoid, text = cruise, 0, ""
    if mid is not None:
        if mid <= OBSTACLE_STOP_CM:
            speed, text = 0, "OBSTACLE: stop"
        elif mid < OBSTACLE_SLOW_CM:
            frac = (mid - OBSTACLE_STOP_CM) / float(OBSTACLE_SLOW_CM - OBSTACLE_STOP_CM)
            speed, text = int(max(MIN_SLOW_SPEED, cruise * frac)), "OBSTACLE: slow"
    if left is not None and left < OBSTACLE_SIDE_CM and (right is None or right >= left):
        avoid = AVOID_STEER                       # obstacle on the left -> steer right
    elif right is not None and right < OBSTACLE_SIDE_CM:
        avoid = -AVOID_STEER                      # obstacle on the right -> steer left
    return speed, avoid, text


# NEW: camera obstacle detector, now with optional CNN veto / scan
def detect_obstacle_vision(frame, model=None):
    """Concrete barrier = big, smooth, light-grey, low-saturation region in front of the car.
    Gravel/grass is rejected by its texture, lane markings by a morphological opening.

    A road-color gate samples a confirmed patch of plain road surface directly under the
    hood each frame and excludes pixels that match it (within tolerance) from both the
    heuristic mask and the lower-band model-only scan, so smooth grey asphalt itself does
    not get misread as a barrier.

    If an obstacle CNN is loaded:
      (a) a heuristic box is vetoed when the model score is below OBSTACLE_MODEL_CONF;
      (b) when the heuristic finds nothing, the model scans the lower band so a
          differently coloured barrier is still caught.

    Returns (bottom_fraction, box, score). ``score`` is None when no model is loaded.
    """
    h, w = frame.shape[:2]
    y0, y1, x0, x1 = int(h * 0.25), int(h * 0.85), int(w * 0.25), int(w * 0.75)
    roi = frame[y0:y1, x0:x1]
    if roi.size == 0:
        return None, None, None

    full_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    ry0, ry1 = int(h * 0.90), int(h * 0.98)
    rx0, rx1 = int(w * 0.40), int(w * 0.60)
    road_patch = full_hsv[ry0:ry1, rx0:rx1]
    road_h = road_s = road_v = None
    if road_patch.size > 0:
        road_h, road_s, road_v = (float(np.median(road_patch[:, :, c])) for c in range(3))

    gray = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    raw = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    noise = cv2.blur(np.abs(raw - cv2.GaussianBlur(raw, (5, 5), 0)), (9, 9))   # gravel is noisy, concrete is smooth
    tex = cv2.blur(np.abs(cv2.Laplacian(gray, cv2.CV_32F)), (7, 7))
    mask = (hsv[:, :, 1] < 50) & (hsv[:, :, 2] > 95) & (hsv[:, :, 2] < 240) & (tex < 4.0) & (noise < 1.5)

    if road_h is not None:
        hue_diff = np.minimum(np.abs(hsv[:, :, 0].astype(np.float32) - road_h),
                               180.0 - np.abs(hsv[:, :, 0].astype(np.float32) - road_h))
        is_road = ((hue_diff <= ROAD_GATE_HUE_TOL) &
                   (np.abs(hsv[:, :, 1].astype(np.float32) - road_s) <= ROAD_GATE_SAT_TOL) &
                   (np.abs(hsv[:, :, 2].astype(np.float32) - road_v) <= ROAD_GATE_VAL_TOL))
        mask = mask & ~is_road

    mask = mask.astype(np.uint8) * 255
    k = max(5, w // 45)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(mask)
    best = None
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        # Reject huge terrain/horizon patches. Real barriers in this simulator
        # occupy a bounded part of the forward road corridor.
        full_x, full_y = x0 + x, y0 + y
        bottom = (full_y + bh) / float(h)
        center_x = (full_x + bw / 2.0) / float(w)
        density = a / float(max(1, bw * bh))
        if (bw < 0.08 * w or bh < 0.035 * h or
                bw > 0.55 * w or bh > 0.30 * h or
                bottom < 0.32 or bottom > 0.88 or
                not 0.16 <= center_x <= 0.84 or density < 0.68):
            continue
        if best is None or a > best[0]:
            best = (a, x, y, bw, bh)

    if best is not None:
        _, x, y, bw, bh = best
        box = (x0 + x, y0 + y, bw, bh)
        bottom = (y0 + y + bh) / float(h)
        score = None
        if model is not None and predict_obstacle is not None:
            score = predict_obstacle(model, frame[box[1]:box[1] + box[3],
                                                  box[0]:box[0] + box[2]])
            if score is not None and score < OBSTACLE_MODEL_CONF:
                return None, None, score        # model vetoed the heuristic's box
        return bottom, box, score

    # model-only scan of the lower band, in case the heuristic missed a coloured barrier
    if model is not None and predict_obstacle is not None:
        band_y1 = int(h * (1.0 - OBSTACLE_MODEL_BAND_BOTTOM))
        band_y0 = int(band_y1 - (0.25 * h))
        bx0, bx1 = int(w * 0.30), int(w * 0.70)
        band_y0c = max(0, band_y0)
        if road_h is not None:
            band_hsv = full_hsv[band_y0c:band_y1, bx0:bx1]
            hue_diff = np.minimum(np.abs(band_hsv[:, :, 0].astype(np.float32) - road_h),
                                   180.0 - np.abs(band_hsv[:, :, 0].astype(np.float32) - road_h))
            is_road = ((hue_diff <= ROAD_GATE_HUE_TOL) &
                       (np.abs(band_hsv[:, :, 1].astype(np.float32) - road_s) <= ROAD_GATE_SAT_TOL) &
                       (np.abs(band_hsv[:, :, 2].astype(np.float32) - road_v) <= ROAD_GATE_VAL_TOL))
            road_frac = float(is_road.mean()) if is_road.size > 0 else 0.0
            if road_frac >= 0.85:
                return None, None, None        # lower band is almost entirely plain road; skip the model call
        crop = frame[band_y0c:band_y1, bx0:bx1]
        score = predict_obstacle(model, crop)
        if score is not None and score >= 0.85:
            return (band_y1 / float(h),
                    (bx0, band_y0c, bx1 - bx0, band_y1 - band_y0c),
                    score)
        return None, None, score
    return None, None, None



def vision_speed(bottom, cruise):
    if bottom is None:
        return cruise, ""
    if bottom >= VIS_STOP_BOTTOM:
        return 0, "OBSTACLE(cam): stop"
    if bottom >= VIS_SLOW_BOTTOM:
        return max(MIN_SLOW_SPEED, cruise // 2), "OBSTACLE(cam): slow"
    return cruise, ""


# NEW: avoidance state machine. Obstacle ahead -> shift the lane target by
# ~half a lane toward the freer side, hold it, then return to centre.
class AvoidController:
    """Obstacle avoidance with an explicit, time-bounded return phase.

    The controller must not depend on lane detection to leave the return state:
    lane markings can disappear temporarily when the car moves close to a road edge.
    """
    def __init__(self):
        self.state = "idle"
        self.offset = 0.0
        self.side = 0
        self.since = 0.0
        self.clear_since = None
        self.return_since = 0.0
        self.last_update = None

    def reset(self):
        self.state = "idle"
        self.offset = 0.0
        self.side = 0
        self.since = 0.0
        self.clear_since = None
        self.return_since = 0.0
        self.last_update = None

    def update(self, now, front_cm, front_frac, left, right, lanes_ok,
               active=True, obstacle_center=None):
        blocked = ((front_cm is not None and front_cm < AVOID_CLEAR_CM) or
                   (front_frac is not None and front_frac >= VIS_SLOW_BOTTOM))

        if self.state == "idle":
            if blocked and lanes_ok and active:
                # Sensor readings are distances to the left/right. Larger means
                # more room. Missing readings are NOT interpreted as 999 cm.
                if left is not None and right is not None:
                    self.side = 1 if left >= right else -1
                elif left is not None:
                    self.side = -1 if left < OBSTACLE_SIDE_CM else 1
                elif right is not None:
                    self.side = 1 if right < OBSTACLE_SIDE_CM else -1
                elif obstacle_center is not None:
                    # Positive side means shift toward the left side of the road.
                    self.side = 1 if obstacle_center >= 0.5 else -1
                else:
                    self.side = 1

                self.state = "shift"
                self.since = now
                self.offset = self.side * AVOID_SHIFT_FRAC
                self.clear_since = None

        elif self.state == "shift":
            self.offset = self.side * AVOID_SHIFT_FRAC
            if now - self.since >= AVOID_SHIFT_TIME:
                self.state = "hold"
                self.since = now

        elif self.state == "hold":
            self.offset = self.side * AVOID_SHIFT_FRAC
            if blocked:
                self.clear_since = None
            else:
                if self.clear_since is None:
                    self.clear_since = now
                if now - self.clear_since >= AVOID_CLEAR_CONFIRM:
                    self.state = "return"
                    self.return_since = now
                    self.last_update = now
            if self.state == "hold" and now - self.since >= AVOID_MAX_HOLD:
                # Do not remain displaced forever if a detector is noisy.
                self.state = "return"
                self.return_since = now
                self.last_update = now

        elif self.state == "return":
            dt = 0.03 if self.last_update is None else max(0.0, now - self.last_update)
            self.last_update = now
            # Smoothly remove the lane-target offset even if lane detection is lost.
            decay = min(1.0, dt / max(0.1, AVOID_RETURN_TIME))
            self.offset *= (1.0 - decay)
            if abs(self.offset) < 0.025 or now - self.return_since >= AVOID_RETURN_TIME:
                self.offset = 0.0
                self.state = "idle"
                self.side = 0
                self.clear_since = None

        speed = AVOID_SPEED if self.state in ("shift", "hold", "return") else None
        return self.offset, speed

    def recovery_steering(self, now):
        """Steering fallback when lane lines vanish during an avoidance manoeuvre."""
        if self.state in ("shift", "hold") and self.side:
            # Positive side means move left; negative steering moves the car left.
            return int(-self.side * AVOID_RECOVERY_STEER)
        if self.state == "return" and self.side:
            # Counter-steer briefly to undo the lateral displacement.
            if now - self.return_since <= AVOID_RECOVERY_PULSE:
                return int(self.side * AVOID_RECOVERY_STEER)
            return 0
        return None


def ema(prev, value, alpha):
    if value is None:
        return prev
    if prev is None:
        return float(value)
    return float(prev) + float(alpha) * (float(value) - float(prev))


# NEW: save an obstacle ROI crop to disk for train_obstacle.py. Silent if
# the directory cannot be created (read-only recordings, etc.).
def save_obstacle_crop(index, crop, guessed_obstacle, score, every_n=OBSTACLE_CROP_EVERY):
    if crop is None or crop.size == 0:
        return
    if every_n and index % every_n:
        return
    try:
        label = "pred_obstacle" if guessed_obstacle else "pred_clear"
        sub = os.path.join(OBSTACLE_CROP_DIR, label)
        os.makedirs(sub, exist_ok=True)
        tag = f"{score:.2f}" if score is not None else "na"
        cv2.imwrite(os.path.join(sub, f"{index:06d}_{tag}.png"), crop)
    except Exception:
        pass


# ---------------- Main ----------------
print("Connecting to AVIS Engine...")
car = avisengine.Car()
car.connect(IP, PORT)
time.sleep(2)
sign_model = load_sign_model()

# NEW: load the obstacle CNN (None if obstacle_model.py or the weights are missing)
obstacle_model = None
if load_obstacle_model is not None:
    obstacle_model = load_obstacle_model(OBSTACLE_MODEL_PATH)
    if obstacle_model is not None:
        print(f"[INFO] obstacle model: {OBSTACLE_MODEL_PATH}")
else:
    print(f"[WARN] obstacle_model not importable ({_OBS_IMPORT_ERROR}). Using heuristic only.")

try:
    car.setSensorAngle(SENSOR_ANGLE)
except Exception as e:
    print("[WARN] setSensorAngle failed:", e)
print("Connected! Autonomous driving started. Press 'Q' or ESC to stop.")

# NEW: avoidance controller lives for the whole session
avoid_ctrl = AvoidController()

last_steering = 0
cruise_speed = TARGET_SPEED
stop_until = 0.0          # time until which the car waits (stop sign)
ignore_until = 0.0        # after a stop, ignore stop signs for a while
seen_cls, seen_count = None, 0
pending = None            # {'cls': 33/34/35, 'last_seen': t, 'first_seen': t}
turn_until = 0.0          # forced-steering manoeuvre end time
turn_steer = 0
turn_cooldown = 0.0       # ignore new turn signs until this time
light_stop, light_seen = False, 0.0
cross_until = 0.0
frame_i = 0               # NEW: frame counter for the crop saver
try:
    while True:
        car.getData()
        image = car.getImage()

        if image is None or getattr(image, "size", 0) == 0:
            time.sleep(0.01)
            continue

        frame = np.ascontiguousarray(image)
        combo, lines, cropped = detect_lanes(frame)
        now = time.time()
        frame_i += 1

        # --- traffic light, crosswalk, obstacle sensors ---
        light, light_d, lamp_boxes = detect_traffic_lights(frame)
        for (lx, ly, lw, lh) in lamp_boxes:
            cv2.rectangle(combo, (lx, ly), (lx + lw, ly + lh), (255, 0, 255), 1)
        if light in ("red", "yellow") and light_d >= LIGHT_MIN_D_FRAC * frame.shape[1]:
            light_stop, light_seen = True, now
        elif light == "green":
            light_stop = False
        elif light_stop and now - light_seen > LIGHT_HOLD:
            light_stop = False                      # lost the light for a while -> go
        if detect_crosswalk(frame):
            cross_until = now + CROSSWALK_HOLD
        sensors = read_sensors(car)

        # --- sign recognition ---
        cls, conf, box = detect_sign(sign_model, frame, lamp_boxes)
        if cls is not None and cls == seen_cls:
            seen_count += 1
        else:
            seen_cls, seen_count = cls, (1 if cls is not None else 0)

        if cls is not None:
            x, y, bw, bh, _ = box
            cv2.rectangle(combo, (x, y), (x + bw, y + bh), (0, 255, 255), 2)
            cv2.putText(combo, f"{SIGN_NAMES.get(cls, cls)} {conf:.2f}", (x, max(15, y - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

        if seen_count >= CONFIRM_FRAMES:
            if cls in (14, 17) and now > ignore_until:          # stop / no entry
                stop_until = now + STOP_SECONDS
                ignore_until = stop_until + 5.0
            elif cls in SPEED_LIMITS:
                cruise_speed = int(np.clip(SPEED_LIMITS[cls] * 0.75, 15, TARGET_SPEED))
            elif cls == 6:                                      # end of speed limit
                cruise_speed = TARGET_SPEED
            elif cls in (33, 34, 35) and now > turn_cooldown and now > turn_until:
                if pending is None:
                    pending = {"cls": cls, "first": now, "last": now}
                else:
                    pending["cls"], pending["last"] = cls, now

        # --- turning manoeuvre ---
        turning = now < turn_until
        if pending is not None and not turning:
            sign_visible = cls in (33, 34, 35)
            close_enough = sign_visible and box[3] / frame.shape[0] >= TURN_TRIGGER_H
            lost = (not sign_visible) and (now - pending["last"]) >= TURN_LOST_DELAY
            if close_enough or lost:
                c = pending["cls"]
                if c == 33:
                    turn_steer, dur = TURN_STEER, TURN_DURATION
                elif c == 34:
                    turn_steer, dur = -TURN_STEER, TURN_DURATION
                else:
                    turn_steer, dur = 0, STRAIGHT_DURATION
                turn_until = now + dur
                turn_cooldown = turn_until + 3.0
                pending = None
                turning = True
                print(f"Manoeuvre: {SIGN_NAMES.get(c)} for {dur}s")
            elif now - pending["first"] > PENDING_TIMEOUT:
                pending = None

        # --- obstacle sensing: sensors + camera + optional CNN ---
        obs_speed, side_avoid, obs_text = obstacle_control(sensors, cruise_speed)
        vb, vbox, vscore = detect_obstacle_vision(frame, obstacle_model)
        v_speed, v_text = vision_speed(vb, cruise_speed)
        if v_speed < obs_speed:
            obs_speed, obs_text = v_speed, v_text
        if vbox is not None:
            cv2.rectangle(combo, (vbox[0], vbox[1]),
                          (vbox[0] + vbox[2], vbox[1] + vbox[3]), (0, 0, 255), 2)
            if vscore is not None:
                cv2.putText(combo, f"{vscore:.2f}", (vbox[0], vbox[1] + 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
        # NEW: save the ROI periodically so you can retrain / relabel later
        if frame_i % OBSTACLE_CROP_EVERY == 0:
            y0 = int(frame.shape[0] * 0.25)
            crop = frame[y0:int(frame.shape[0] * 0.85),
                         int(frame.shape[1] * 0.25):int(frame.shape[1] * 0.75)]
            save_obstacle_crop(frame_i, crop, vbox is not None, vscore)

        # --- steering ---
        # NEW: lanes_ok is needed by the avoid controller; compute it before
        # offsetting the target.
        lanes_ok = compute_steering(frame, lines) is not None
        obstacle_center = None
        if vbox is not None:
            obstacle_center = (vbox[0] + vbox[2] / 2.0) / float(frame.shape[1])

        avoid_offset, avoid_speed = avoid_ctrl.update(
            now, sensors[1], vb, sensors[0], sensors[2],
            lanes_ok, active=not turning, obstacle_center=obstacle_center)

        steering = compute_steering(frame, lines, avoid_offset)
        if steering is None:
            recovery = avoid_ctrl.recovery_steering(now)
            if recovery is not None:
                steering = recovery
            elif avoid_ctrl.state == "idle" and avoid_offset == 0.0:
                # Do not preserve a stale avoidance steering command after lane loss.
                steering = 0
            else:
                steering = last_steering
        last_steering = steering
        if turning:
            steering = turn_steer             # override lane following during the turn

        if avoid_speed is not None:
            obs_speed = min(obs_speed, avoid_speed)
        if side_avoid and not turning and avoid_ctrl.state == "idle":
            steering = int(np.clip(steering + side_avoid, -MAX_STEER, MAX_STEER))

        speed_cmd = min(cruise_speed, TURN_SPEED) if turning else cruise_speed
        if now < cross_until:
            speed_cmd = min(speed_cmd, CROSSWALK_SPEED)
        speed_cmd = min(speed_cmd, obs_speed)
        if now < stop_until or light_stop:
            speed_cmd = 0
        car.setSpeed(speed_cmd)
        car.setSteering(steering)

        # NEW: HUD also shows the avoidance state and obstacle text
        hud = (f"steer: {steering}  speed: {speed_cmd}"
               + ("  TURN" if turning else "")
               + (f"  LIGHT:{light}" if light else "")
               + ("  CROSSWALK" if now < cross_until else "")
               + (f"  {obs_text}" if obs_text else ""))
        if avoid_ctrl.state != "idle":
            hud += f"  AVOID:{avoid_ctrl.state}"
        cv2.putText(combo, hud, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.imshow('Camera', combo)
        cv2.imshow('BEV edges', cropped)
        if cv2.waitKey(10) & 0xFF in (ord('q'), 27):
            break

        time.sleep(0.001)

finally:
    car.stop()
    cv2.destroyAllWindows()