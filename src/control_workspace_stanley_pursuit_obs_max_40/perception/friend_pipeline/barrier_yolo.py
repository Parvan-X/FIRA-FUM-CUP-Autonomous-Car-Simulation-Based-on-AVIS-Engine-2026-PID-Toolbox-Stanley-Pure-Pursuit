"""Single-class AVIS barrier inference and simulator path filtering."""
from pathlib import Path
import time
import cv2

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / 'weights' / 'best.pt'
DATA = ROOT / 'avis_yolo_dataset' / 'data.yaml'


def choose_device(device):
    import torch
    if device == 'auto':
        return '0' if torch.cuda.is_available() else 'cpu'
    return device


def load_detector(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'{path} missing. Provide trained AVIS barrier weights.')
    from ultralytics import YOLO
    model = YOLO(str(path))
    if model.task != 'detect' or model.names != {0: 'concrete_barrier'}:
        raise ValueError(f'Expected a custom concrete_barrier detector, got {model.task}: {model.names}')
    return model


def corridor(y, w, h, lanes):
    # Extrapolate image-space lane edges to the bottom of the box. Limit
    # extrapolation near the horizon and reject crossed/implausible lines.
    row = max(.35 * h, min(.76 * h, y))
    if len(lanes) == 2:
        xs = [x1 + (row-y1)*(x2-x1)/(y2-y1) for x1,y1,x2,y2 in lanes if abs(y2-y1)>3]
        if len(xs)==2 and .06*w < xs[1]-xs[0] < .95*w and .2*w < sum(xs)/2 < .8*w:
            return xs
    half = w * (.065 + .46 * (row/h - .35))
    return w/2-half, w/2+half


def relevant(box, w, h, lanes):
    x1, _, x2, y2 = box[:4]
    left, right = corridor(y2, w, h, lanes)
    overlap = min(right,x2) - max(left,x1)
    return y2 >= .30*h and overlap >= .30 * max(1, min(right-left,x2-x1))


class Confirmation:
    def __init__(self):
        self.previous = None
        self.confirmed = None
        self.last = 0.
        self.center = self.score = None

    def update(self, candidate, now):
        # Two nearby observations; briefly hold through a dropped detection.
        prev = self.previous
        if candidate and prev and now-prev[2] <= .45 and abs(candidate[0]-prev[0])<.18 and abs(candidate[1]-prev[1])<.22:
            self.confirmed = candidate[1]
            self.center = candidate[0]
            self.score = candidate[2] if len(candidate) > 2 else None
            self.last = now
        self.previous = (*candidate[:2], now) if candidate else None
        if now-self.last > .20:
            self.confirmed = self.center = self.score = None
        return self.confirmed


class BarrierDetector:
    def __init__(self, weights=WEIGHTS, device='auto', imgsz=640, conf=.35, fp32=False):
        self.model = load_detector(weights)
        device = choose_device(device)
        self.options = dict(device=device, half=(not fp32 and device.isdigit()), imgsz=imgsz,
                            conf=conf, verbose=False, rect=False)
        self.track = Confirmation()

    def predict(self, frame):
        result = self.model.predict(source=frame, **self.options)[0]
        return result.boxes.data.cpu().tolist()

    def process(self, frame, display, lanes):
        h,w = frame.shape[:2]
        choices = []
        for box in self.predict(frame):
            x1,y1,x2,y2,score = box[:5]
            active = relevant(box,w,h,lanes)
            if active:
                choices.append(((x1+x2)/(2*w),y2/h,score))
            color = (0,80,255) if active else (20,210,240)
            cv2.rectangle(display,(int(x1),int(y1)),(int(x2),int(y2)),color,2)
            cv2.putText(display,f'barrier {score:.2f}',(int(x1),max(15,int(y1)-5)),
                        cv2.FONT_HERSHEY_SIMPLEX,.45,color,1)
        closest = max(choices,key=lambda c:c[1],default=None)
        return self.track.update(closest,time.monotonic())
