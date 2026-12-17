#!/usr/bin/env python3
"""obstacle_model.py - small binary CNN used by drive_with_signs.py to confirm
concrete barriers found by the colour/texture heuristic, and by train_obstacle.py.

The model answers "is this crop an obstacle?" with a probability. It is trained
on crops your own simulator produced (see train_obstacle.py), so the same
normalisation must be used in training and in the driver - it lives here.
"""

import os

import cv2
import numpy as np

try:
    import torch
    from torch import nn
except Exception:  # pragma: no cover - torch missing
    torch = None
    nn = None

INPUT = 32
MEAN = 0.45
STD = 0.22


if nn is not None:

    class ObstacleCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
            )
            self.head = nn.Sequential(
                nn.Flatten(), nn.Linear(64, 32), nn.ReLU(),
                nn.Dropout(0.2), nn.Linear(32, 1),
            )

        def forward(self, x):
            return self.head(self.features(x)).squeeze(1)

else:  # keep the module importable so the driver can run without torch
    ObstacleCNN = None


def prepare(img, cfg_input=INPUT):
    """BGR image -> float32 tensor (1, 1, INPUT, INPUT)."""
    if img is None or img.size == 0:
        return None
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (cfg_input, cfg_input), interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32) / 255.0
    img = (img - MEAN) / STD
    if torch is None:
        return img
    return torch.from_numpy(img)[None, None]


def load_obstacle_model(path):
    """Returns an eval-mode model or None (no torch / no weights yet)."""
    if torch is None or ObstacleCNN is None or not path or not os.path.exists(path):
        return None
    try:
        model = ObstacleCNN()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.eval()
        return model
    except Exception as e:  # pragma: no cover
        print(f"[WARN] obstacle model {path} could not be loaded: {e}")
        return None


def predict_obstacle(model, crop):
    """Probability that the crop contains an obstacle, or None if no model."""
    if model is None or crop is None or crop.size == 0:
        return None
    try:
        with torch.no_grad():
            logit = model(prepare(crop))
            return float(torch.sigmoid(logit)[0])
    except Exception:
        return None
