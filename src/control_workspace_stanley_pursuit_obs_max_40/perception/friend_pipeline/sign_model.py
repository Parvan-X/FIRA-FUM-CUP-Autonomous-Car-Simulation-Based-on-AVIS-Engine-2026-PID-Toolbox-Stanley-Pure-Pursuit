import numpy as np
import torch
import torch.nn as nn


class TrafficSignCNN(nn.Module):
    """PyTorch model with RGB (color) input.
    Input: (N, 3, 32, 32) color image. Output: 43 logits."""

    def __init__(self, num_classes=43):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=3),  # 3 channels for RGB
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def preprocess(images):
    """images: (N, 32, 32, 3) uint8 -> (N, 3, 32, 32) float32.
    Keeps all 3 color channels (no more grayscale)."""
    x = np.asarray(images, dtype=np.float32)

    # Normalize directly without averaging to gray
    x = (x - 128.0) / 128.0

    # Transpose to CHW format for PyTorch
    return torch.from_numpy(x.transpose(0, 3, 1, 2).copy())