import torch
import torch.nn as nn
import numpy as np


import cv2


class SimpleCNN(nn.Module):
    """
    Regularized Convolutional classifier that takes a 64×64 pixel patch
    and classifies it (0 = background/star/noise, 1 = space debris).
    """

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),                              # 64 → 32
            nn.Dropout2d(0.2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),                              # 32 → 16
            nn.Dropout2d(0.2)
        )

        self.fc = nn.Sequential(
            nn.Linear(32 * 16 * 16, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


def detect_candidates(img):
    """
    Find coordinates of bright pixel candidate blobs in the image using
    Morphological Top-hat background subtraction and thresholding.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    whitehat = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, kernel)
    _, thresh = cv2.threshold(whitehat, 40, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    candidates = []
    for c in contours:
        M = cv2.moments(c)
        if M["m00"] > 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            candidates.append((cy, cx))
    return candidates