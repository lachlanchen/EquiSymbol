"""Recover variable-size type from thick rules, aged paper and narrow gutters.

All predictions are in image coordinates. A vote addresses one *cell* even
when the character contains several disconnected components or just a dot.
"""

from __future__ import annotations
import cv2
import numpy as np
from torch import nn
from .stream_inline import Unit, Local

STEP = 4
NORMAL = 36.0


def deink(image):
    """Local contrast, suppressing red reading marks in the red channel."""
    color = np.asarray(image.convert("RGB"), dtype=np.uint8)
    y = color[:, :, 0].copy()
    if min(y.shape) < 2 or y.size > 32_000_000:
        raise ValueError("Expected a bounded scan")
    # Ignore an occasional dark edge or a stamp, using a grayscale closing
    # to find a local white point through wide blank areas and stains.
    if np.median(y[::4, ::4]) < 100:
        y = 255 - y
    white = cv2.GaussianBlur(cv2.dilate(y, np.ones((21, 21), np.uint8)), (17, 17), 4)
    d = cv2.subtract(white, y)
    contrast = float(np.percentile(d[::3, ::3], 98.9))
    a = (d.astype(np.float32) - max(3.0, 0.075 * contrast)) / max(34.0, 0.90 * contrast)
    return np.clip(a, 0.0, 1.0)


class CellVotes(nn.Module):
    """At a four-pixel lattice, predict occupancy, centre offset and log size."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.PixelUnshuffle(STEP),
            Unit(16, 32),
            Local(32),
            Local(32),
            Local(32, gap=2),
            Local(32, gap=3),
            Local(32),
            Unit(32, 32),
            nn.Conv2d(32, 5, 1),
        )
        nn.init.constant_(self.net[-1].bias[0], -2.0)

    def forward(self, ink):
        if ink.ndim != 4 or ink.shape[1] != 1 or any(s % STEP for s in ink.shape[-2:]):
            raise ValueError("Require B1HW ink in four-pixel units")
        return self.net(ink * 2 - 0.45)


def votes(output, threshold=0.35):
    """Decode network votes without confidence-dependent box expansion."""
    if output.ndim != 3 or output.shape[0] != 5 or not np.isfinite(output).all():
        raise ValueError("Expected finite vote plane")
    p = 1 / (1 + np.exp(-np.clip(output[0], -30.0, 30.0)))
    j, i = np.nonzero(p >= threshold)
    cx = (i + 0.5) * STEP + output[1, j, i] * NORMAL
    cy = (j + 0.5) * STEP + output[2, j, i] * NORMAL
    w, h = np.exp(np.clip(output[3:, j, i], -1.4, 0.95)) * NORMAL
    return np.column_stack([cx, cy, w, h, p[j, i]])
