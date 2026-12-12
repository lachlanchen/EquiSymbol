"""A photograph prior for unattended script selection, evaluated before box detection."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import math

from PIL import Image, ImageOps
import cv2
import numpy as np


def features(image):
    # Fixed field of view across all file formats. Keep thin background streaks.
    im = ImageOps.exif_transpose(image)
    if "A" in im.getbands() or "transparency" in im.info:
        fg = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), fg)
    rgb = np.asarray(im.convert("RGB").resize((160, 160), Image.Resampling.BOX), np.float32) / 255
    y = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    colour = np.ptp(rgb, axis=2)
    centre = np.zeros_like(y, dtype=bool)
    centre[32:-32, 32:-32] = True
    out = []

    def stats(x):
        out.extend((x.mean(), x.std(), *np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])))

    for ix in (slice(None), centre, ~centre):
        yl = y[ix]
        stats(yl)
        stats(colour[ix])
        out.extend(float((yl < k).mean()) for k in (0.02, 0.10, 0.30, 0.50, 0.70, 0.90, 0.98))
        out.extend(float((colour[ix] > k).mean()) for k in (0.01, 0.03, 0.10))
    for k in (160, 80, 40):
        layer = cv2.resize(y, (k, k), interpolation=cv2.INTER_AREA)
        g = cv2.magnitude(cv2.Sobel(layer, -1, 1, 0) / 8, cv2.Sobel(layer, -1, 0, 1) / 8)
        stats(g)
        out.extend(float((g > p).mean()) for p in (0.005, 0.02, 0.10, 0.25))
        lap = np.abs(cv2.Laplacian(layer, -1))
        stats(lap)
        cells = layer.reshape(8, k // 8, 8, k // 8)
        stats(cells.mean((1, 3)))
        stats(cells.std((1, 3)))
        stats(g.reshape(8, k // 8, 8, k // 8).mean((1, 3)))
    return np.array(out, np.float64)


@dataclass(frozen=True)
class Material:
    means: np.ndarray
    scales: np.ndarray
    coefficients: np.ndarray
    intercept: float
    minimum: float

    def __post_init__(self):
        w = features(Image.new("L", (1, 1))).size
        if (
            1 + w > 512
            or not all(
                x.shape == (w,) and np.isfinite(x).all()
                for x in (self.means, self.scales, self.coefficients)
            )
            or self.scales.min() <= 0
            or not math.isfinite(self.intercept)
            or not math.isfinite(self.minimum)
        ):
            raise ValueError("Corrupt material fit")

    def score(self, image):
        feat = (features(image) - self.means) / self.scales
        # Same ordered sum as threshold selection, independent of BLAS.
        return self.intercept + math.fsum((self.coefficients * feat).tolist())

    def accepts(self, image):
        return self.score(image) >= self.minimum

    def dump(self):
        return dict(
            means=self.means.tolist(),
            scales=self.scales.tolist(),
            coefficients=self.coefficients.tolist(),
            intercept=self.intercept,
            minimum=self.minimum,
        )

    @classmethod
    def load(cls, path, *, expected):
        data = Path(path).read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError("Unrecognized material fit")
        v = json.loads(data)
        return cls(
            *(np.array(v[key], np.float64) for key in ("means", "scales", "coefficients")),
            float(v["intercept"]),
            float(v["minimum"]),
        )
