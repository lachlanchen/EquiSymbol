"""Select an existing inline-image expert using only the page's ink."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from .stream_print import grayscale
from .stream_regions import Regions
from .stream_sight import Sight
from .stream_inline import extract


def features(plane):
    if plane.dtype != np.uint8 or plane.ndim != 2 or min(plane.shape) == 0:
        raise ValueError("Expected 8-bit print")
    if plane.size > 1_048_576:
        s = np.sqrt(1_048_576 / plane.size)
        plane = cv2.resize(
            plane, tuple(max(1, round(s * n)) for n in plane.shape[::-1]), interpolation=cv2.INTER_AREA
        )
    image = (plane < 170).astype("u1")
    if image.mean() > 0.6:
        image = 1 - image
    stats = cv2.connectedComponentsWithStats(image, connectivity=8)[2][1:]
    w, h, size = stats[:, 2:].astype("f8").T
    area = w * h
    total = max(image.sum().item(), 1)
    out = [image.mean(), len(size) / total]
    for weights in (np.ones_like(size), size):
        den = max(1.0, weights.sum())
        for v, edges in (
            (np.log2(w / h), [-2.0, -1.5, -1.0, -0.5, -0.25, 0, 0.25, 0.5, 1.0, 1.5, 2.0]),
            (size / area, [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.98]),
            (np.sqrt(area), [3.0, 5.0, 7.0, 10.0, 14.0, 18.0, 22.0, 26.0, 32.0, 40.0, 56.0]),
        ):
            hist = np.histogram(v, bins=[-np.inf, *edges, np.inf], weights=weights)[0]
            out.extend(hist / den)
    for x in (image, image.T):
        profile = x.mean(axis=1)
        out.extend([np.mean(profile == 0), np.std(profile)])
        out.extend(np.quantile(profile, [0.1, 0.25, 0.5, 0.75, 0.9, 0.95]))
        for k in (1, 2, 3, 5, 8, 12, 16, 20, 24, 28, 32, 40):
            if x.shape[1] <= k:
                out.extend([0.0, 0.0])
                continue
            both = int(np.count_nonzero(x[:, :-k] & x[:, k:]))
            out.extend([both / total, (x[:, k:] != x[:, :-k]).mean()])
    return np.asarray(out, dtype="f8")


class Gate:
    def __init__(self, weights):
        self.w = np.array(weights, dtype="f8")
        if self.w.shape != (len(features(np.zeros((8, 8), dtype="u1"))) + 1,) or not np.all(
            np.isfinite(self.w)
        ):
            raise ValueError("Invalid page router")

    def probability(self, raw):
        z = np.dot(self.w[:-1], features(raw)) + self.w[-1]
        return float(1 / (1 + np.exp(-np.clip(z, -50, 50))))

    def route(self, image):
        p = self.probability(grayscale(image))
        return ("regions" if p >= 0.5 else "contrast"), p


class Switch:
    """Both detectors share one upright source plane and no text information."""

    def __init__(self, gate, regions, contrast):
        self.gate = gate
        self.experts = dict(regions=regions, contrast=contrast)

    @classmethod
    def attach(cls, agent, *, root, expected, device="cpu"):
        root = Path(root)
        fit = (root / "evidence/stream-v1/inline/switch/fit.json").read_bytes()
        if not expected or hashlib.sha256(fit).hexdigest() != expected:
            raise ValueError("Unknown page routing state")
        cfg = json.loads(fit)
        region = Regions.load(
            root / ".local/stream-v1/inline/regions/votes.safetensors",
            expected=cfg["votes"],
            threshold=cfg["levels"]["regions"],
            device=device,
        )
        other = Sight.attach(agent, contrast=cfg["contrast"], root=root, device=device).detector
        if other.threshold != cfg["levels"]["contrast"]:
            raise ValueError("Unexpected threshold")
        return cls(Gate(cfg["gate"]), region, other)

    def read(self, image):
        branch, probability = self.gate.route(image)
        return branch, probability, self.experts[branch].candidates(image)

    def candidates(self, image):
        return self.read(image)[-1]

    def __call__(self, image):
        return extract(image, self.candidates(image))
