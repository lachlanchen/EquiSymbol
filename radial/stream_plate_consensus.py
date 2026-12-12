"""Combine repeated optical measurements in source coordinates.

One vote per view and anchor, with missing views assigned zero confidence.
Output pixels are always cut out of the original unreflected image.
"""

from __future__ import annotations

from dataclasses import dataclass
from PIL import ImageOps
import numpy as np

from radial.stream_plate_scale import ScaleCamera, needs_detail, candidates
from radial.stream_locator import Spot, suppress, line_order, MAX_SPOTS
from radial.stream_rubbing_camera import merge

VIEWS = (1024, 1536, 2048, -2048, -1024, -1536)
SIZES = (3, 4, 6)
MIX = (0.0, 0.5, 1.0)


def undo(view, width):
    return tuple(Spot((width - r, y, width - x, b), p.score) for p in view for x, y, r, b in (p.box,))


def measure(net, photo, n):
    if n not in SIZES:
        raise ValueError("unsupported view count")
    reflected = ImageOps.mirror(photo) if n > 3 else None
    data = []
    for scale in VIEWS[:n]:
        current = candidates(net, photo if scale > 0 else reflected, abs(scale))
        if scale < 0:
            current = undo(current, photo.width)
        if len(current) > 4 * MAX_SPOTS:
            current = sorted(current, key=lambda z: -z.score)[: 4 * MAX_SPOTS]
        data.append(tuple(current))
    return tuple(data)


def overlap(boxes, view):
    a, b, r, s = boxes.T[:, :, None]
    x, y, w, h = view.T[:, None, :]
    area = np.maximum(0, np.minimum(r, w) - np.maximum(a, x)) * np.maximum(
        0, np.minimum(s, h) - np.maximum(b, y)
    )
    return area / ((r - a) * (s - b) + (w - x) * (h - y) - area)


@dataclass(frozen=True)
class Combined:
    boxes: np.ndarray
    peak: np.ndarray
    average: np.ndarray

    def pool(self, fraction):
        if fraction not in MIX:
            raise ValueError("unsupported mixing weight")
        confidence = np.clip((1 - fraction) * self.peak + fraction * self.average, 0.0, 1.0)
        return tuple(
            Spot(tuple(map(int, self.boxes[i])), float(confidence[i]))
            for i in suppress(self.boxes, confidence)
        )


def combine(views):
    """Coordinate estimate minimizing fixed-weight squared edge errors before rounding."""
    if len(views) not in SIZES:
        raise ValueError("unsupported view count")
    anchors = merge(*views)
    n = len(anchors)
    seed = np.asarray([p.box for p in anchors], dtype=np.float64).reshape(n, 4)
    peak = np.asarray([p.score for p in anchors], float)
    weights = np.zeros(n)
    totals = np.zeros(n)
    coords = np.zeros_like(seed)
    for items in views:
        if not items:
            continue
        found = np.asarray([item.box for item in items], float)
        score = np.asarray([item.score for item in items], float)
        for start in range(0, n, 64):
            slot = slice(start, start + 64)
            iou = overlap(seed[slot], found)
            factors = np.where(iou >= 0.40, iou * score, 0.0)
            best = np.argmax(factors, axis=1)
            w = factors[np.arange(len(best)), best]
            coords[slot] += found[best] * w[:, None]
            totals[slot] += np.where(w > 0, score[best], 0.0)
            weights[slot] += w
    # All detector proposals are positive. A synthetic zero-confidence seed keeps its box.
    edges = np.divide(coords, weights[:, None], out=seed.copy(), where=weights[:, None] > 0)
    edges = np.rint(edges).astype(np.int64)
    edges[:, 2:] = np.maximum(edges[:, 2:], edges[:, :2] + 1)
    return Combined(edges, peak, totals / len(views))


@dataclass(frozen=True)
class Consensus:
    views: int
    fraction: float
    cut: float

    def __post_init__(self):
        if self.views not in SIZES or self.fraction not in MIX or not 0.10 <= self.cut <= 0.60:
            raise ValueError("bad plate policy")

    def apply(self, measurements):
        if len(measurements) != self.views:
            raise ValueError("missing views")
        pool = combine(measurements).pool(self.fraction)
        return line_order(p for p in pool if p.score >= self.cut)


class ConsensusCamera(ScaleCamera):
    def propose(self, picture):
        low = self.base.locate([picture])[0]
        if not needs_detail(picture.size, low):
            return low, False
        return self.policy.apply(measure(self.base.net, picture, self.policy.views)), True
