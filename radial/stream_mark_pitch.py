"""Selective cutting when image aspect and the learned cell pitches agree."""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
from .stream_ink_crossings import crossings
from .stream_mark_line import admissible, valid
from .stream_run_camera import H, Plan, Reader, RunInput, plane

METHODS = ("checked", "margin", "resolution", "pitch")


def near(width: int, height: int) -> bool:
    """The closer log aspect is that of one square rather than two."""
    return min(width, height) > 0 and max(width, height) ** 2 <= 2 * min(width, height) ** 2


def regular(size, axis, boxes):
    """Require both the predicted line direction and every resulting pitch."""
    if axis not in (0, 1) or len(boxes) < 2:
        return False
    major, minor = size[axis], size[1 - axis]
    return (
        major > minor > 0
        and (2 * major + minor) // (2 * minor) == len(boxes)
        and all(near(x1 - x0, y1 - y0) for x0, y0, x1, y1 in boxes)
    )


def cutoff(t, size, matched, method):
    if method not in METHODS or not 0.5 <= t <= 1:
        raise ValueError("Invalid decision rule")
    if method in ("margin", "pitch"):
        if near(*size):
            return (1 + t) / 2
        if matched:
            return 0.5
    return t


def inspect_region(image, box, limit, can_reduce):
    if not valid(box):
        return None, None
    g = plane(image.crop(box))
    if g.min() == g.max():
        return None, None
    raw = crossings(g)
    if raw <= limit or not can_reduce or max(g.shape) <= H:
        return raw, None
    h, w = g.shape
    reduced = cv2.resize(g, (min(w, H), min(h, H)), interpolation=cv2.INTER_AREA)
    return raw, crossings(reduced) if reduced.min() < reduced.max() else None


def decide_regions(p, size, t, levels, limit, method):
    if not p.count:
        return False
    sites = p.boxes(size)
    if len(levels) != len(sites):
        raise ValueError("Incomplete cells")
    matched = regular(size, p.axis, sites)
    if p.confidence <= cutoff(t, size, matched, method):
        return False
    check = method in ("resolution", "pitch") and matched
    return admissible(
        tuple((b if check and a is not None and a > limit else a) for a, b in levels), limit
    )


@dataclass(frozen=True)
class Partition:
    reader: Reader
    limit: int
    method: str = "pitch"

    def __post_init__(self):
        if (
            self.method not in METHODS
            or not isinstance(self.limit, int)
            or isinstance(self.limit, bool)
            or self.limit < 0
        ):
            raise ValueError("Invalid segmentation decision")
        if not (0.8 <= self.reader.threshold <= 1):
            raise ValueError("Missing previous calibration")

    @property
    def threshold(self):
        return self.reader.threshold

    @property
    def digest(self):
        return self.reader.digest

    def propose(self, image):
        # Reuse the single forward pass and unchanged dynamic seam solver.
        return replace(self.reader, threshold=0.5).plan(image)

    def detail(self, image, p):
        if not p.count:
            return ()
        boxes = p.boxes(image.size)
        reduce = regular(image.size, p.axis, boxes)
        return tuple(inspect_region(image, b, self.limit, reduce) for b in boxes)

    def plan(self, image):
        p = self.propose(image)
        levels = self.detail(image, p)
        if decide_regions(p, image.size, self.threshold, levels, self.limit, self.method):
            return p
        return Plan(-1, 0, p.confidence, ())


class PitchInput(RunInput):
    def part(self, value):
        out, meta = super().part(value)
        if not isinstance(value, bytes) or meta.get("run_model") != self.reader.digest:
            return out, meta
        base = self.reader.threshold
        # A refused cut carries the base calibration only. An accepted one
        # reports the effective threshold actually used for that image.
        t = None
        if meta.get("mode") == "run":
            match = regular(meta["size"], meta["run_axis"], meta["boxes"])
            t = cutoff(base, meta["size"], match, self.reader.method)
        return out, dict(meta, run_calibration=base, run_rule=self.reader.method, run_threshold=t)


def mount(camera, reader, method="pitch"):
    return PitchInput(camera, Partition(reader, camera.limit, method))
