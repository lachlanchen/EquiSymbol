"""A full-resolution check for returning a line of unnamed signs.

The concentration score is exact. The network's output, including its
confidence, is still a prediction. No image is redrawn on acceptance.
"""

from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
import cv2
from . import stream_mark_pitch as previous
from .stream_ink_crossings import crossings
from .stream_mark_line import valid
from .stream_run_camera import RunInput, Reader, Plan, plane

METHODS = ("pitch", "square", "ink", "mass")
BUDGET = 4_000_000


def components(gray):
    if gray.ndim != 2 or gray.dtype != np.uint8 or not 0 < gray.size <= BUDGET:
        raise ValueError("Expected at most four million gray samples")
    _, mask = cv2.threshold(gray, 0, 1, cv2.THRESH_OTSU | cv2.THRESH_BINARY)
    if 2 * int(mask.sum()) >= mask.size:
        np.subtract(1, mask, out=mask)
    n, cc = cv2.connectedComponents(mask, connectivity=8, ltype=cv2.CV_32S)
    if n <= 1:
        return ()
    areas = np.bincount(cc.ravel(), minlength=n)[1:]
    # The result does not depend on the component numbering.
    return tuple(map(int, areas))


def dominant(areas):
    if any(not isinstance(x, int) or isinstance(x, bool) or x <= 0 for x in areas):
        raise ValueError("Use strictly positive integer areas")
    total = sum(areas)
    return 0 < total <= BUDGET and 2 * sum(x * x for x in areas) >= total * total


def threshold(size, matched, t, mode):
    if mode not in METHODS or not 0.5 <= t <= 1:
        raise ValueError("Unknown confidence rule")
    if mode in ("square", "mass") and previous.near(*size):
        return 1 - (1 - t) ** 2
    return previous.cutoff(t, size, matched, "pitch")


def properties(image, p, limit, *, all_modes):
    if not p.count:
        return ()
    result = []
    boxes = p.boxes(image.size)
    reduce = all_modes and previous.regular(image.size, p.axis, boxes)
    for b in boxes:
        val = coarse = None
        sizes = ()
        if valid(b):
            if all_modes:
                val, coarse = previous.inspect_region(image, b, limit, reduce)
            else:
                gray = plane(image.crop(b))
                if gray.max() != gray.min():
                    val = crossings(gray)
            if val is not None and val > limit and (b[2] - b[0]) * (b[3] - b[1]) <= BUDGET:
                sizes = components(plane(image.crop(b)) if all_modes else gray)
        result.append((val, coarse, sizes))
    return tuple(result)


def allowed(p, size, properties, limit, t, mode):
    if not p.count:
        return False
    if len(properties) != p.count:
        raise ValueError("Incomplete region record")
    matched = previous.regular(size, p.axis, p.boxes(size))
    if p.confidence <= threshold(size, matched, t, mode):
        return False
    for full, small, areas in properties:
        if full is None:
            return False
        if full <= limit:
            continue
        if mode in ("square", "pitch"):
            if not matched or small is None or small > limit:
                return False
        elif p.confidence <= t or not dominant(areas):
            return False
    return True


@dataclass(frozen=True)
class Partition:
    reader: Reader
    limit: int
    method: str = "mass"

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError("Unknown method")
        previous.Partition(self.reader, self.limit)

    @property
    def threshold(self):
        return self.reader.threshold

    @property
    def digest(self):
        return self.reader.digest

    def propose(self, image):
        return replace(self.reader, threshold=0.5).plan(image)

    def plan(self, image):
        p = self.propose(image)
        if p.count:
            matched = previous.regular(image.size, p.axis, p.boxes(image.size))
            if p.confidence > threshold(image.size, matched, self.threshold, self.method):
                props = properties(image, p, self.limit, all_modes=self.method in ("square", "pitch"))
                if allowed(p, image.size, props, self.limit, self.threshold, self.method):
                    return p
        return Plan(-1, 0, p.confidence, ())


class InkInput(RunInput):
    def part(self, value):
        page, meta = super().part(value)
        if not isinstance(value, bytes) or meta.get("run_model") != self.reader.digest:
            return page, meta
        t = None
        if meta.get("mode") == "run":
            size, boxes, axis = meta["size"], meta["boxes"], meta["run_axis"]
            match = previous.regular(size, axis, boxes)
            t = threshold(size, match, self.reader.threshold, self.reader.method)
        return page, dict(
            meta, run_rule=self.reader.method, run_threshold=t, run_calibration=self.reader.threshold
        )


def mount(camera, reader, method="mass"):
    return InkInput(camera, Partition(reader, camera.limit, method))
