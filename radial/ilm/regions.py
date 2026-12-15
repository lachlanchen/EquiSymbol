"""Teach a reader with arbitrary printed regions, without naming any glyphs.

The sensor supplies rectangles in its own reading order. Labels here belong
to training or evaluation. Inference by address never needs a reference box.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .ink import spans, MAX_SPAN
from .paper import Layout
from ..stream_scroll import Address, EXTENT


def rectangle(box):
    z = np.asarray(box, dtype=np.float64)
    if z.shape != (4,) or not np.isfinite(z).all() or not np.all(z[:2] < z[2:]):
        raise ValueError("Expected finite increasing rectangle corners")
    return z


def overlap(box, reference):
    """Horizontal IoU, area IoU and interior vertical centre on half-open rectangles."""
    a, b, c, d = rectangle(box)
    x, y, u, v = rectangle(reference)
    w = max(min(c, u) - max(a, x), 0.0)
    h = max(min(d, v) - max(b, y), 0.0)
    return (
        float(w / (u - x + c - a - w)),
        float(w * h / ((c - a) * (d - b) + (u - x) * (v - y) - w * h)),
        bool(2 * b <= y + v < 2 * d),
    )


@dataclass(frozen=True)
class Projection:
    address: Address
    box: tuple[int, int, int, int]
    horizontal: float
    area: float
    vertical: bool

    @property
    def hit(self):
        return self.vertical and min(self.horizontal, self.area) >= 0.5

    @property
    def index(self):
        return self.address.left * MAX_SPAN + self.address.length - 1


class Grid:
    """A page index. Each label projects to a contiguous interval on a single line."""

    def __init__(self, boxes, lines):
        b, lane = np.asarray(boxes), np.asarray(lines)
        if (
            b.ndim != 2
            or b.shape[1] != 4
            or lane.shape != (len(b),)
            or not 1 <= len(b) <= EXTENT
            or b.dtype.kind not in "iu"
            or lane.dtype.kind not in "iu"
            or (lane < 0).any()
            or (lane[1:] < lane[:-1]).any()
            or (b < 0).any()
            or not (b[:, :2] < b[:, 2:]).all()
            or int(b.max()) > 2147483647
            or int(lane.max()) > 2147483647
        ):
            raise ValueError("Require integer page rectangles in line order")
        self.boxes = b.astype(np.int32)
        self.lines = lane.astype(np.int32)
        self.boxes.setflags(write=False)
        self.lines.setflags(write=False)
        windows, ok = spans(self.boxes, self.lines)
        self._windows = windows.reshape(-1, 4)
        self._ok = ok.ravel()

    @classmethod
    def from_layout(cls, page: Layout, view="phase"):
        k = ("phase", "rate").index(view)
        boxes = []
        lines = []
        for i, pair in enumerate(page.bands):
            boxes.extend(pair[k])
            lines.extend([i] * len(pair[k]))
        return cls(boxes, lines)

    def slice(self, address: Address):
        i, n = address.left, address.length
        if (
            i < 0
            or n < 1
            or n > MAX_SPAN
            or i + n > len(self.lines)
            or self.lines[i] != self.lines[i + n - 1]
        ):
            raise ValueError("Not a complete within-line interval")
        return self.boxes[i : i + n]

    def centres(self, address: Address, xy):
        """Return one bool per physical point. Gaps inside an interval remain gaps."""
        locations = np.asarray(xy, dtype=np.float64)
        if locations.size == 0:
            return np.zeros(0, dtype=bool)
        if locations.ndim != 2 or locations.shape[1] != 2 or not np.isfinite(locations).all():
            raise ValueError("Expected a list of two-dimensional points")
        x, y = locations.T
        a, b, c, d = self.slice(address).T[:, :, None]
        return ((a <= x) & (x < c) & (b <= y) & (y < d)).any(0)

    def nearest(self, reference):
        """Maximal area IoU requiring vertical centre and horizontal overlap.

        Flattening in start-major, length-minor order settles ties. May give
        a low-quality interval. Callers must explicitly decide whether to
        supervise on it.
        """
        x, y, u, v = rectangle(reference)
        a, b, c, d = self._windows.T
        eligible = self._ok & (b <= (y + v) * 0.5) & ((y + v) * 0.5 < d) & (x < c) & (a < u)
        site = np.flatnonzero(eligible)
        if not len(site):
            return None
        aa, bb, cc, dd = self._windows[site].astype(np.float64).T
        intersection = (np.minimum(u, cc) - np.maximum(x, aa)) * (np.minimum(v, dd) - np.maximum(y, bb))
        i = int(
            site[
                int(np.argmax(intersection / ((u - x) * (v - y) + (cc - aa) * (dd - bb) - intersection)))
            ]
        )
        pos, width = divmod(i, MAX_SPAN)
        box = tuple(map(int, self._windows[i]))
        return Projection(Address(pos, width + 1), box, *overlap(box, reference))
