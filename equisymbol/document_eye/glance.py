"""Choose high-resolution bands of a page without reading a transcription.

Each source mark votes for all the windows which contain it and its guard
region. Four corner updates replace enumeration over mark × window pairs.
For any fixed vertical interval only the best horizontal placement can win.
The remaining problem is a resource-constrained interval schedule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from PIL import Image

PITCH = (32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048)
SLOTS = 7
QUANTUM = 1 << 20
WIDTH = 1024
ROW = 128


class Band(NamedTuple):
    x: int
    y: int
    pitch: int
    cost: int
    units: int

    @property
    def bounds(self):
        return (
            self.x,
            self.y,
            self.x + 16 * self.pitch,
            self.y + 2 * self.cost * self.pitch,
        )

    def clip(self, size):
        w, h = size
        x, y, a, b = self.bounds
        return max(x, 0), max(y, 0), min(w, a), min(h, b)

    def value(self, size):
        x, y, a, b = self.clip(size)
        return self.units * (size[0] * size[1] + 1) + (a - x) * (b - y)


@dataclass(frozen=True)
class Plan:
    size: tuple[int, int]
    bands: tuple[Band, ...]

    @property
    def score(self):
        return sum(b.units for b in self.bands) / QUANTUM

    @property
    def area(self):
        return sum(
            (r - left) * (b - t)
            for left, t, r, b in [e.clip(self.size) for e in self.bands]
        )

    def placements(self):
        start = 0
        end = 0
        for b in self.bands:
            if b.pitch not in PITCH or b.cost < 1 or b.units < 0:
                raise ValueError("Invalid band")
            x, y, a, z = b.clip(self.size)
            if not (x < a and end <= y < z) or b.cost + start > SLOTS:
                raise ValueError("Reused or out-of-bounds source band")
            # Trim only the part falling beyond the source and leave it white.
            # This avoids allocating a potentially huge off-page rectangle.
            r = 64 / b.pitch
            left, t = round((x - b.x) * r), round((y - b.y) * r)
            left, t = min(WIDTH - 1, left), min(ROW * b.cost - 1, t)
            u, v = max(left + 1, round((a - b.x) * r)), max(t + 1, round((z - b.y) * r))
            yield (x, y, a, z), (left, ROW * start + t, u, ROW * start + v)
            end = z
            start += b.cost

    def render(self, image):
        if image.size != self.size or image.mode != "RGB":
            raise ValueError("Use the oriented RGB page at the measured dimensions")
        if not self.bands:
            return image
        frame = Image.new("RGB", (WIDTH, ROW * SLOTS), "white")
        for src, (left, t, r, b) in self.placements():
            portion = image.resize((r - left, b - t), Image.Resampling.BICUBIC, box=src)
            frame.paste(portion, (left, t))
        return frame

    def record(self):
        return dict(
            page=list(self.size),
            score=self.score,
            covered_pixels=self.area,
            bands=[
                dict(
                    x=b.x,
                    y=b.y,
                    pitch=b.pitch,
                    cost=b.cost,
                    units=b.units,
                    source=list(src),
                    destination=list(dst),
                )
                for b, (src, dst) in zip(self.bands, self.placements(), strict=True)
            ],
        )


def schedule(size, candidates, slots=SLOTS):
    """columns: x, y, pitch, cost, units. First winning prefix breaks exact ties."""
    if not 1 <= slots <= SLOTS:
        raise ValueError("Outside viewing allowance")
    w, h = size
    items = np.asarray(candidates, np.int64).reshape(-1, 5)
    if not len(items):
        return Plan(size, ())
    x, y, u, k, v = items.T
    top = np.maximum(y, 0)
    end = np.minimum(y + 2 * k * u, h)
    area = (np.minimum(x + 16 * u, w) - np.maximum(x, 0)) * (end - top)
    if w * h > 64_000_000 or not np.all(
        (area > 0) & (end > top) & (k > 0) & (u > 0) & (v >= 0) & (v <= 8192 * QUANTUM)
    ):
        raise ValueError("Invalid window extent, score or cost")
    # Rewards in any valid prefix count each site at most once. The multiplier
    # dominates the *sum* of the areas because vertical intervals are disjoint.
    order = np.argsort(end, kind="stable")
    k = k[order]
    gain = (v * (w * h + 1) + area)[order]
    previous = np.searchsorted(end[order], top[order], side="right")
    scores = np.zeros((slots + 1, len(items) + 1), np.int64)
    for b in range(1, slots + 1):
        values = gain + scores[np.maximum(0, b - k), previous]
        values[k > b] = 0
        scores[b, 1:] = np.maximum.accumulate(values)
    if scores[-1, -1] <= w * h:
        return Plan(size, ())
    b = slots
    i = len(items)
    chosen = []
    while scores[b, i] > 0:
        j = int(np.searchsorted(scores[b], scores[b, i], side="left")) - 1
        chosen.append(Band(*items[order[j]].tolist()))
        b -= k[j]
        i = previous[j]
    return Plan(size, tuple(reversed(chosen)))


def rectangles(x0, x1, y0, y1, weights, nx, ny):
    """Inclusive spans on an origin lattice. All inputs are integral."""
    valid = (x0 <= x1) & (y0 <= y1) & (weights > 0)
    w = nx + 1
    a, b, c, d, s = (v[valid] for v in (x0, x1, y0, y1, weights))
    lx, rx = a, b + 1
    ty, by = c * w, (d + 1) * w
    keys = np.concatenate((ty + lx, by + rx, ty + rx, by + lx))
    delta = np.concatenate((s, s, -s, -s))
    # Each sum is below 2^36, hence exact also in bincount's binary64 accumulator.
    x = np.bincount(keys, weights=delta, minlength=(ny + 1) * w).astype(np.int64)
    grid = x.reshape(ny + 1, w)[:-1, :-1]
    return grid.cumsum(axis=0).cumsum(axis=1)


def weighted(size, frames, probability, pitch, slots):
    w, h = size
    u = pitch
    nx, ny = (w + u - 1) // u, (h + u - 1) // u
    a, b, c, d = frames.T
    height = d - b
    # Twice-pixel coordinates keep half-height margins and edges exact.
    du = 2 * u
    lx = (np.minimum(2 * w, 2 * c + height) + du - 1) // du - 1
    rx = np.maximum(0, 2 * a - height) // du + 15
    ty = (np.minimum(2 * h, 2 * d + height) + du - 1) // du - 1
    by = np.maximum(0, 2 * b - height) // du
    votes = np.rint(
        QUANTUM * probability * np.minimum(1.0, 64 * height / (u * 24)) ** 2
    ).astype(np.int64)
    x = (np.arange(nx + 15) - 15) * u
    width = np.minimum(w, x + 16 * u) - np.maximum(x, 0)
    for k in range(1, slots + 1):
        rows = 2 * k
        y = (np.arange(ny + rows - 1) + 1 - rows) * u
        sums = rectangles(lx, rx, ty, by + rows - 1, votes, len(x), len(y))
        columns = np.argmax(sums * (w + 1) + width[None, :], axis=1)
        totals = sums[np.arange(len(y)), columns]
        yield np.column_stack(
            (x[columns], y, np.full_like(y, u), np.full_like(y, k), totals)
        )


def choose(size, frames, probability, *, pitches=PITCH, slots=SLOTS):
    """Plan with the predictor's site probabilities, without answer strings."""
    size = tuple(map(int, size))
    data = np.asarray(frames)
    p = np.asarray(probability, np.float64)
    if (
        len(size) != 2
        or min(size) < 1
        or max(size) > 32768
        or size[0] * size[1] > 64_000_000
        or p.ndim != 1
        or len(p) > 8192
        or data.shape != (len(p), 4)
        or data.dtype.kind not in "iu"
        or not np.all((p >= 0) & (p <= 1))
        or not pitches
        or any(u not in PITCH for u in pitches)
        or not 1 <= slots <= SLOTS
    ):
        raise ValueError("Invalid visual evidence")
    data = data.astype(np.int64)
    if (
        np.any(data[:, :2] < 0)
        or np.any(data[:, 2:] <= data[:, :2])
        or np.any(data[:, 2:] > size)
    ):
        raise ValueError("Invalid mark")
    if not len(p) or not p.any():
        return Plan(size, ())
    groups = [v for u in pitches for v in weighted(size, data, p, u, slots)]
    return schedule(size, np.concatenate(groups), slots)
