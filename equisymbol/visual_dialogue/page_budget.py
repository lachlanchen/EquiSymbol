"""Allocate a rectangular visual budget without discarding any ink.

The guarantee concerns geometry at the input to the normal image sampler.
Bicubic sampling and the language model itself need not preserve every mark.
"""

from dataclasses import dataclass

import numpy as np
from PIL import Image

from . import page_phase, reading_field

DEN = 128
STEPS = 4 * DEN
PATCH = reading_field.PITCH
BUDGETS = (896, 1280, 2560)
ALL = np.arange(1, STEPS + 1, dtype=np.int64)


def _up(n, d):
    return (n + d - 1) // d


@dataclass(frozen=True)
class Axis:
    """Disjoint white intervals. Store edge and internal clearances separately."""

    size: int
    gaps: tuple  # (begin, end, minimum camera pixels)

    @classmethod
    def from_ink(cls, vector, margins_only):
        active = np.asarray(vector, bool)
        if active.ndim != 1 or len(active) == 0:
            raise ValueError("A nonempty projection is required")
        # Sentinel ink lines identify both boundary gaps.
        edges = np.flatnonzero(np.diff(np.r_[True, active, True]))
        gaps = []
        for a, b in edges.reshape(-1, 2).tolist():
            edge = a == 0 or b == len(active)
            if edge or not margins_only:
                gaps.append((a, b, 16 if edge else 8))
        return cls(len(active), tuple(gaps))

    def spans(self):
        """All minimum spans in one pass over the run-length histogram."""
        out = np.full(STEPS, self.size, np.int64)
        for target in (16, 8):
            lengths = np.array(
                [b - a for a, b, t in self.gaps if t == target], np.int64
            )
            if not lengths.size:
                continue
            lengths.sort()
            total = np.r_[np.int64(0), lengths.cumsum()]
            threshold = _up(target * DEN, ALL)
            index = np.searchsorted(lengths, threshold)
            # Keep all short gaps. Clip every remaining gap to the threshold.
            out -= total[-1] - total[index] - (len(lengths) - index) * threshold
        return out

    def places(self, tick):
        if not isinstance(tick, int) or not 0 <= tick <= STEPS:
            raise ValueError("Missing screen scale")
        if not tick:
            return tuple((i, i) for i in range(self.size))
        keep = np.ones(self.size, bool)
        for a, b, t in self.gaps:
            from_here = a + _up(t * DEN, tick)
            keep[from_here:b] = False
        return tuple((i, j) for j, i in enumerate(np.flatnonzero(keep).tolist()))


def _scale(size, budget):
    w, h = size
    r, c = reading_field.grid(size, budget)
    return min((c * PATCH * DEN) // w, (r * PATCH * DEN) // h), (r, c)


def choose(x, y, budget):
    """Search the nonmonotone discrete choices. Return lower and upper ticks."""
    if budget not in BUDGETS:
        raise ValueError("Use one supported grid budget")
    original, grid = _scale((x.size, y.size), budget)
    base = min(original, STEPS)
    widths, heights = x.spans(), y.spans()
    # At each candidate scale, any integer grid obeying the gap floors
    # has to fit at least these two separate lower bounds.
    min_area = _up(widths * ALL, PATCH * DEN) * _up(heights * ALL, PATCH * DEN)
    valid = np.flatnonzero(min_area <= budget)
    top = int(valid[-1]) + 1 if valid.size else 0
    if top < base:
        raise ArithmeticError("The proposed bound excludes an existing layout")
    for i in valid[::-1].tolist():
        k = i + 1
        if k <= base:
            break
        size = int(widths[i]), int(heights[i])
        actual, shape = _scale(size, budget)
        if actual >= k:
            return dict(
                original=original, tick=k, ceiling=top, grid=shape, achieved=actual
            )
    # Zero identifies the exact identity map, even at sub-grid scales.
    return dict(original=original, tick=0, ceiling=top, grid=grid, achieved=original)


def project(image, budget=896, *, margins_only=False):
    """Return the new image, an exact inverse on source RGB and the bound."""
    if (
        not isinstance(image, Image.Image)
        or image.mode != "RGB"
        or min(image.size) < 1
        or max(image.size) > 16384
        or image.width * image.height > 16_000_000
        or budget not in BUDGETS
    ):
        raise ValueError("Use a supported RGB page and visual budget")
    src = np.asarray(image)
    used = (src != 255).any(axis=2)
    x = Axis.from_ink(used.any(axis=0), margins_only)
    y = Axis.from_ink(used.any(axis=1), margins_only)
    if not used.any():
        original, grid = _scale(image.size, budget)
        record = dict(
            original=original, tick=0, ceiling=None, grid=grid, achieved=original
        )
    else:
        record = choose(x, y, budget)
    cols, rows = x.places(record["tick"]), y.places(record["tick"])
    dst = src[np.ix_([i for i, _ in rows], [i for i, _ in cols])]
    out = Image.fromarray(dst)
    inverse = page_phase.Projection(
        *image.size, cols, rows, out.size, page_phase._sha(image), page_phase._sha(out)
    )
    if inverse.recover(out).tobytes() != image.tobytes():
        raise ArithmeticError("The recovered image changed")
    record.update(
        budget=budget,
        denominator=DEN,
        old_size=image.size,
        new_size=out.size,
        margins_only=margins_only,
        tight=record["ceiling"] == min(record["achieved"], STEPS)
        if record["ceiling"] is not None
        else None,
    )
    return out, inverse, record
