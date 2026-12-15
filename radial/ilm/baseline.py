"""Directed em rectangles for PDF supervision. No PDF dependency at inference.

Page coordinates increase down the display. The baseline and writing vector
must be transformed *before* using an ascent. Taking a scaled bounding box
from the unrotated text extractor can put a label on the next line.
"""

from __future__ import annotations

import math


def cell(origin, advance, point_size, ascent, descent, *, direction=(1.0, 0.0)):
    """An axis-aligned display rectangle around one directed advance.

    Sizes and advances must be in the units of the transformed origin.
    Ascent/descent are design values from the same font, positive/negative.
    """
    x, y = map(float, origin)
    dx, dy = map(float, direction)
    width, height, a, d = map(float, (advance, point_size, ascent, descent))
    norm = math.hypot(dx, dy)
    if not (
        all(map(math.isfinite, (x, y, dx, dy, norm, width, height, a, d, a - d)))
        and norm > 0
        and width > 0
        and height > 0
        and a > 0 > d
    ):
        raise ValueError("Expected a nonzero baseline, a printed advance and signed font metrics")
    dx, dy = dx / norm, dy / norm
    lo, hi = (height * (f / (a - d)) for f in (d, a))
    # The upward normal to (1,0) in display coordinates is (0,-1).
    corners = [(x + i * dx + j * dy, y + i * dy - j * dx) for i in (0.0, width) for j in (lo, hi)]
    if not all(math.isfinite(v) for row in corners for v in row):
        raise ValueError("Overflow in transformed corners")
    u, v = zip(*corners)
    return (min(u), min(v), max(u), max(v))
