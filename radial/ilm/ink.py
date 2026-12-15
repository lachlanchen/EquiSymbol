"""A visual key, full field of glyphs and a protected lift of one original interval.

The representation has no text metadata. Every position contains its measured
ink, a little geometry and its distance to the automatic row boundaries.
"""

from __future__ import annotations

import cv2
import numpy as np

from .paper import Layout
from .language import Tape, Copy
from ..stream_folio import Glyph
from ..stream_scroll import Address

MAX_KEY = 24
MAX_SPAN = 32
SIDE = 16
SAMPLE = SIDE * SIDE
GEOM = 12
SIZE = SAMPLE + GEOM


def grey(ink: Glyph):
    """Return a dense positive-ink view, compositing against paper before measuring."""
    raw = ink.pixels()
    level = 255 - cv2.cvtColor(raw, cv2.COLOR_RGBA2GRAY)
    alpha = raw[:, :, 3]
    if alpha.min() != 255:
        level = ((level.astype(np.uint16) * alpha + 127) // 255).astype(np.uint8)
    return level


def measure(ink: Glyph):
    """Contrast-normalized silhouette plus geometry. Preserve the original RGBA object."""
    pic = grey(ink)
    high = int(pic.max())
    h, w = pic.shape
    area = np.zeros(SIZE, dtype=np.uint8)
    if high < 16:
        return area
    x, y, dx, dy = cv2.boundingRect((pic >= max(16, high // 4)).astype(np.uint8))
    crop = pic[y : y + dy, x : x + dx]
    sl = cv2.resize(crop, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    if high < 255:
        sl = ((sl.astype(np.uint16) * 255 + high // 2) // high).astype(np.uint8)
    area[:SAMPLE] = sl.ravel()
    area[SAMPLE:-2] = (
        high,
        round(255 * w / (w + h)),
        round(255 * dx / (dx + dy)),
        round(255 * x / w),
        round(255 * y / h),
        round(255 * (x + dx) / w),
        round(255 * (y + dy) / h),
        round(float(pic.mean())),
        round(float(sl.mean())),
        round(255 * dx * dy / (w * h)),
    )
    return area


def shapes(cells):
    if not cells:
        raise ValueError("Expected a visual key or a nonempty page")
    return np.stack([measure(c) for c in cells])


def bands(samples, line):
    """Append distance-to-edge features in the reading order, independent of visual identity."""
    n = len(line)
    if samples.shape != (n, SIZE) or n == 0:
        raise ValueError("Need one row label per glyph")
    j = np.arange(n)
    changes = np.diff(np.asarray(line))
    if (changes < 0).any():
        raise ValueError("Line labels must be in reading order")
    a = np.maximum.accumulate(np.where(np.r_[1, changes] != 0, j, 0))
    b = np.minimum.accumulate(np.where(np.r_[changes, 1] != 0, j, n)[::-1])[::-1]
    samples[:, -2] = np.minimum(255, (j - a) * 16)
    samples[:, -1] = np.minimum(255, (b - j) * 16)
    return samples


def key(cells):
    if not 1 <= len(cells) <= MAX_KEY:
        raise ValueError(f"Choose a key of one to {MAX_KEY} glyphs")
    return bands(shapes(cells), np.zeros(len(cells), dtype=int))


def features(layout: Layout, view="phase"):
    channel = ("phase", "rate").index(view)
    visual = layout.stream(view)
    lines = []
    rectangles = []
    for i, r in enumerate(layout.bands):
        boxes = r[channel]
        lines.extend([i] * len(boxes))
        rectangles.extend(boxes)
    code = bands(shapes(visual.cells), lines)
    return visual, code, np.asarray(lines, dtype=np.int32), np.asarray(rectangles, dtype=np.int32)


def ribbon(page: Tape):
    """Accept existing tapes too. Each part is one row unless the caller supplied a photo layout."""
    line = np.zeros(len(page), dtype=np.int32)
    for i, entry in enumerate(page.doc.index):
        line[entry["start"] : entry["stop"]] = i
    return bands(shapes(page.cells), line), line


def lift(page, index, length):
    if index < 0 or not 1 <= length <= MAX_SPAN or index + length > len(page):
        raise ValueError("Invalid predicted interval")
    address = Address(index, length)
    content = address.cells(page.cells)
    return Copy(page.fingerprint, address.pack(), content.fingerprint).apply(page)


def spans(boxes, line):
    """Enclosing rectangles in start-major order, with a same-line validity mask."""
    r = np.asarray(boxes)
    labels = np.asarray(line)
    n = len(r)
    if r.shape != (n, 4) or labels.shape != (n,) or n == 0 or (np.diff(labels) < 0).any():
        raise ValueError("Invalid page geometry")
    last = np.arange(n)[:, None] + np.arange(MAX_SPAN)
    rows = r[last.clip(max=n - 1)]
    lo = np.minimum.accumulate(rows[:, :, :2], axis=1)
    hi = np.maximum.accumulate(rows[:, :, 2:], axis=1)
    valid = (last < n) & (labels[:, None] == labels[last.clip(max=n - 1)])
    return np.concatenate((lo, hi), axis=2), valid


def best_span(positions, reference):
    """Use reference coordinates only for training labels or a post-freeze geometric ceiling."""
    boxes, valid = positions
    l0, t0, r0, b0 = reference
    y = (t0 + b0) / 2
    good = (
        valid
        & (boxes[:, :, 1] <= y)
        & (y < boxes[:, :, 3])
        & (boxes[:, :, 0] < r0)
        & (l0 < boxes[:, :, 2])
    )
    idx = np.flatnonzero(good)
    if not len(idx):
        return -1
    a, b, r, d = boxes.reshape(-1, 4)[idx].astype(np.float64).T
    w = np.minimum(r0, r) - np.maximum(l0, a)
    h = np.minimum(b0, d) - np.maximum(t0, b)
    z = w * h
    inter = z / ((r - a) * (d - b) + (r0 - l0) * (b0 - t0) - z)
    eligible = 2 * w >= np.maximum(r, r0) - np.minimum(a, l0)
    if not eligible.any():
        return -1
    return int(idx[np.where(eligible, inter, -1.0).argmax()])
