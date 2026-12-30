"""Find ordered blocks of print in a single page, without a text layer.

Return half-open rectangles in the original raster, including margins for
the optical reader. A recurring gap between runs of ink separates newspaper
columns. Crossing print rejoins them locally. All tests are on the page
itself, without reading a question, a word or even the alphabet.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from PIL import Image


@dataclass(frozen=True, slots=True)
class Panel:
    box: tuple[int, int, int, int]
    column: int
    lines: int


def _intervals(mask, bridge=0):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    a = np.flatnonzero(edges == 1)
    b = np.flatnonzero(edges == -1)
    if not a.size:
        return []
    separate = np.flatnonzero(a[1:] - b[:-1] > bridge)
    return list(
        zip(
            a[np.r_[0, separate + 1]].tolist(),
            b[np.r_[separate, len(b) - 1]].tolist(),
            strict=True,
        )
    )


def _paper(page):
    if (
        not isinstance(page, Image.Image)
        or page.width * page.height > 16_000_000
        or min(page.size) < 2
    ):
        raise ValueError("Supply a bounded page")
    plane = np.asarray(page.convert("L"))
    h = np.bincount(plane.ravel(), minlength=256).astype(np.float64)
    if h[:128].sum() > h[128:].sum():
        plane = 255 - plane
        h = h[::-1]
    # Otsu between-group variance on grayscale. Reject almost blank paper.
    w = h.cumsum()
    m = (h * np.arange(256)).cumsum()
    delta = m * w[-1] - w * m[-1]
    threshold = (np.square(delta) / np.maximum(w * (w[-1] - w), 1)).argmax()
    return plane <= min(224, threshold)


def _divider(p):
    """Estimate a persistent gap with substantial ink on both sides, not a margin."""
    h, w = p.shape
    if w < 144 or h < 90:
        return None
    width = max(3, round(w * 0.014))
    u = int(0.36 * w)
    x = np.arange(u, w - u)
    d = np.pad(p.cumsum(axis=1, dtype=np.int32), ((0, 0), (1, 0)))
    blank = d[:, x - width // 2] == d[:, x + (width + 1) // 2]
    filled = (d[:, x] - d[:, x - w // 4] >= w * 0.012) & (
        d[:, x + w // 4] - d[:, x] >= w * 0.012
    )
    mass = filled.sum(axis=0)
    votes = (blank & filled).sum(axis=0)
    # Score with a weak preference for a centered strip, compare to its own exposure.
    strength = (votes - 1.9 * (mass - votes)) * (1 - 0.6 * np.abs(x / w - 0.5))
    i = int(strength.argmax())
    if votes[i] < max(48, h * 0.09) or votes[i] < mass[i] * 0.74:
        return None
    return int(x[i])


def _zones(p, cut):
    """Alternate full-width runs and column blocks without sorting disconnected columns by y."""
    h, w = p.shape
    if cut is None:
        yield 0, 0, w, h, 0
        return
    radius = max(2, round(0.007 * w))
    bridge = max(3, round(0.008 * w))
    crossing = p[:, cut - radius : cut + radius].any(axis=1)
    left = p[:, :cut].sum(axis=1) > w * 0.003
    right = p[:, cut:].sum(axis=1) > w * 0.003
    runs = []
    for a, b in _intervals(crossing, bridge):
        # Do not slice through an ascender or descender in the opposite column.
        if int(crossing[a:b].sum()) < 2:
            continue
        band = left | right
        i, j = a, b
        while i > 0 and a - i < bridge * 2 and band[i - 1]:
            i -= 1
        while j < h and j - b < bridge * 2 and band[j]:
            j += 1
        if runs and i <= runs[-1][1] + bridge:
            runs[-1] = (runs[-1][0], j)
        else:
            runs.append((i, j))
    bottom = 0
    for a, b in runs + [(h, h)]:
        if bottom < a:
            if (left[bottom:a] & right[bottom:a]).sum() < max(4, w * 0.032):
                yield 0, bottom, w, a, 0
            else:
                yield 0, bottom, cut, a, 1
                yield cut, bottom, w, a, 2
        if b > a:
            yield 0, a, w, b, 0
        bottom = b


def _rows(p):
    h, w = p.shape
    density = p.sum(axis=1)
    active = density >= max(1, w * 0.0015)
    segments = _intervals(active, min(2, int(w * 0.0016)))
    if not segments:
        return []
    body = max(3, min(int(np.median([b - a for a, b in segments])), 64))
    # Keep accents, punctuation and small runs with the nearest baseline.
    spans = []
    for a, b in segments:
        if (
            spans
            and a - spans[-1][1] <= max(1, int(body / 4))
            and (b - a < 0.43 * body or spans[-1][1] - spans[-1][0] < 0.43 * body)
        ):
            spans[-1] = (spans[-1][0], b)
        else:
            spans.append((a, b))
    rows = []
    for a, b in spans:
        idx = np.flatnonzero(p[a:b].any(axis=0))
        if idx.size >= 2:
            rows.append((int(idx[0]), a, int(idx[-1]) + 1, b))
    return rows


def _groups(rows):
    if not rows:
        return
    boxes = np.array(rows)
    widths = boxes[:, 2] - boxes[:, 0]
    length = float(np.percentile(widths, 86))
    leading = np.diff(boxes[:, 1])
    body = max(3, float(np.median(boxes[:, 3] - boxes[:, 1])))
    space = (
        max(1, float(np.median(boxes[1:, 1] - boxes[:-1, 3])))
        if len(rows) > 1
        else max(1, body * 0.3)
    )
    lead = max(1, float(np.median(leading))) if leading.size else body + space
    first = 0
    marks = 0.0
    for i, (left, t, r, b) in enumerate(rows):
        height = b - t
        approx = (r - left) / max(2, height * 0.45)
        if i > first:
            x, y, m, n = rows[i - 1]
            gap = t - n
            indent = left - x
            style = abs(height - (n - y)) > 0.43 * body
            new = (
                gap > space + max(0.33 * body, 2)
                or t - y > lead * 1.55
                or indent > 0.78 * body
                or indent < -2.2 * body
                or ((m - x) < 0.77 * length and m < r - 0.6 * body)
                or (style and max(height, n - y) > 1.27 * body)
                or i - first >= 15
                or marks + approx > 1440
            )
            if new:
                yield rows[first:i]
                first = i
                marks = 0.0
        marks += approx
    yield rows[first:]


def _margin(plane):
    """Separate tall marginalia from the main text but keep the original ink."""
    h, w = plane.shape
    runs = _intervals(plane.any(axis=0), max(2, round(0.009 * w)))
    if len(runs) < 2:
        return None
    x, r = runs[0]
    if r > 0.14 * w or r - x > 0.06 * w:
        return None
    rows = np.flatnonzero(plane[:, x:r].any(axis=1))
    top, bottom = int(rows.min()), int(rows.max() + 1)
    if bottom - top < max(0.13 * h, 7 * (r - x)):
        return None
    return (max(0, x - 2), max(0, top - 2), min(w, r + 2), min(h, bottom + 2))


def locate(page):
    """Locate blocks once. Numbers 1 and 2 denote the left and right column, 0 a single strip."""
    p = _paper(page)
    out = []
    start, stop = 0, p.shape[1]
    left_edge = _margin(p)
    right_edge = _margin(p[:, ::-1])
    sides = []
    if left_edge:
        start = left_edge[2]
        sides.append(Panel(left_edge, 0, 1))
    if right_edge:
        a, i, r, b = right_edge
        sides.append(Panel((stop - r, i, stop - a, b), 0, 1))
        stop -= r
    for x, y, r, b, col in _zones(p, _divider(p)):
        x = max(x, start)
        r = min(r, stop)
        tile = p[y:b, x:r]
        rows = _rows(tile)
        for group in _groups(rows):
            left = min(v[0] for v in group)
            top = group[0][1]
            right = max(v[2] for v in group)
            base = group[-1][3]
            if right - left < 2 or base - top < 2:
                continue
            h = max(1, round(0.18 * (base - top) / len(group)))
            # Avoid importing part of a neighboring block as an extra line.
            ix = rows.index(group[0])
            end = ix + len(group)
            lo = 0 if ix == 0 else (top + rows[ix - 1][3]) // 2
            hi = b - y if end == len(rows) else (base + rows[end][1]) // 2
            box = (
                x + max(0, left - h),
                y + max(lo, top - h),
                min(r, x + right + h),
                y + min(hi, base + h),
            )
            out.append(Panel(box, col, len(group)))
            if len(out) > 192:
                raise ValueError("Too many printed blocks on one page")
    return tuple(out + sides)
