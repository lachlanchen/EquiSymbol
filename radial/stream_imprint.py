"""Right-hand evidence and open optical spelling of vertical book captions."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median

import numpy as np
import cv2

from .stream_folio import Glyph, Folio
from .stream_caption import grayscale


def _edges(a, threshold):
    ys = np.flatnonzero(a >= threshold)
    return np.split(ys, np.flatnonzero(np.diff(ys) > 1) + 1) if len(ys) else ()


def _window(v, around, radius):
    ids = np.arange(max(0, round(around - radius)), min(len(v), round(around + radius) + 1))
    if not len(ids):
        return round(around), 0.0
    scores = v[ids]
    key = scores - 0.06 * abs(ids - around) / max(1, radius)
    i = int(ids[key.argmax()])
    return i, float(v[i])


def _right(ink, boxes):
    """Find the ruling pair beside the dominant column by long vertical runs."""
    h, w = ink.shape
    x = median([(b[0] + b[2]) / 2 for b in boxes])
    proj = (ink > 0.35).mean(0)
    sep = 0.049 * w
    left = x + 0.089 * w
    choices = []
    for sign in (0, 1):
        i, p = _window(proj, left + sign * sep, 0.026 * w)
        j, q = _window(proj, i + (1 - 2 * sign) * sep, 0.005 * w)
        a, b = sorted((i, j))
        choices.append((p + q, a, b))
    score, a, b = max(choices)
    if score < 0.28:
        return int(left), int(left + sep)
    return a, b


def _strips(patch, cell):
    """Find a minimum cost partition of occupied scanlines, no word list."""
    n, m = patch.shape
    y = (patch > 0.35).sum(axis=1) > 0
    ys = np.flatnonzero(y)
    if not len(ys) or cell < 1:
        return []
    yy = ys.astype("f4")
    cuts = np.flatnonzero(np.diff(ys) > 1)
    pool = set([int(ys[0]), int(ys[-1] + 1)])
    for k in cuts:
        pool.add(int((ys[k] + ys[k + 1] + 1) // 2))
    # Include cheap cuts within touching neighboring glyphs.
    if n > cell * 1.25:
        cost = (patch > 0.35).sum(1)
        for j in range(int(ys[0] + cell * 0.54), int(ys[-1] - cell * 0.44)):
            if cost[j] > max(1, 0.111 * cell):
                continue
            if cost[j] > 0 and cost[j] <= min(cost[j - 1], cost[j + 1]):
                pool.add(j)
    pool = sorted(pool)
    dp = {pool[0]: (0.0, [])}
    for j, b in enumerate(pool[1:], 1):
        candidates = []
        cut_cost = 0.0 if b > ys[-1] else 2.5 * min(y[b - 1], y[b])
        for a in pool[:j]:
            if a not in dp:
                continue
            lo, hi = np.searchsorted(yy, [a, b])
            if lo >= hi:
                continue
            top, t = int(ys[lo]), int(ys[hi - 1]) + 1
            height = (t - top) / cell
            if height > 1.58 and a != pool[j - 1]:
                continue
            init, path = dp[a]
            # An internal large gap is unlikely inside a typical character.
            gap = max(np.diff(ys[lo:hi]), default=1) / cell
            penalty = (height - 1.0) ** 2 + 1.4 * max(0, gap - 0.18) ** 2
            candidates.append((init + penalty + cut_cost, path + [(top, t)]))
        if candidates:
            dp[b] = min(candidates)
    return dp.get(pool[-1], (0.0, []))[1]


def _crop(frame, box, method, line):
    return Glyph.from_image(frame.crop(box), box=box, line=line, method=method)


@dataclass(frozen=True)
class Imprint:
    index: int
    evidence: Glyph | None
    letters: Folio


def vertical(frame, items, indices):
    """Locate ruled strips and keep both the uncut print and individual symbols."""
    indices = tuple(indices)
    if not indices:
        return ()
    if (
        len(indices) > 128
        or len(set(indices)) != len(indices)
        or min(indices) < 0
        or max(indices) >= len(items)
    ):
        raise ValueError("Expected distinct drawing indices")
    gray = grayscale(frame)
    ink = (255.0 - np.asarray(gray, dtype=np.float32)) / 255.0
    h, w = ink.shape
    a, b = _right(ink, [items[i].box for i in indices])
    if min(w, h) < 96 or a < 0 or b >= w or b - a < 7:
        return tuple(Imprint(i, None, Folio(())) for i in indices)
    answers = []
    for i in indices:
        y = sum(items[i].box[1::2]) / 2
        ds = max(2, round(w * 0.006))
        local = (ink[max(0, round(y - 0.11 * w)) : round(y + 0.11 * w)] > 0.32).mean(0)
        left, p = _window(local, a, ds * 1.4)
        r, q = _window(local, b, ds * 1.4)
        sep = round(0.049 * w)
        if r - left < sep * 0.86 or r - left > sep * 1.15:
            if p < q:
                left = r - sep
            else:
                r = left + sep
        x = (left + r) / 2
        half = round(0.018 * w)
        x0, x1 = max(0, round(x) - half), min(w, round(x) + half)
        step = w * 0.131
        profile = (ink[:, x0:x1] > 0.31).mean(1)
        top, s = _window(profile, y - step * 0.50, step * 0.21)
        bot, e = _window(profile, y + step * 0.50, step * 0.21)
        if s < 0.50 and e > 0.50:
            top = bot - round(step)
        if e < 0.50 and s > 0.50:
            bot = top + round(step)
        if (s < 0.50 and e < 0.50) or not 0.88 * step < bot - top < 1.12 * step:
            top, bot = round(y - step * 0.5), round(y + step * 0.5)
        pad = max(1, round(0.006 * w))
        y0, y1 = max(0, top + pad), min(h, bot - pad)
        if x0 >= x1 or y0 >= y1:
            answers.append(Imprint(i, None, Folio(())))
            continue
        extent = (x0, y0, x1, y1)
        evidence = _crop(frame, extent, "caption-strip", i)
        patch = ink[y0:y1, x0:x1].copy()
        n, cc, stats, _ = cv2.connectedComponentsWithStats((patch > 0.32).astype("u1"))
        if n > 1:
            remove = (stats[:, 4] < max(2, round(0.0000025 * w * w))) | (
                stats[:, 2] > 0.82 * patch.shape[1]
            )
            remove[0] = False
            patch[remove[cc]] = 0
        parts = []
        for lo, hi in _strips(patch, 0.0219 * w):
            xx = np.where((patch[lo:hi] > 0.35).any(axis=0))[0]
            if not len(xx):
                continue
            x2, x3 = int(xx[0]) + x0, int(xx[-1]) + 1 + x0
            if (x3 - x2) * (hi - lo) < 0.000018 * w * w:
                continue
            small = (x2, lo + y0, x3, hi + y0)
            parts.append(_crop(frame, small, "vertical-letter", i))
        answers.append(Imprint(i, evidence, Folio(tuple(parts))))
    return tuple(answers)
