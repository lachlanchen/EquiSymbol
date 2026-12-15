"""Move from learned center peaks to ordered, reversible original-image rectangles."""

from dataclasses import dataclass
import numpy as np

MINIMUM = 0.25
MAXLINE = 8192


@dataclass(frozen=True)
class Center:
    index: int
    mass: float
    x: float
    advance: float
    space: float


def centers(logits):
    """One local maximum per center. Take the earlier pixel on exact top ties."""
    a = np.asarray(logits, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 4 or not np.isfinite(a).all():
        raise ValueError("Need finite location rows")
    gate = 1 / (1 + np.exp(-np.clip(a[:, [0, 3]], -60, 60)))
    p = gate[:, 0]
    if not len(p):
        return ()
    at = np.flatnonzero((p >= MINIMUM) & (p > np.r_[-1, p[:-1]]) & (p >= np.r_[p[1:], -1]))
    step = np.clip(a[:, 1], -0.5, 0.5)
    widths = 16 * np.exp(np.clip(a[:, 2], -2, 1.4))
    taken = {}
    for j in sorted(at, key=lambda t: (-p[t], t)):
        x = (float(j) + 0.5 + float(step[j])) * 2
        w = float(widths[j])
        # Reject a split decision on a broad advance. Avoid a quadratic all-pairs comparison.
        neighborhood = [taken[k] for k in range(int(j) - 21, int(j) + 22) if k in taken]
        if any(abs(c.x - x) < 0.30 * (c.advance + w) for c in neighborhood):
            continue
        taken[int(j)] = Center(int(j), float(p[j]), x, w, float(gate[j, 1]))
    if len(taken) > MAXLINE:
        raise ValueError("Too many candidates in one line")
    return tuple(taken[k] for k in sorted(taken))


def boxes(band, hits, ink):
    """Attend to actual gutter ink within a narrow neighborhood. Leave wide gaps unfilled."""
    if not hits:
        return ()
    left, top, right, bottom = band.box
    total = ink.shape[1]
    if not 0 <= top < bottom <= ink.shape[0] or not 0 <= left < right <= total or not band.scale > 0:
        raise ValueError("Band outside page")
    dark = ink[top:bottom].sum(0, dtype=np.float64)
    cost = np.r_[0.0, dark] + np.r_[dark, 0.0]
    x = np.asarray([band.source(c.x) for c in hits])
    w = np.asarray([c.advance / band.scale for c in hits])
    if (np.diff(x) <= 0).any() or (w <= 0).any() or not np.isfinite(x + w).all():
        raise ValueError("Expected an ordered line")
    lo = x - w / 2
    hi = x + w / 2

    def snap(a, span, minval, maxval):
        base = max(minval, min(maxval, int(round(a))))
        r = min(3, max(0, int(span * 0.13)))
        return min(
            range(max(minval, base - r), min(maxval, base + r) + 1),
            key=lambda k: (cost[k], abs(k - a), k),
        )

    # Snap shared boundaries once. A large region of unclaimed paper is not a glyph.
    for i in range(len(hits) - 1):
        width = min(w[i], w[i + 1])
        a = max(0, int(np.floor(x[i])) + 1)
        b = min(total, int(np.floor(x[i + 1])))
        if a <= b and lo[i + 1] - hi[i] < 0.35 * width:
            hi[i] = lo[i + 1] = snap((hi[i] + lo[i + 1]) / 2, width, a, b)
    out = []
    for a, b in zip(lo, hi, strict=True):
        start = min(total - 1, max(0, int(round(a))))
        stop = max(start + 1, min(total, int(round(b))))
        out.append((start, top, stop, bottom))
    return tuple(out)
