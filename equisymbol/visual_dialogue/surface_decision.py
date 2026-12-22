"""Choose an original glyph by the probability of a useful physical overlap.

No alphabet or text recognition. All inputs are in raster order, and all
areas refer to original pixel edges. The weights represent a model of where
the answer is printed. They are not confidence estimates for the spelling.
"""

from dataclasses import dataclass
import numpy as np

SCALE = 1 << 48
LIMIT = 6400
EXTENT = 100_000_000


@dataclass(frozen=True)
class Menu:
    boxes: np.ndarray
    weights: np.ndarray
    order: np.ndarray


@dataclass(frozen=True)
class Choice:
    index: int
    support: int
    total: int
    tests: int


def prepare(boxes, field):
    """Normalize the relative weights once. Truncation error < n/2^48."""
    b = np.asarray(boxes)
    f = np.asarray(field)
    if (
        b.ndim != 2
        or b.shape[1] != 4
        or not 0 < len(b) <= LIMIT
        or b.dtype.kind not in "iu"
        or b.min() < 0
        or b.max() > EXTENT
        or not (b[:, 2:] > b[:, :2]).all()
    ):
        raise ValueError(
            "Expected 1–6400 valid integer rectangles in pixel edge coordinates"
        )
    if f.shape != (len(b),) or f.dtype.kind not in "fiu":
        raise ValueError("Expected one real-valued score per rectangle")
    f = f.astype(np.float64, copy=False)
    if not np.isfinite(f).all():
        raise ValueError("All site scores must be finite")
    with np.errstate(over="ignore", under="ignore"):
        weights = np.floor(SCALE * np.exp(f - f.max())).astype(np.int64)
    order = np.argsort(-f, kind="stable").astype(np.int32)
    return Menu(np.ascontiguousarray(b, dtype=np.int32), weights, order)


def identical(menu):
    """Control. Pool only exactly coincident regions. Zero-mass sites remain eligible."""
    _, group = np.unique(menu.boxes, axis=0, return_inverse=True)
    group = group.reshape(-1)
    totals = np.zeros(len(group), dtype=np.int64)
    np.add.at(totals, group, menu.weights)
    i = int(menu.order[totals[group[menu.order]].argmax()])
    return Choice(i, int(totals[group[i]]), int(menu.weights.sum()), 0)


def _covered(b, c):
    """Integer hull threshold for broadcasting int64 rectangle arrays."""
    x = np.minimum(b[..., 2], c[..., 2]) - np.maximum(b[..., 0], c[..., 0])
    y = np.minimum(b[..., 3], c[..., 3]) - np.maximum(b[..., 1], c[..., 1])
    w, h = b[..., 2] - b[..., 0], b[..., 3] - b[..., 1]
    W, H = c[..., 2] - c[..., 0], c[..., 3] - c[..., 1]
    twice = (w + W - x) * (h + H) + (h + H - y) * (w + W) - w * H - W * h
    return (x > 0) & (y > 0) & (4 * x * y >= twice)


def choose(boxes, field):
    """Parameter-free visual action in NumPy. Return the index and exact integer vote.

    Score truth sites by decreasing weight in blocks, eliminating a candidate
    only if its upper bound is below a rival's lower bound or loses the tie.
    Memory is linear in the number of proposals for the fixed block budget.
    """
    menu = prepare(boxes, field)
    b = menu.boxes[menu.order].astype(np.int64)
    w = menu.weights[menu.order]
    total = int(w.sum())
    keep = np.arange(len(w))
    votes = np.zeros(len(w), dtype=np.int64)
    last = int(np.flatnonzero(w)[-1]) + 1
    remaining = total
    lo = 0
    tests = 0
    while lo < last:
        step = min(1024, max(8, 16384 // len(keep)))
        hi = min(lo + step, last)
        inside = _covered(b[keep, None, :], b[None, lo:hi, :])
        subtotal = w[lo:hi]
        votes[keep] += inside @ subtotal
        tests += inside.size
        remaining -= int(subtotal.sum())
        lo = hi
        if len(keep) == 1:
            continue
        lower = votes[keep]
        best = int(keep[lower.argmax()])
        target = votes[best] - remaining
        keep = keep[(lower > target) | ((lower == target) & (keep <= best))]
        if remaining == 0:
            break
    k = int(keep[votes[keep].argmax()])
    return Choice(int(menu.order[k]), int(votes[k]), total, tests)
