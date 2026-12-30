"""A one-pass least-change witness for a greedy CTC transcript.

A public caller can pass a score matrix to inspect(), or supply up to
five distinct highest-scoring addresses per frame to shortlist(). The
ordinary decoder's chosen maximizer must appear first. For an alphabet
larger than five use exactly five addresses, including that winner.
The cost convention uses differences computed in binary64.
"""

from dataclasses import dataclass
import numpy as np


def collapse(path, blank=0):
    out = []
    prev = blank
    for token in path:
        if token != blank and token != prev:
            out.append(int(token))
        prev = token
    return tuple(out)


@dataclass(frozen=True)
class Change:
    radius: float
    frame_gap: float
    start: int
    replacement: tuple[int, ...]

    def apply(self, path):
        out = list(map(int, path))
        if self.start < 0 or self.start + len(self.replacement) > len(out):
            raise ValueError("Wrong path length")
        out[self.start : self.start + len(self.replacement)] = self.replacement
        return tuple(out)


def _code(prev, a, b, nxt, blank):
    """Pack at most three 20-bit addresses plus one, omitting silent transitions."""
    x = 0
    for v in (a, b, nxt):
        x = np.where((v != blank) & (v != prev), (x << 20) + (v + 1), x)
        prev = v
    return x


def shortlist(ids, scores, alphabet, blank=0):
    labels = np.asarray(ids)
    values = np.asarray(scores)
    if (
        labels.ndim != 2
        or not len(labels)
        or labels.shape != values.shape
        or labels.dtype.kind not in "iu"
        or not 2 <= alphabet < 1 << 20
        or not 0 <= blank < alphabet
        or values.dtype.kind not in "iuf"
        or not np.isfinite(values).all()
        or labels.shape[1] != min(5, alphabet)
        or np.any(labels >= alphabet)
        or np.any(labels < 0)
    ):
        raise ValueError(
            "Supply finite scores and valid addresses, at least two classes and one frame"
        )
    labels = labels.astype(np.int64, copy=False)
    if np.any(np.diff(np.sort(labels, axis=1), axis=1) == 0):
        raise ValueError("A shortlist must contain distinct addresses")
    values = values.astype(np.float64, copy=False)
    with np.errstate(over="raise", invalid="raise"):
        penalty = values[:, :1] - values
    if np.any(penalty < 0):
        raise ValueError("First choice must have maximum score")
    previous = np.r_[blank, labels[:-1, 0]][:, None, None]
    after = np.r_[labels[2:, 0], blank, blank][: len(labels), None, None]
    # Append a compulsory blank to handle the end of the strip.
    right = np.vstack([labels[1:], np.full((1, labels.shape[1]), blank, dtype="i8")])
    emitted = _code(previous, labels[:, :, None], right[:, None, :], after, blank)
    other = np.vstack([penalty[1:], np.zeros((1, penalty.shape[1]))])
    excess = np.maximum(penalty[:, :, None], other[:, None, :])
    excess[emitted == emitted[:, :1, :1]] = np.inf
    i, j, k = np.unravel_index(excess.argmin(), excess.shape)
    cost = float(excess[i, j, k])
    if not np.isfinite(cost):
        raise ValueError("No alternative transcript in the supplied address domain")
    updates = [(int(i), int(labels[i, j]))]
    if i + 1 < len(labels):
        updates.append((int(i + 1), int(right[i, k])))
    updates = [(pos, v) for pos, v in updates if v != labels[pos, 0]]
    first = updates[0][0]
    return Change(
        cost, float(penalty[:, 1:].min()), first, tuple(k for pos, k in updates)
    )


def inspect(logits, blank=0):
    """Return a least-cost fragment. Exact ties use the first maximum."""
    a = np.asarray(logits)
    if (
        a.ndim != 2
        or not len(a)
        or a.shape[1] < 2
        or a.dtype.kind not in "iuf"
        or not np.isfinite(a).all()
    ):
        raise ValueError("Expected a finite time by class score array")
    a = a.astype(np.float64, copy=False)
    n = a.shape[1]
    width = min(5, n)
    # Drop the first maximizer, then select its four strongest alternatives.
    top = a.argmax(1)
    b = a.copy()
    b[np.arange(len(b)), top] = -np.inf
    extra = np.argpartition(b, n - width + 1, axis=1)[:, n - width + 1 :]
    ids = np.column_stack((top, extra))
    return shortlist(ids, np.take_along_axis(a, ids, axis=1), n, blank)
