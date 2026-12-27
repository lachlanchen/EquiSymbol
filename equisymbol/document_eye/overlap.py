"""Expected F1 with one 14-dimensional field per selectable address.

The field estimates E[1{i in Y} phi(|Y|)]. It need not factor across
addresses. Coordinates are signed. See research/formal/VisualOverlap.lean
and VisualGrid.lean for what is guaranteed given the field approximation.
"""

from typing import NamedTuple
import numpy as np

LIMIT = 8192
DIM = LIMIT.bit_length()
PIVOTS = np.array([1 << j for j in reversed(range(DIM))], np.float64)
PIVOTS.setflags(write=False)
PAIR_ERROR = 1 / 1089
GRID_ERROR = 1 / 128


def phi(lengths):
    x = np.asarray(lengths, np.float64)[..., None]
    if not np.all((x >= 1) & (x <= LIMIT)):
        raise ValueError("Expected a nonempty answer with at most 8192 addresses")
    scale = 1 / (x + PIVOTS)
    u = 2 * np.sqrt(PIVOTS) * scale
    u[..., 1:] *= np.cumprod(((x - PIVOTS) * scale)[..., :-1], axis=-1)
    return u


def grid(n):
    if not isinstance(n, (int, np.integer)) or not 1 <= n <= LIMIT:
        raise ValueError("Expected between 1 and 8192 locations")
    lengths = [1]
    while lengths[-1] < n:
        k = lengths[-1]
        lengths.append(min(n, max(k + 1, (33 * k) // 32)))
    return np.asarray(lengths, dtype=np.int64)


class Choice(NamedTuple):
    positions: np.ndarray
    value: float
    size_ties: int
    cutoff_ties: int


def maximize(n, sizes, evaluate, block=128):
    """Scan sizes and retain only the best row. Equal scores prefer the
    earlier address, then the first length. Return selected positions in
    reading order. The caller defines the meaning of a score.
    """
    if n < 1 or not len(sizes) or sizes[0] < 1 or sizes[-1] > n or block <= 0:
        raise ValueError("No feasible nonempty answer")
    if np.any(np.diff(sizes) <= 0):
        raise ValueError("Lengths must increase")
    best = -np.inf
    row = None
    for pos in range(0, len(sizes), block):
        k = sizes[pos : pos + block]
        logits = evaluate(k)
        if logits.shape != (len(k), n) or not np.isfinite(logits).all():
            raise ValueError("Invalid address scores")
        ranked = np.sort(logits, axis=1)[:, ::-1]
        np.cumsum(ranked, axis=1, dtype=np.float64, out=ranked)
        totals = ranked[np.arange(len(k)), k - 1]
        j = int(totals.argmax())
        score = totals[j]
        if score > best:
            best = score
            size = int(k[j])
            row = logits[j].copy()
            ties = 0
        if score == best:
            ties += int((totals == best).sum())
    if row is None or not np.isfinite(best):
        raise ArithmeticError("Non-finite overlap decision")
    pick = np.argsort(-row, kind="stable")[:size]
    threshold = row[pick[-1]]
    extra = int(
        np.count_nonzero(row == threshold) - np.count_nonzero(row[pick] == threshold)
    )
    return Choice(np.sort(pick), float(best), ties, extra)


def select(field, *, full=False, block=128):
    f = np.ascontiguousarray(field, dtype=np.float64)
    if f.ndim != 2 or f.shape[1] != DIM:
        raise ValueError("Expected a n by 14 field")
    n = len(f)
    sizes = grid(n)
    if full:
        sizes = np.arange(1, n + 1)
    return maximize(n, sizes, lambda k: phi(k) @ f.T, block)


def marginal(p):
    """Independence of membership and size approximation, with E|Y| fixed."""
    p = np.asarray(p, dtype=np.float64)
    if (
        p.ndim != 1
        or not 1 <= len(p) <= LIMIT
        or not (np.isfinite(p) & (p >= 0) & (p <= 1)).all()
    ):
        raise ValueError("Invalid foreground probabilities")
    rank = np.argsort(-p, kind="stable")
    scores = (2 * p[rank].cumsum()) / (np.arange(1, len(p) + 1) + p.sum())
    k = int(scores.argmax()) + 1
    return np.sort(rank[:k])
