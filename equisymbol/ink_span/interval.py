"""Dynamic programs on physical positions. No spelling or word list."""

import numpy as np


def partition(logits):
    """A globally best nondecreasing sequence, permitting absent sections.

    d(j) contains the best score through site j. Extending a single region
    subtracts the old prefix sum and adds the new one. This implementation
    uses five cumulative maxima and five cumulative sums.
    """
    scores = np.asarray(logits, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[1] != 5 or not np.isfinite(scores).all():
        raise ValueError("Five finite region scores per visible site are required")
    n = len(scores)
    prev = np.full(n + 1, -np.inf)
    prev[0] = 0.0
    prefix = np.empty(n + 1)
    prefix[0] = 0
    paths = []
    for field in scores.T:
        np.cumsum(field, out=prefix[1:])
        gain = prev - prefix
        best = np.maximum.accumulate(gain)
        steps = np.where(gain == best, np.arange(n + 1), 0)
        paths.append(np.maximum.accumulate(steps))
        prev = best + prefix
    cuts = [n]
    for s in reversed(paths):
        cuts.append(int(s[cuts[-1]]))
    assert cuts[-1] == 0
    return tuple(reversed(cuts)), float(prev[-1])


def windows(length, q, cap=128):
    """Cover all possible intervals of at most cap marks."""
    if length < 1 or not 0 < q <= 128 or not 0 < cap <= 128:
        raise ValueError("Need a nonempty passage and 1–128 question marks")
    room = 509 - q
    start = 0
    while True:
        end = min(length, start + room)
        yield start, end
        if end == length:
            break
        start = end - cap + 1


def interval(start, end, cap=128):
    """Maximize the two endpoint scores. Keep earlier starts and then ends."""
    x = np.asarray(start, dtype=np.float64)
    y = np.asarray(end, dtype=np.float64)
    if (
        x.shape != y.shape
        or x.ndim != 1
        or not x.size
        or cap <= 0
        or not np.isfinite([x, y]).all()
    ):
        raise ValueError("Missing or invalid endpoints")
    cap = min(cap, len(x))
    span = np.lib.stride_tricks.sliding_window_view(
        np.pad(y, (0, cap - 1), constant_values=-np.inf), cap
    )
    i, k = divmod(int(np.argmax(span + x[:, None])), cap)
    return i, i + k + 1, float(x[i] + y[i + k])


def choose(rows):
    """Each row contains its page offset followed by the window's local scores."""
    proposals = []
    for offset, start, end in rows:
        i, j, score = interval(start, end)
        proposals.append((score, -(i + offset), -(j + offset)))
    if not proposals:
        raise ValueError("Empty context")
    score, s, e = max(proposals)
    return -s, -e, score
