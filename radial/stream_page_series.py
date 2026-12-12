"""Preserve independent items. Only suggest a common name for a single column."""

from collections import Counter
from statistics import median


def column_like(items):
    if not 2 <= len(items) <= 128:
        return False
    roles = Counter(r.role for r in items)
    if roles["column"] * 2 <= len(items):
        return False
    xs = [(r.box[0] + r.box[2]) / 2 for r in items]
    ys = [(r.box[1] + r.box[3]) / 2 for r in items]
    widths = [r.box[2] - r.box[0] for r in items]
    return max(xs) - min(xs) <= median(widths) and all(b > a for a, b in zip(ys, ys[1:]))
