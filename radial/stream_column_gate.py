"""Distinguish a page of close-set vertical type using learned cell positions only."""

from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
from statistics import median
from typing import Sequence

from .stream_print_columns import Box, positions


@dataclass(frozen=True)
class Layout:
    votes: int
    regular: int
    long_columns: int
    aspect: float
    strength: float

    def permits(self, threshold):
        return self.strength >= threshold if threshold is not None else False


def measure(boxes: Sequence[Box]):
    if not boxes:
        return Layout(0, 0, 0, 0.0, 0.0)
    columns = defaultdict(list)
    heights = []
    for b in boxes:
        x, y, u, v = b.rect
        w, h = u - x, v - y
        if w <= 0 or h <= 0 or not 0 <= b.confidence <= 1:
            raise ValueError("invalid printed cell geometry")
        heights.append(w / h)
        columns[b.column].append((0.5 * (x + u), 0.5 * (y + v), w, h, b.confidence))
    regular = 0
    count = 0
    total = 0.0
    for group in columns.values():
        if len(group) < 6:
            continue
        count += 1
        for (x, y, w, h, s), (a, b, c, d, t) in zip(group, group[1:]):
            advance = 2 * (b - y) / (d + h)
            cross = 2 * abs(a - x) / (c + w)
            if 0.72 <= advance <= 1.45 and cross < 0.25:
                regular += 1
                total += min(s, t)
    ratio = median(heights)
    ok = len(boxes) >= 64 and count >= 4 and 0.6 <= ratio <= 1.4
    return Layout(len(boxes), regular, count, ratio, total / len(boxes) if ok else 0.0)


def inspect(model, image):
    if min(image.size) < 320 or max(image.size) < 640:
        return measure(()), ()
    candidates = model.propose(image)
    cells = positions(candidates, image.size, model.policy)
    return measure(cells), tuple(cells)
