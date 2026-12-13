"""Exact coverage of source ink. No raster recoding and no soft OCR comparison."""

from __future__ import annotations
import cv2
import numpy as np


def transform(where, shape, turns, deskew):
    """Same nearest-point map as the recorded forward deskew and quarter turns.

    Points that leave the frame stay in their character's denominator.
    """
    h, w = map(int, shape)
    y, x = np.divmod(where.astype(np.int64), w)
    if deskew:
        m = cv2.getRotationMatrix2D(((w - 1) * 0.5, (h - 1) * 0.5), -float(deskew), 1.0)
        x, y = np.rint(m @ np.stack([x, y, np.ones_like(y)])).astype(np.int64)
    for _ in range(int(turns) % 4):
        x, y = h - 1 - y, x
        h, w = w, h
    return x, y, w, h


class Ink:
    def __init__(self, where, labels, shape, row, n):
        self.marks = labels.astype(np.int64)
        self.total = np.bincount(self.marks, minlength=n)
        self.on = self.total > 0
        self.visible = self.on.sum()
        self.view = row["reading"]
        x, y, w, h = transform(where, shape, row["angle"], row["deskew"])
        assert list(row["plane"]) == [w, h] and len(self.total) == n
        self.n = len(row["layout"])
        assert self.n == len(self.view)
        available = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        # Stable sorted address map preserves every point, including coincident ones.
        selected = np.flatnonzero(available)
        key = y[selected] * w + x[selected]
        order = np.argsort(key, kind="stable")
        ranking = selected[order]
        key = key[order]
        # Query only rows through each box. No nearest-character assignment.
        self.lines = []
        self.members = [set() for _ in range(n)]
        for j, (box, *_) in enumerate(row["layout"]):
            if box is None:
                self.lines.append(np.empty(0, np.int64))
                continue
            a, b, c, d = box
            assert 0 <= a < c <= w and 0 <= b < d <= h
            offsets = np.arange(b, d) * w
            start = np.searchsorted(key, offsets + a)
            end = np.searchsorted(key, offsets + c)
            count = end - start
            k = int(count.sum())
            points = np.empty(0, np.int64)
            if k:
                indices = np.arange(k) + np.repeat(start - np.cumsum(count) + count, count)
                points = ranking[indices]
                for t in np.unique(self.marks[points]):
                    self.members[t].add(j)
            self.lines.append(points)

    def count(self, left, right):
        assert 0 <= left < right <= self.n
        ids = np.unique(np.concatenate(self.lines[left:right]))
        return np.bincount(self.marks[ids], minlength=len(self.total))

    def mark(self, counts, target, strict):
        if strict:
            return np.array_equal(counts, self.total * target)
        return bool(
            np.all(10 * counts[target] >= 9 * self.total[target])
            and np.all(10 * counts[~target] <= self.total[~target])
        )

    def target(self, left, right):
        desired = np.zeros_like(self.on)
        desired[left:right] = self.on[left:right]
        assert desired.any()
        return desired

    def possible(self, target, strict=False):
        """Search only tight intervals with ink at both ends.

        Trim any endpoints with no answer pixels. Coverage of the desired marks
        cannot decrease, and contamination can only decrease. For a fixed start,
        stop as soon as outside ink violates the bound, even in overlapping boxes.
        """
        inside = sorted(set().union(*(self.members[i] for i in np.flatnonzero(target))))
        for start in inside:
            covered = set()
            for end in inside:
                if end < start:
                    continue
                if end >= start + 96:
                    break
                if not any(int(p) not in covered and target[self.marks[p]] for p in self.lines[end]):
                    continue
                counts = self.count(start, end + 1)
                foreign = counts[~target]
                if np.any(foreign) if strict else np.any(10 * foreign > self.total[~target]):
                    break
                if self.mark(counts, target, strict):
                    return start, end + 1
                covered.update(int(p) for p in self.lines[end])
        return None


def candidates(text, alternatives):
    result = set()
    for s in alternatives:
        assert s and not s.isspace()
        i = text.find(s)
        assert i >= 0
        while i >= 0:
            result.add((i, i + len(s)))
            i = text.find(s, i + 1)
    return sorted(result)
