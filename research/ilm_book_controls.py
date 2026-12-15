"""Direct silhouette correlation with one spatial rule learned on training leaves."""

from __future__ import annotations
from dataclasses import dataclass
from statistics import median
from math import nextafter
import numpy as np

from radial.ilm.ink import SAMPLE, MAX_SPAN
from radial.ilm.point import decode
from research.ilm_book_training import check, data_path


def unit(x):
    z = x[..., :SAMPLE].astype(np.float32)
    return z / np.maximum(1, np.linalg.norm(z, axis=-1, keepdims=True))


@dataclass(frozen=True)
class Geometry:
    ratio: float
    gap: int
    width: int

    @classmethod
    def from_fit(cls, addresses):
        points = [(decode(a), decode(b), w) for a, b, w in addresses if a >= 0 and b >= 0]
        return cls(
            float(median(n / w for (_, n), _, w in points)),
            round(median(j - i - n for (i, n), (j, _), _ in points)),
            round(median(n for _, (_, n), _ in points)),
        )

    def rank(self, x, lines, keys, lengths):
        """Resample each pictured key only along the sequence of glyphs."""
        p = unit(x)
        for k, m in zip(unit(keys), lengths, strict=True):
            w = max(1, min(MAX_SPAN, round(float(m) * self.ratio)))
            start = np.arange(len(x) + 1 - w)
            if not len(start):
                yield (-2, -2), -1.0
                continue
            take = np.minimum(m - 1, (np.arange(w) * 2 + 1) * m // (2 * w))
            table = p @ k[take].T
            c = np.mean(table[start[:, None] + np.arange(w), np.arange(w)], axis=1)
            c[lines[start] != lines[start + w - 1]] = -1.0
            best = int(np.argmax(c))
            if c[best] < 0:
                yield (-2, -2), -1.0
                continue
            after = best + w + self.gap
            last = after + self.width - 1
            allowed = (
                0 <= after
                and last < len(x)
                and lines[best] == lines[last]
                and lines[best] == lines[after]
            )
            yield (
                (best * MAX_SPAN + w - 1, after * MAX_SPAN + self.width - 1 if allowed else -2),
                float(c[best]),
            )


def cut(pairs):
    """Threshold with the most correct binary labels. Include all-reject and ties."""
    by = {}
    baseline = 0
    for score, present in pairs:
        baseline += int(not present)
        if score >= 0:
            by[score] = by.get(score, 0) + (1 if present else -1)
    if not by:
        return 2.0, baseline
    best = baseline, nextafter(max(by), float("inf"))
    hits = baseline
    for score in sorted(by, reverse=True):
        hits += by[score]
        best = max(best, (hits, score))
    return best[1], best[0]


def fit(rows):
    points = []
    for r in rows:
        check(r["part"] == "fit", "No calibration outside FIT")
        with np.load(data_path(r)) as f:
            m = len(r["cases"])
            points.extend(
                (int(a), int(b), int(w))
                for (a, b), w in zip(f["answers"][:m], f["length"][:m], strict=True)
            )
    g = Geometry.from_fit(points)
    a = []
    for r in rows:
        with np.load(data_path(r)) as f:
            ranks = g.rank(f["phase"], f["phase_lines"], f["query"][:, 0], f["length"])
            a.extend((s, i < len(r["cases"])) for i, (_, s) in enumerate(ranks))
    check(len(a) == 2 * len(points), "calibration")
    threshold, hits = cut(a)
    return g, threshold, hits
