"""Predict whether a visual spelling can be trusted without seeing its identity."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import json

import numpy as np

from .stream_letter import bounded
from .stream_print_label import PrintReading

SCALES = (1.0, 1.14)


def describe(x):
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return [0.0] * 4
    return [float(x.min()), float(x.mean()), float(x.max()), float(x.std())]


def ink(cell):
    a = cell.pixels().astype("f4") / 255
    return (1.0 - a[:, :, :3].mean(2)) * a[:, :, 3]


def vector(r, others):
    """No code, vocabulary membership, column number or page features."""
    cells = r.letters.cells
    if len(others) != len(SCALES) or any(len(row) != len(cells) for row in others):
        raise ValueError("Expected corresponding letter observations")
    views = [list(zip(r.open or "", r.lower, r.groups, strict=True)), *others]
    features = [len(cells), 1.0]  # intercept
    for data in views:
        p = np.array([b for _, b, _ in data])
        features += describe(p)
        features += describe(-np.log(np.maximum(1e-8, 1.0 - p)))
        features += describe(np.log(np.array([k for _, _, k in data])))
    votes = []
    strength = []
    for unit in zip(*views, strict=True):
        votes.append(sum(v[0] == unit[0][0] for v in unit))
        strength.append(sum(num if s == unit[0][0] else -num for s, num, _ in unit))
    features += describe(votes) + describe(strength)
    ok = bool(votes and min(votes) >= 2)
    reference = max(1, r.strip.width if r.strip else 1)
    widths = [c.width / reference for c in cells]
    heights = [c.height / reference for c in cells]
    sizes = [c.width / c.height for c in cells]
    areas = [float(ink(c).mean()) for c in cells]
    distances = [(v.box[1] - u.box[3]) / reference for u, v in zip(cells, cells[1:])]
    for x in (widths, heights, sizes, areas, distances):
        features += describe(x)
    inside = sum(float(ink(c).sum()) for c in cells)
    available = float(ink(r.strip).sum()) if r.strip else 0.0
    features.append(inside / max(1.0, available))
    features.append(float(len(cells) == 1))
    features.append(float(ok))
    x = np.asarray(features, np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite shape descriptors")
    return x, ok


def extra(eye, rows):
    clips = [c for r in rows for c in r.letters.cells]
    columns = []
    for ratio in SCALES:
        columns.append([(s, q.low, q.groups) for s, q in bounded(eye, clips, stretch=ratio)])
    start = 0
    results = []
    for r in rows:
        stop = start + len(r.letters)
        results.append(vector(r, [a[start:stop] for a in columns]))
        start = stop
    return results


def project(whole, open_word, p, stable, threshold):
    if open_word and open_word == whole:
        return whole, "agree"
    if open_word and p >= threshold and (not whole or stable):
        return open_word, "verified"
    return whole, "whole" if whole else "unread"


@dataclass(frozen=True)
class CaptionDecision:
    label: str | None
    route: str
    probability: float
    stable: bool
    print: PrintReading


class Agreement:
    def __init__(self, reader, parameters, threshold):
        self.reader = reader
        self.parameters = np.array(parameters, dtype="f8")
        self.threshold = float(threshold)
        if (
            self.parameters.shape != (3, 69)
            or not np.isfinite(self.parameters).all()
            or not ((self.parameters[1] > 0).all() and 0 <= self.threshold <= 1)
        ):
            raise ValueError("Invalid trust coefficients")

    @classmethod
    def load(cls, reader, path, expected):
        raw = Path(path).read_bytes()
        if not expected or hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Unverified print verifier")
        card = json.loads(raw)
        return cls(reader, card["state"], card["threshold"])

    def probabilities(self, x):
        mean, scale, beta = self.parameters
        logits = np.clip(((np.asarray(x) - mean) / scale) @ beta, -80, 80)
        return 1.0 / (1.0 + np.exp(-logits))

    def __call__(self, page):
        evidence = self.reader(page)
        output = []
        for r, (features, stable) in zip(evidence, extra(self.reader.eye, evidence), strict=True):
            p = float(self.probabilities(features))
            value, src = project(r.whole.label, r.open, p, stable, self.threshold)
            output.append(CaptionDecision(value, src, p, stable, r))
        return tuple(output)
