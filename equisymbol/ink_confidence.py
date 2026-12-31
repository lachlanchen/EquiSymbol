"""Estimate the correctness of a quotation without changing its original ink or spelling."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from math import exp, log, log1p, isfinite
from pathlib import Path

import numpy as np

# Values in the scan_plane observation alphabet.
SPACE = 1
MISSING = 96
MINIMUM = 1e-6
THRESHOLD = 0.8
SITE = (
    "mass",
    "log_mass",
    "log_remainder",
    "log_page",
    "log_span",
    "log_words",
    "multiline",
    "cut",
    "edge_space",
)
SIGNALS = (
    "glyph_min",
    "glyph_mean",
    "glyph_surprise",
    "word_min",
    "word_mean",
    "word_surprise",
    "unknown_fraction",
    "page_glyph_mean",
    "page_word_mean",
)
FEATURES = SITE + SIGNALS
ARMS = {"site": len(SITE), "ink": len(FEATURES)}


def confidence(a):
    if not len(a):
        return 0.0, 0.0, 0.0
    a = np.asarray(a, dtype=np.float64)
    return (
        float(np.min(a)),
        float(a.mean()),
        log1p(float(-np.log(np.maximum(a, MINIMUM)).sum())),
    )


@dataclass(frozen=True)
class Signals:
    """One array entry per proposed character, before projecting any spelling."""

    keys: np.ndarray
    owner: np.ndarray
    marks: np.ndarray
    detections: np.ndarray
    lines: np.ndarray
    mean_mark: float
    mean_word: float

    @classmethod
    def open(cls, page, words):
        n = len(page)
        owner = page.word
        counts = np.diff(words.boundaries)
        seen = page.keys != SPACE
        present = (page.keys != MISSING) & seen
        if (
            not n
            or not np.array_equal(seen, owner >= 0)
            or not np.array_equal(owner[present], words.runs[:, 0])
            or not np.array_equal(page.keys[present], words.runs[:, 3] + 1)
            or not np.array_equal(
                owner[page.keys == MISSING], np.flatnonzero(counts == 0)
            )
        ):
            raise ValueError("Camera and reading positions disagree")
        marks = np.zeros(n, dtype=np.float64)
        marks[present] = words.probabilities
        return cls(
            page.keys,
            owner,
            marks,
            words.scores,
            words.lines,
            float(marks[seen].mean()) if seen.any() else 0.0,
            float(words.scores.mean(dtype=np.float64)) if len(counts) else 0.0,
        )

    def measure(self, result):
        if result["camera"] != "scan" or result["status"] != "ok":
            return None
        lo, hi = result["start"], result["end"]
        raw = result["probability"]
        n = len(self.keys)
        if not (
            0 <= lo < hi <= n
            and hi - lo <= 96
            and 0 <= raw <= 1
            and result["stop"] == "interval"
        ):
            raise ValueError("Incomplete selection")
        k = self.keys[lo:hi]
        owner = self.owner[lo:hi]
        if (
            owner.tolist() != result["word"]
            or np.flatnonzero(k == MISSING).tolist() != result["unknown"]
        ):
            raise ValueError("Wrong evidence for this interval")
        between = owner >= 0
        glyph = self.marks[lo:hi][between]
        selected = np.unique(owner[between])
        at = min(1.0 - MINIMUM, max(MINIMUM, float(raw)))
        inside = (lo > 0 and owner[0] >= 0 and self.owner[lo - 1] == owner[0]) or (
            hi < n and owner[-1] >= 0 and self.owner[hi] == owner[-1]
        )
        form = (
            float(raw),
            log(at),
            log1p(-at),
            log(n),
            log(hi - lo),
            log1p(len(selected)),
            float(len(np.unique(self.lines[selected])) > 1),
            float(inside),
            float(k[0] == SPACE or k[-1] == SPACE),
        )
        optical = (
            *confidence(glyph),
            *confidence(self.detections[selected]),
            float(np.count_nonzero(k == MISSING) / max(len(glyph), 1)),
            self.mean_mark,
            self.mean_word,
        )
        v = (*form, *optical)
        if len(v) != len(FEATURES) or not all(map(isfinite, v)):
            raise ValueError("Nonfinite confidence evidence")
        return v


def measure(result, signals):
    if result["camera"] != "scan" or result["status"] != "ok":
        return None
    if signals is None:
        raise ValueError("A scan result requires a scan observation")
    return signals.measure(result)


@dataclass(frozen=True)
class Predictor:
    center: np.ndarray
    scale: np.ndarray
    weights: np.ndarray

    @classmethod
    def restore(cls, record, width):
        if record["names"] != list(FEATURES[:width]) or width not in ARMS.values():
            raise ValueError("Wrong confidence features")
        arrays = [
            np.asarray(record[k], dtype=np.float64)
            for k in ("center", "scale", "weights")
        ]
        if any(
            x.shape != (size,) or not np.isfinite(x).all()
            for x, size in zip(arrays, [width, width, width + 1], strict=True)
        ) or np.any(arrays[1] <= 0):
            raise ValueError("Broken predictor")
        return cls(*arrays)

    def __call__(self, signals):
        if signals is None:
            return 0.0
        if len(signals) != len(FEATURES) or not all(map(isfinite, signals)):
            raise ValueError("Invalid evidence")
        z = np.clip(
            (np.asarray(signals[: len(self.center)]) - self.center) / self.scale,
            -8.0,
            8.0,
        )
        logit = float(self.weights[0] + self.weights[1:] @ z)
        if not isfinite(logit):
            raise ValueError("Nonfinite confidence")
        v = exp(-abs(logit))
        return 1 / (1 + v) if logit >= 0 else v / (1 + v)


def restore(path, digest, reader):
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError("Check the fitted confidence state")
    record = json.loads(data)
    if (
        record["reader"] != reader
        or record["format"] != "ink-confidence/1"
        or record["cut"] != THRESHOLD
    ):
        raise ValueError("Different reader or decision rule")
    return {
        k: Predictor.restore(record["models"][k], width) for k, width in ARMS.items()
    }


def assess(models, result, signals):
    features = measure(result, signals)
    return {
        "mass": features[0] if features is not None else 0.0,
        **{k: m(features) for k, m in models.items()},
    }
