"""Lift uncut print to editable glyphs before asking a visual language model.

The rectified crops and the proposed reading have different meanings. Neither
can destroy the original photograph. Only the anonymous proposed marks and
the original pixels are eligible for use by the language model.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import log1p
from pathlib import Path
import unicodedata

import numpy as np
import torch
from radial.stream_capture import cut, Capture
from radial.stream_image_input import Optical, Breaks
from . import reading, ink, prompt

VIEWS = ("photo", "marks", "together")
ASK = "Answer the request in the image. This second reading may contain errors.\n"
CLASS = (
    "ideograph",
    "upper",
    "lower",
    "letter",
    "number",
    "math",
    "unit",
    "punctuation",
    "gap",
    "other",
)
BASE = (
    "log_width",
    "log_height",
    "log_ratio",
    "ink_fraction",
    "captured",
    "row_count",
    "log_count",
    "max_run",
    "variation",
    "ink_boxes",
    "horizontal",
    "rotation",
    "tilt",
    "min_conf",
    "lower_conf",
    "mean_conf",
    "spread",
    "uncertain",
    "mean_advance",
    "spread_advance",
    "repeats",
    "wide",
)
NAMES = (*BASE, *CLASS)


def category(ch):
    code = unicodedata.category(ch)
    if unicodedata.name(ch, "").startswith(
        ("CJK UNIFIED", "CJK COMPATIBILITY IDEOGRAPH")
    ):
        return "ideograph"
    if code in {"Lu", "Ll"}:
        return "upper" if code == "Lu" else "lower"
    if code[0] == "L":
        return "letter"
    if code[0] == "N":
        return "number"
    if code == "Sm":
        return "math"
    if code[0] == "S":
        return "unit"
    if code[0] == "P":
        return "punctuation"
    if ch.isspace():
        return "gap"
    return "other"


def measure(view, reading_text):
    width, height = view.plane.size
    total = max(1, len(reading_text))
    rows = view.view.rows
    sizes = [len(row.text) for row in rows]
    cert = [p for row in rows for _, _, p in row.positions]
    advance = [abs(b - a) for row in rows for a, b, _ in row.positions]
    freq = [category(ch) for ch in reading_text]
    stats = [
        log1p(width),
        log1p(height),
        log1p(width / height),
        view.foreground / (width * height),
        view.fraction or 0.0,
        log1p(len(rows)),
        log1p(total),
        log1p(max(sizes, default=0)),
        np.std(sizes or [0.0]) / total,
        sum(g.box is not None for g in view.folio.cells) / total,
        sum(row.direction == "horizontal" for row in rows) / max(1, len(rows)),
        float(view.view.orientation.turns != 0),
        abs(float(view.view.deskew)),
        min(cert, default=0),
        np.percentile(cert or [0], 10),
        np.mean(cert or [0]),
        np.std(cert or [0]),
        sum(p < 0.9 for p in cert) / max(1, len(cert)),
        log1p(np.mean(advance or [0.0])),
        log1p(np.std(advance or [0.0])),
        1 - len(set(reading_text)) / total,
        sum(unicodedata.east_asian_width(x) in "FW" for x in reading_text) / total,
        *(freq.count(name) / total for name in CLASS),
    ]
    assert len(stats) == len(NAMES)
    if not np.isfinite(stats).all():
        raise ArithmeticError("Nonfinite optical properties")
    return tuple(map(float, stats))


def channel(text):
    if not text.strip() or "<|" in text or len(text) > 8192:
        return None
    proposed = reading.channel(reading.spelled(text))
    if proposed.spelling() != text:
        raise ArithmeticError("Proposed marks changed")
    return proposed


@dataclass(frozen=True)
class Inspection:
    capture: Capture
    marks: reading.Input | None
    features: tuple[float, ...]

    def evidence(self):
        scan = self.capture
        return dict(
            size=scan.plane.size,
            turns=scan.view.orientation.turns,
            deskew=float(scan.view.deskew),
            coverage=scan.fraction,
            proposed=self.marks.glyphs.fingerprint if self.marks else None,
            crops=scan.folio.strip_labels().fingerprint,
            corrected=ink.visual_hash(scan.plane.convert("RGB")),
            locations=[
                (g.box, g.line, g.method, g.confidence) for g in scan.folio.cells
            ],
            features=self.features,
        )


class Eye:
    def __init__(self, model=None):
        self.model = Optical.load() if model is None else model
        self.breaks = Breaks()

    @torch.inference_mode()
    def read(self, raw):
        picture = ink.photo(raw)
        view = self.model(picture)
        capture = cut(picture, view, self.breaks)
        capture.verify()
        return Inspection(capture, channel(view.text), measure(capture, view.text))


def present(proc, raw, proposed, view):
    """Form the chosen reading. Do not retrieve or guess any missing label."""
    if view not in VIEWS:
        raise ValueError("Unknown presentation")
    issue = None
    if view != "photo":
        text = proposed.lexical(proc.tokenizer) if proposed is not None else None
        if text:
            try:
                if view == "marks":
                    return prompt.request(proc, text, as_picture=False), view, None
                plane = prompt.Plane.prepare(proc, ink.snapshot(raw), prompt.ASK)
                ids = prompt.script(proc.tokenizer, [None, ASK + text], [plane.length])
                return prompt.Prompt(ids, (plane,)), view, None
            except ValueError:
                issue = "outside_prompt_limits"
        else:
            issue = "no_spelling"
    return prompt.request(proc, raw), "photo", issue


def design(x, mean, std):
    z = np.clip((x - mean) / std, -4.0, 4.0)
    left, right = np.triu_indices(len(NAMES))
    return np.concatenate((z, z[..., left] * z[..., right]), axis=-1)


@dataclass(frozen=True)
class Selector:
    mean: np.ndarray
    std: np.ndarray
    weights: np.ndarray
    bias: np.ndarray

    @classmethod
    def fit(cls, samples, success):
        x = np.asarray(samples, np.float64)
        y = np.asarray(success, np.float64)
        if (
            x.ndim != 2
            or x.shape[1] != len(NAMES)
            or y.shape != (len(x), len(VIEWS))
            or not len(x)
        ):
            raise ValueError("One feature row and three rewards per question required")
        if not np.isfinite(x).all() or not np.isin(y, [0.0, 1.0]).all():
            raise ValueError("Invalid inputs")
        mu = x.mean(0)
        std = x.std(0)
        std[std < 1e-8] = 1.0
        d = design(x, mu, std)
        a = d - d.mean(0)
        b = y - y.mean(0)
        w = np.linalg.solve(a.T @ a + 32.0 * np.eye(a.shape[1]), a.T @ b)
        return cls(mu, std, w, y.mean(0) - d.mean(0) @ w)

    def predict(self, features):
        x = np.asarray(features, np.float64)
        if x.shape != (len(NAMES),) or not np.isfinite(x).all():
            raise ValueError("Invalid eye features")
        values = design(x, self.mean, self.std) @ self.weights + self.bias
        if not np.isfinite(values).all():
            raise ArithmeticError("Invalid utility")
        return VIEWS[int(values.argmax())], dict(
            zip(VIEWS, map(float, values), strict=True)
        )

    def save(self, file):
        with Path(file).open("xb") as stream:
            np.savez(
                stream,
                names=NAMES,
                views=VIEWS,
                mean=self.mean,
                std=self.std,
                weights=self.weights,
                bias=self.bias,
            )

    @classmethod
    def load(cls, file):
        with np.load(file, allow_pickle=False) as z:
            if tuple(z["names"]) != NAMES or tuple(z["views"]) != VIEWS:
                raise ValueError("Different optical reader")
            model = cls(*(z[k] for k in ("mean", "std", "weights", "bias")))
        n = len(NAMES)
        if (
            model.mean.shape != (n,)
            or model.std.shape != (n,)
            or model.weights.shape != (n + (n + 1) * n // 2, len(VIEWS))
            or model.bias.shape != (len(VIEWS),)
        ):
            raise ValueError("Wrong utility dimensions")
        if not (model.std > 0).all():
            raise ValueError("Invalid normalization")
        model.predict(model.mean)
        return model
