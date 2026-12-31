"""Read the page at two scales before choosing between two fixed readers.

No language ID or downstream answer enters the convolutional predictor.
Each view is measured once, before either reader runs.
"""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
from safetensors.torch import load
from . import reading_switch as pages
from .one_field import Layout, SIDE, ROUTER, scan_pixels

PARAMETERS = ROUTER + 72
WORK = pages.ROOT / ".local/stream-v1/ink-choice"


def row_sums(gray):
    return cv2.reduce(gray, 1, cv2.REDUCE_SUM, dtype=cv2.CV_64F).ravel()


def quantiles(weights, t):
    cum = weights.cumsum()
    return np.searchsorted(cum, cum[-1] * np.asarray(t), side="right").clip(
        max=len(cum) - 1
    )


def paper(gray):
    """Distance from the median. Midpoint for even populations preserves reversal symmetry."""
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).astype(np.float64).ravel()
    n = hist.sum()
    lo, hi = np.searchsorted(hist.cumsum(), [(n - 1) // 2, n // 2], side="right")
    # Same image on exact contrast reversal, even at the half-integer case.
    ink = np.clip(
        np.abs(np.arange(256, dtype=np.int16) * 2 - int(lo + hi)) // 2, 0, 255
    ).astype("u1")
    return cv2.LUT(gray, ink)


def bands(ink):
    """Keep stroke-scale evidence. Ink ranks spread the four glimpses over the page."""
    output = np.zeros((SIDE, SIDE), dtype="u1")
    height = SIDE // 4
    w = ink.shape[1]
    levels = row_sums(ink)
    peak = levels.max()
    if peak <= 0:
        return output
    live = levels > peak / 24
    live[1:-1] |= live[:-2] & live[2:]
    start, end = np.flatnonzero(np.diff(np.r_[False, live, False])).reshape(-1, 2).T
    ranks = quantiles(levels * live, [0.125, 0.375, 0.625, 0.875])
    for i, idx in enumerate(np.searchsorted(end, ranks, side="right")):
        a, b = int(start[idx]), int(end[idx])
        strip = ink[a:b]
        columns = cv2.reduce(strip, 0, cv2.REDUCE_SUM, dtype=cv2.CV_64F).ravel()
        center = int(quantiles(columns, (i + 1) / 5))
        width = max(1, (b - a) * 4)
        x = min(max(0, center - width // 2), max(0, w - width))
        piece = strip[:, x : x + width]
        nw = max(1, round(piece.shape[1] * SIDE / width))
        patch = cv2.resize(
            piece,
            (nw, height),
            interpolation=cv2.INTER_AREA if width >= SIDE else cv2.INTER_LINEAR,
        )
        margin = (SIDE - nw) // 2
        output[i * height : (i + 1) * height, margin : margin + nw] = patch
    return output


def planes(image):
    ink = paper(scan_pixels.picture(image))
    return np.stack(
        (cv2.resize(ink, (SIDE, SIDE), interpolation=cv2.INTER_AREA), bands(ink))
    )


class Inspector(Layout):
    """Add exactly one input plane to Layout."""

    def __init__(self):
        super().__init__()
        self.scan[0] = nn.Conv2d(2, 8, 3, 2, 1)
        if sum(p.numel() for p in self.parameters()) != PARAMETERS:
            raise ValueError("Unexpected parameter count")

    def forward(self, x):
        if x.ndim != 4 or x.shape[1:] != (2, SIDE, SIDE):
            raise ValueError("Expected a background-relative page and its four bands")
        return self.pick(self.scan(x).mean((2, 3))).squeeze(-1)

    @torch.inference_mode()
    def measure(self, raw):
        if self.training:
            raise ValueError("Load trained weights in evaluation mode")
        x = torch.from_numpy(planes(raw)).to(self.pick.weight.device)
        logit = self(x.float()[None] / 255).item()
        if not np.isfinite(logit):
            raise ArithmeticError("Nonfinite reader decision")
        return logit


def restore(name, expected, device, folder=WORK):
    raw = (Path(folder) / (name + ".safetensors")).read_bytes()
    if pages.tag(raw) != expected:
        raise ValueError("Unexpected selector bytes")
    with torch.inference_mode(False), torch.random.fork_rng(devices=[]):
        module = Layout() if name == "labels" else Inspector()
        module.load_state_dict(load(raw), strict=True)
    return module.eval().requires_grad_(False).to(device)


class Reader(pages.Reader):
    def __init__(self, photo, direct, native, companion):
        super().__init__(photo, native, companion)
        self.direct = direct

    @classmethod
    def load(cls, checksums, *, device="cuda:0", graphs=True, folder=WORK):
        if device != "cuda:0":
            raise ValueError("Use the original CPU path for Lines alone")
        photo = restore("photo", checksums["photo"], device, folder)
        direct = restore("direct", checksums["direct"], device, folder)
        original = pages.Reader.load(device=device, graphs=graphs)
        return cls(photo, direct, original.native, original.companion)

    @torch.inference_mode()
    def ask(self, question, page, *, arm=None):
        if arm not in (None, "switch"):
            return super().ask(question, page, arm=arm)
        with self.lock:
            q, p = pages.observe(question), pages.observe(page)
            if q.marks is not None and len(q.marks.ink) > 2048:
                raise ValueError("Use a question up to 2048 signs")
            h = pages.tag(q.marks.payload) if q.marks is not None else None
            direct = p.marks is not None
            score = (
                self.direct.measure(p.picture())
                if direct
                else self.selector.measure(p.source)
            )
            if score > 0:
                return pages.Reading(
                    self.companion.ask(q, p),
                    score,
                    "general-marks" if direct else "scan",
                    h,
                )
            value = self._native(q, p)
            if value.stop == "rejected" and not direct:
                return pages.Reading(self.companion.ask(q, p), score, "rejected", h)
            return pages.Reading(value, score, "marks" if direct else "lines", h)
