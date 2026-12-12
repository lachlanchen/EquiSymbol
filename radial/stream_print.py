"""Verify a visual-word candidate against the surrounding print.

No access to the text layer, fonts, page identity, or a list of characters.
Convert the image only for scoring. Retain the untouched crop at the output.
"""

from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from PIL import Image, ImageOps
from .stream_inline import Paragraph, Mark, Unit, Local, extract, MAX_PIXELS, MAX_PREDICTIONS, iou
from .stream_folio import size_ok

SIDE = 48
FLOOR = 0.01


def tiles(raw, boxes):
    """Keep a native-resolution patch centered on each proposed ink extent."""
    if raw.ndim != 2 or raw.dtype != np.uint8:
        raise ValueError("expected unsigned luminance")
    h, w = raw.shape
    data = np.empty((len(boxes), 2, SIDE, SIDE), np.uint8)
    data.fill(0)
    for j, (x, y, r, b) in enumerate(boxes):
        if not (0 <= x < r <= w and 0 <= y < b <= h):
            raise ValueError("invalid source location")
        u, v = (x + r - SIDE) // 2, (y + b - SIDE) // 2
        a, c, e, f = max(u, 0), max(v, 0), min(w, u + SIDE), min(h, v + SIDE)
        data[j, 0, c - v : f - v, a - u : e - u] = 255 - raw[c:f, a:e]
        data[j, 1, max(0, y - v) : min(SIDE, b - v), max(0, x - u) : min(SIDE, r - u)] = 255
    return torch.from_numpy(data)


class PrintCheck(nn.Module):
    """Local raster statistics at three spatial scales."""

    def __init__(self):
        super().__init__()
        self.tower = nn.Sequential(
            nn.PixelUnshuffle(2),
            Unit(16, 16),
            Unit(16, 20, 2),
            Local(20),
            Unit(20, 32, 2),
            Local(32),
            Unit(32, 36, 2),
            Unit(36, 36),
            nn.AdaptiveAvgPool2d(1),
        )
        self.output = nn.Linear(36, 1)

    def forward(self, crop):
        value = crop.float() / 255.0
        dark, mask = value.unbind(1)
        # The first channel preserves all 256 levels. Edges with intermediate
        # values and nearly-white JPEG interiors are separate, learnable cues.
        gray = 4 * dark * (1 - dark)
        faint = torch.clamp(17 * dark, max=1.0) - dark
        h = torch.stack((dark, mask, gray, faint), dim=1)
        return self.output(self.tower(h).flatten(1))[:, 0]


def grayscale(image):
    if not isinstance(image, Image.Image) or not size_ok(*image.size):
        raise ValueError("expected a bounded book page")
    upright = ImageOps.exif_transpose(image).convert("RGBA")
    back = Image.new("RGB", upright.size, "white")
    back.paste(upright, mask=upright.getchannel("A"))
    return np.asarray(back.convert("L"))


def proposals(reader, raw):
    """Tile at native pitch when necessary. Only stitch at the final geometry."""
    h, w = raw.shape
    if w * h <= MAX_PIXELS:
        return reader.candidates(Image.fromarray(raw), floor=FLOOR)
    # Prefer blank-row cuts in reading layouts. Allow a margin on both sides
    # of a difficult seam. Ownership of a centre is unique across the seam.
    if w > 2048:
        span = 1100
        blocks = []
        for col in range(0, w, span):
            lo = max(0, col - 66)
            block = raw[:, lo : min(w, col + span + 66)]
            for m in proposals(reader, block):
                a, b, x, y = m.box
                if col <= (a + x) / 2 + lo < col + span:
                    blocks.append(Mark((a + lo, b, x + lo, y), m.probability))
    else:
        span = MAX_PIXELS // w - 148
        row = 0
        blocks = []
        low = np.sum(raw < 180, 1)
        while row < h:
            end = min(h, row + span)
            if end < h:
                clear = np.flatnonzero(low[end - 128 : end] == 0)
                if clear.size:
                    end += int(clear[-1]) - 127
            lo = max(0, row - 68)
            for m in reader.candidates(Image.fromarray(raw[lo : min(h, end + 68)]), floor=FLOOR):
                a, b, x, y = m.box
                if row <= (b + y) / 2 + lo < end:
                    blocks.append(Mark((a, b + lo, x, y + lo), m.probability))
            row = end
    blocks.sort(key=lambda m: -m.probability)
    if len(blocks) <= 1:
        return tuple(blocks)
    chosen = []
    occupied = {}
    for m in blocks:
        a, b, x, y = m.box
        buckets = [
            (j, k) for j in range(a // 64, (x - 1) // 64 + 1) for k in range(b // 64, (y - 1) // 64 + 1)
        ]
        if any(iou(m.box, bx) > 0.35 for k in buckets for bx in occupied.get(k, ())):
            continue
        chosen.append(m)
        for k in buckets:
            occupied.setdefault(k, []).append(m.box)
        if len(chosen) == MAX_PREDICTIONS:
            break
    return tuple(chosen)


class Verified:
    def __init__(self, detector: Paragraph, model: PrintCheck, threshold: float):
        if not 0 <= threshold <= 1:
            raise ValueError("invalid verifier threshold")
        self.detector = detector
        self.model = model.eval()
        self.threshold = threshold

    @classmethod
    def load(cls, detector, path, *, expected, threshold, device="cpu"):
        from safetensors.torch import load

        blob = Path(path).read_bytes()
        if not expected or hashlib.sha256(blob).hexdigest() != expected:
            raise ValueError("verifier file changed")
        model = PrintCheck()
        model.load_state_dict(load(blob), strict=True)
        return cls(detector, model.to(device), threshold)

    @torch.inference_mode()
    def score(self, raw, found):
        if not found:
            return ()
        arr = tiles(raw, [m.box for m in found])
        dev = next(self.model.parameters()).device
        adjustment = torch.cat([self.model(part.to(dev)).cpu() for part in arr.split(128)])
        initial = torch.as_tensor([m.probability for m in found])
        confidence = (adjustment + 0.5 * torch.logit(initial, eps=1e-6)).sigmoid()
        if not torch.isfinite(confidence).all():
            raise ArithmeticError("invalid print score")
        return tuple(Mark(p.box, c) for p, c in zip(found, confidence.tolist(), strict=True))

    def both(self, image):
        raw = grayscale(image)
        found = proposals(self.detector, raw)
        return found, self.score(raw, found)

    def candidates(self, image, *, floor=None):
        threshold = self.threshold if floor is None else floor
        if not 0 <= threshold <= 1:
            raise ValueError("bad selection")
        return tuple(p for p in self.both(image)[1] if p.probability >= threshold)

    def __call__(self, image):
        return extract(image, self.candidates(image))
