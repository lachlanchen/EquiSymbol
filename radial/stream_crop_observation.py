"""Reconsider the strokes in already delimited marks.

No line identity, proposed letter, score, language or typeface enters the
recognition layer. The original observation and the radiometry can be
carried separately. A fresh measurement never changes a source rectangle.
"""

from __future__ import annotations

from math import log1p

import torch
from torch import nn
import numpy as np
import cv2

from .stream_reading_layer import Layer, FEATURES, LENGTH, HIDDEN
from .stream_atlas import luminance

EXTRA = 12


def tone(gray):
    """Twelve local measurements before contrast normalization, in half precision."""
    if not isinstance(gray, np.ndarray) or gray.dtype != np.uint8 or gray.ndim != 2 or not gray.size:
        raise ValueError("Expected nonempty byte image")
    h, w = gray.shape
    m, s = cv2.meanStdDev(gray)
    lo, hi, _, _ = cv2.minMaxLoc(gray)
    n = h * w
    vals = (
        log1p(w) / 5,
        log1p(h) / 5,
        w / (w + h),
        m[0, 0] / 255,
        s[0, 0] / 127.5,
        lo / 255,
        hi / 255,
        (hi - lo) / 255,
        np.count_nonzero(gray < 64) / n,
        np.count_nonzero(gray < 128) / n,
        np.count_nonzero(gray < 192) / n,
        np.count_nonzero(gray < 224) / n,
    )
    return np.asarray(vals, dtype="<f2")


def supplement(page):
    if not len(page):
        return torch.empty((0, EXTRA))
    return torch.from_numpy(np.stack([tone(luminance(g)) for g in page.cells])).float()


class CropLayer(Layer):
    def __init__(self, count, extended):
        super().__init__(count, "field")
        self.tone = nn.Linear(EXTRA, HIDDEN, bias=False) if extended else None
        if extended:
            nn.init.zeros_(self.tone.weight)

    def contextual(self, x, keep=None):
        if self.tone is None:
            return super().contextual(x[..., :FEATURES], keep)
        if x.ndim != 3 or x.shape[-1] != FEATURES + EXTRA or not 1 <= x.size(1) <= LENGTH:
            raise ValueError("Attach twelve measurements to each visual vector")
        z = self.project[0](x[..., :FEATURES]) + self.tone(x[..., FEATURES:])
        z = self.project[1](z)
        z = z + self.position[: x.size(1)].to(z.dtype)
        key = None if keep is None else keep[:, None, None, :]
        for block in self.blocks:
            z = block(z, key)
        return self.norm(z)


@torch.inference_mode()
def project(reader, pages, values, extra=None, *, budget=1536):
    """Run a fitted crop reader with optional replacement observations."""
    from .stream_optical_words import encode

    original = list(pages)
    levels = list(values)
    if not LENGTH <= budget <= 3072 or not isinstance(reader.layer, CropLayer) or reader.layer.training:
        raise ValueError("Restore a fitted crop layer first")
    if reader.layer.tone is None and extra is None:
        return reader.project(original, levels, max_positions=budget)
    if extra is None:
        extra = [supplement(p) for p in original]
    blocks = []
    results = []
    for i, (page, observed, s) in enumerate(zip(original, levels, extra, strict=True)):
        n = len(page)
        if (
            observed.shape != (n, FEATURES)
            or s.shape != (n, EXTRA)
            or not observed.is_floating_point()
            or not s.is_floating_point()
        ):
            raise ValueError("Supply one observation for every visible position")
        values = torch.cat((observed.cpu(), s.cpu()), dim=1)
        if not values.isfinite().all():
            raise ValueError("Invalid position value")
        blocks.extend((i, k, values[k : k + LENGTH]) for k in range(0, n, LENGTH))
        results.append(torch.empty(n, 3))
    blocks.sort(key=lambda t: -len(t[2]))
    k = 0
    while k < len(blocks):
        width = len(blocks[k][2])
        batch = blocks[k : k + budget // width]
        length = torch.tensor([len(t[2]) for t in batch], device=reader.device)
        keep = torch.arange(width, device=reader.device)[None, :] < length[:, None]
        x = torch.nn.utils.rnn.pad_sequence([t[2] for t in batch], batch_first=True).to(
            reader.device, dtype=torch.float32
        )
        logits = reader.layer(x, reader.bank, keep)
        high, idx = logits.max(-1)
        norm = logits.logsumexp(-1)
        logits.scatter_(-1, idx[..., None], -torch.inf)
        second = logits.amax(-1)
        out = torch.stack((idx.float(), (high - norm).exp(), (second - norm).exp()), -1).cpu()
        for j, (i, offset, t) in enumerate(batch):
            results[i][offset : offset + len(t)] = out[j, : len(t)]
        k += len(batch)
        del logits
    return [
        reader.translate(
            p, b"".join(encode(int(i)) for i in row[:, 0]), row[:, 1].tolist(), row[:, 2].tolist()
        )
        for p, row in zip(original, results, strict=True)
    ]
