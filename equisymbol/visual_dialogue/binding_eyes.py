"""Shared optics for questions, photographs and anonymous glyph strips.

All indices in the answer space address original pixels. The secondary spelling
readout is downstream of the proposal index. Selection takes visual features,
which include soft, pre-decision coordinates from a spelling-trained eye.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from PIL import Image
import torch
from . import glyph_query as g, word_vision as w, search_ink

LIMIT = 32
ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyz"
VISUAL = w.DIM + 2 * w.CLASSES + w.SLOTS
SPACE = 20


def bands(profile, gap):
    """Intervals with foreground, joining gaps shorter than gap."""
    idx = np.flatnonzero(profile)
    if not len(idx):
        return []
    where = np.flatnonzero(np.diff(idx) > gap)
    return list(
        zip(
            idx[np.r_[0, where + 1]].tolist(),
            (1 + idx[np.r_[where, len(idx) - 1]]).tolist(),
        )
    )


def windows(image):
    x = g.gray(image)
    if x.size > 32_000_000 or max(x.shape) > 16384:
        raise ValueError("Split this picture of the question")
    # A global polarity and a threshold relative to paper. Keep fine strokes.
    if float(x.mean()) < 127.5:
        x = 255 - x
    lo = int(x.min())
    hi = int(x.max())
    if hi - lo < 12:
        return [], [], 0
    mask = x < lo + 0.74 * (hi - lo)
    occupied = mask.any(1)
    spans = bands(occupied, 1)
    tall = max(b - a for a, b in spans)
    rows = bands(occupied, max(2, round(0.32 * tall)))
    rects = []
    for top, bottom in rows:
        cols = mask[top:bottom].any(0)
        size = bottom - top
        gap = max(2, round(0.33 * size))
        rects.extend([left, top, right, bottom] for left, right in bands(cols, gap))
    n = len(rects)
    if n > LIMIT:
        rects = rects[: LIMIT // 2] + rects[-LIMIT // 2 :]
    return [g.printed(x[t:b, left:r]) for left, t, r, b in rects], rects, n


def posterior_features(code, logits):
    p = logits.float().softmax(-1)
    # Probability of reaching each position, then emitting a mark there.
    live = (1.0 - p[..., -1]).cumprod(1)
    weight = torch.cat((torch.ones_like(live[:, :1]), live[:, :-1]), 1)
    mean = (p * weight.unsqueeze(2)).sum(1) / weight.sum(1, keepdim=True)
    return torch.cat((code.float(), p[:, 0], mean, live), -1)


def reading(path):
    marks = []
    for a in path:
        if a == len(ALPHABET) + 1:
            return "".join(marks), "end"
        if a == len(ALPHABET):
            marks.append("�")
        elif 0 <= a < len(ALPHABET):
            marks.append(ALPHABET[a])
        else:
            raise ValueError("Invalid glyph position")
    return "".join(marks), "limit"


def geometry(photo, boxes, confidence):
    import cv2

    rgb = np.asarray(photo.convert("RGB"))
    box = boxes.astype(np.float64) / np.tile(photo.size, 2)
    centre = (box[:, :2] + box[:, 2:]) * 0.5
    side = box[:, 2:] - box[:, :2]
    logside = np.log(side)
    rank = np.arange(len(box))
    stats = []
    for left, top, right, bottom in boxes:
        # No halo. Overlapping proposals are also removed from the auxiliary.
        mu, sigma = cv2.meanStdDev(rgb[top:bottom, left:right])
        stats.append([*(mu[:, 0] / 64 - 2), *(sigma[:, 0] / 48)])
    out = np.column_stack(
        (
            box,
            centre * 4 - 2,
            logside + 2.5,
            logside[:, 0] - logside[:, 1],
            2 * confidence - 1,
            np.log(np.maximum(1.0e-8, confidence)).clip(-12, 0) * 0.5,
            np.log1p(rank),
            rank == 0,
            np.sqrt(side.prod(1)) * 10,
            stats,
        )
    )
    if out.shape != (len(boxes), SPACE) or not np.isfinite(out).all():
        raise ValueError("Invalid word geometry")
    return out.astype(np.float32)


@dataclass(frozen=True)
class Sheet:
    size: tuple[int, int]
    boxes: np.ndarray
    confidence: np.ndarray
    scene: np.ndarray
    codes: np.ndarray
    spell: np.ndarray

    def table(self):
        return np.concatenate((self.codes, self.scene), axis=-1)


@dataclass(frozen=True)
class Inquiry:
    codes: np.ndarray
    boxes: list[list[int]]
    count: int


class Optics(search_ink.Search):
    @torch.inference_mode()
    def regions(self, tiles):
        if not tiles:
            return np.zeros((0, VISUAL), np.float16), np.zeros((0, w.SLOTS), np.uint8)
        x = np.stack(tiles)
        if x.dtype != np.uint8 or x.shape[1:] != (g.H, g.W):
            raise ValueError("Invalid word picture")
        code, logits = self.matcher(
            torch.as_tensor(x, device=self.device).unsqueeze(1), aux=True
        )
        y = posterior_features(code, logits)
        if not torch.isfinite(y).all().item():
            raise FloatingPointError("Invalid visual observations")
        return y.half().cpu().numpy(), logits.argmax(-1).byte().cpu().numpy()

    @torch.inference_mode()
    def inspect(self, photo):
        if (
            not isinstance(photo, Image.Image)
            or photo.width * photo.height > 32_000_000
        ):
            raise ValueError("Expected a picture of up to 32 megapixels")
        x = g.gray(photo)
        fields = []
        for side in search_ink.SCALES:
            view, plane = g.view(x, side)
            y = self.detector(torch.as_tensor(view, device=self.device)[None, None])[0]
            fields.append(search_ink.peaks(y, plane).cpu().numpy())
        boxes, conf = search_ink.bank(fields, photo.size)
        codes, spell = self.regions([g.word(x, b) for b in boxes])
        return Sheet(
            photo.size, boxes, conf, geometry(photo, boxes, conf), codes, spell
        )

    @torch.inference_mode()
    def inquire(self, image):
        tiles, boxes, n = windows(image)
        codes, _ = self.regions(tiles)
        return Inquiry(codes, boxes, n)


def pack(sheet, query):
    """The only values visible to the decision network."""
    n = len(sheet.boxes)
    m = len(query.codes)
    if not 1 <= n <= g.COUNT or m > LIMIT:
        raise ValueError("Region count")
    scene = np.zeros((g.COUNT, VISUAL + SPACE), np.float16)
    scene[:n] = sheet.table()
    question = np.zeros((LIMIT, VISUAL), np.float16)
    question[:m] = query.codes
    return scene, question, n, m
