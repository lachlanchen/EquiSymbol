"""Labeled end points and crop targets for the three visual branches."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
from torch.nn import functional as F
import cv2

from equisymbol.document_eye import field_sight as m

HEIGHT, WIDTH = 192, 384
LABELS = 15  # right/left peaks and slack, linked tag, 8 joint offsets, 2 left offsets
X0 = np.array(m.CENTER, dtype=np.float32)
DX = np.array(m.SCALE, dtype=np.float32)
NEAR = np.exp(-0.5 * (np.arange(-4, 5, dtype=np.float32) / 1.1) ** 2)
NEAR = NEAR[:, None] * NEAR[None, :]
assert NEAR[4, 4] == 1


def points(dest, x, y, first):
    h, w = dest.shape[1:]
    i, j = int(x // m.STEP), int(y // m.STEP)
    if i < 0 or i >= w or j < 0 or j >= h:
        return
    x0, y0, x1, y1 = max(0, i - 4), max(0, j - 4), min(w, i + 5), min(h, j + 5)
    a = dest[first + 1, y0:y1, x0:x1]
    np.maximum(a, NEAR[y0 - j + 4 : y1 - j + 4, x0 - i + 4 : x1 - i + 4], out=a)
    dest[first, j, i] = 1.0
    return j, i, (i + 0.5) * m.STEP, (j + 0.5) * m.STEP


def targets(arr, h=HEIGHT, w=WIDTH):
    result = np.zeros((LABELS, h // m.STEP, w // m.STEP), np.float32)
    for item in arr:
        x, y, r, s = item[:4]
        b = (y + s) / 2
        left = points(result, x + m.OFFSET, b, 2)
        if left is not None:
            j, i, u, v = left
            result[13:, j, i] = ((x + m.OFFSET - u) / m.STEP, (b - v) / m.STEP)
        right = points(result, r - m.OFFSET, b, 0)
        if right is not None:
            j, i, u, v = right
            result[4, j, i] = item[8]
            result[5:13, j, i] = (item[:8] - (u, v) * 4 - X0) / DX
            if not item[8]:
                result[9:13, j, i] = 0.0
    return result


def focal(x, t, mask):
    # Penalize off-centre positives less when close to a labeled point.
    weight = t + (1 - t) * (1 - mask).pow(4)
    logits = x * (1 - 2 * t)
    return (
        F.softplus(logits) * logits.sigmoid().square() * weight
    ).sum() / t.sum().clamp_min(1.0)


def loss(z, t):
    a, close, b, near, tag = t[:, :5].unbind(1)
    box = F.smooth_l1_loss(z[:, 2:10], t[:, 5:13], reduction="none", beta=0.16)
    left = F.smooth_l1_loss(z[:, 11:13], t[:, 13:15], reduction="none", beta=0.25)
    term = focal(z[:, 0], a, close) + 0.65 * focal(z[:, 10], b, near)
    denominator = a.sum().clamp_min(1.0)
    presence = (
        F.binary_cross_entropy_with_logits(z[:, 1], tag, reduction="none") * a
    ).sum()
    head = (box[:, :4].sum(1) * a).sum()
    stamp = (box[:, 4:].sum(1) * a * tag).sum()
    side = (left.sum(1) * b).sum() / b.sum().clamp_min(1.0)
    return (
        term
        + 0.55 * side
        + (0.6 * presence + 0.85 * head) / denominator
        + 0.55 * stamp / (a * tag).sum().clamp_min(1.0)
    )


def encode(rows, w, h):
    def rect(d):
        if d is None:
            return [0] * 4
        return [a * b for a, b in zip(d, (w, h, w, h), strict=True)]

    return np.array(
        [
            rect(row["box"]) + rect(row["tag"]) + [float(row["tag"] is not None)]
            for row in rows
        ],
        np.float32,
    )


@dataclass
class Sheet:
    gray: np.ndarray
    marks: np.ndarray

    @classmethod
    def make(cls, im, rows):
        return cls(np.asarray(im.convert("L")), encode(rows, *im.size))

    def ink(self, i, rng):
        x, y, r, s = self.marks[i, :4]
        factor = rng.uniform(0.94, 1.06)
        # Give several members of a page a chance to appear as neighbours.
        cx = r - m.OFFSET if rng.random() > 0.24 else x + m.OFFSET
        u = rng.uniform(0.29, 0.84) * WIDTH
        v = rng.uniform(0.1, 0.90) * HEIGHT
        tx, ty = u - factor * cx, v - factor * (y + s) / 2
        crop = cv2.warpAffine(
            self.gray,
            np.array([[factor, 0, tx], [0, factor, ty]], np.float32),
            (WIDTH, HEIGHT),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255,
        )
        move = self.marks.copy()
        move[:, :8] *= factor
        move[:, :8] += (tx, ty) * 4
        if rng.random() < 0.22:
            crop = cv2.GaussianBlur(crop, (3, 3), 0.45)
        return 255 - crop, targets(move)

    def read(self, i, tag=False, rng=None):
        a = 4 if tag else 0
        x, y, r, s = self.marks[i, a : a + 4]
        if s <= y:
            raise ValueError("Unmarked training crop")
        if rng is not None:
            u1, v1, u2, v2 = np.clip(rng.normal(size=4), -2.0, 2.0)
            scale = 1.5 if tag else 2.0
            x += u1 * scale
            r += u2 * scale
            y += v1 * 1.25
            s += v2 * 1.25
        h, w = self.gray.shape
        x, y = max(0, min(w - 1, round(x))), max(0, min(h - 1, round(y)))
        return m.band(
            self.gray[y : max(y + 1, round(s)), x : max(x + 1, round(r))], code=tag
        )


def labels(word):
    if (
        not word.isascii()
        or not word.islower()
        or not word.isalpha()
        or not 1 <= len(word) <= 16
    ):
        raise ValueError("Unlabeled word")
    return [ord(c) - 96 for c in word] + [0] * (16 - len(word))


def shapes(values):
    return torch.tensor([labels(x) for x in values], dtype=torch.long)


def read_loss(logits, letters):
    n = letters.count_nonzero(-1)
    lp = logits.log_softmax(-1).transpose(0, 1).contiguous()
    # CPU lengths avoid packet padding being counted as letters.
    length = n.detach().cpu()
    loss = F.ctc_loss(
        lp,
        letters,
        torch.full_like(length, len(lp)),
        length,
        reduction="none",
        zero_infinity=False,
    )
    return (loss / n).mean()
