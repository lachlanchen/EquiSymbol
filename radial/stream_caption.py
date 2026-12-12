"""Link book illustrations to their printed labels without renaming the glyphs."""

from __future__ import annotations
from dataclasses import dataclass
from statistics import median
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
from safetensors.torch import load
import torch
from torch import nn

from .stream_page_series import column_like

W, H = 32, 48


def cluster(items):
    """Indices into the original visual stream. No crop is deleted by grouping."""
    old = tuple(range(len(items)))
    if column_like(items):
        return old
    candidates = [j for j, r in enumerate(items) if r.role == "column"]
    if len(candidates) < max(4, len(items) // 2 + 1):
        return ()

    def center(j, k):
        return sum(items[j].box[k::2]) * 0.5

    xs = [center(i, 0) for i in candidates]
    mx = median(xs)
    dx = median(items[j].box[2] - items[j].box[0] for j in candidates)
    near = [j for j in candidates if abs(center(j, 0) - mx) <= 0.65 * dx]
    if len(near) < max(4, len(items) // 2 + 1):
        return ()
    ids = tuple(sorted(near, key=lambda i: center(i, 1)))
    dy = median(items[j].box[3] - items[j].box[1] for j in ids)
    if any(center(j, 1) - center(i, 1) < 0.50 * dy for i, j in zip(ids, ids[1:])):
        return ()
    return ids


def neighbor_box(width, height, rect):
    """A readable strip of the upright original, including uncertain print."""
    x, y, a, b = rect
    if not (0 <= x < a <= width and 0 <= y < b <= height):
        raise ValueError("Invalid region")
    cx, cy = (x + a) * 0.5, (y + b) * 0.5
    x0, y0, x1, y1 = (
        round(v)
        for v in (cx + 0.067 * width, cy - 0.073 * width, cx + 0.158 * width, cy + 0.073 * width)
    )
    if x0 >= width or x1 <= x0 or y1 <= y0:
        return None
    return (x0, max(0, y0), min(width, x1), min(height, y1))


def grayscale(image):
    if image.mode == "L":
        return image
    if "A" in image.getbands() or image.info.get("transparency") is not None:
        return Image.alpha_composite(
            Image.new("RGBA", image.size, "white"), image.convert("RGBA")
        ).convert("L")
    return image.convert("L")


def thumbnail(gray, rect):
    if rect is None:
        return np.zeros((H, W), np.float32)
    return (255 - np.asarray(gray.crop(rect).resize((W, H), Image.Resampling.LANCZOS), np.float32)) / 255


def block(i, o, stride):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, stride=stride, padding=1, bias=False), nn.BatchNorm2d(o), nn.SiLU()
    )


class ReaderNet(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.net = nn.Sequential(
            block(1, 12, 2),
            block(12, 24, 2),
            block(24, 32, 1),
            block(32, 36, 2),
            block(36, 48, 1),
            nn.AdaptiveAvgPool2d((3, 2)),
            nn.Flatten(),
            nn.Linear(48 * 6, count),
        )

    def forward(self, x):
        return self.net(x)


@dataclass(frozen=True)
class Caption:
    index: int
    box: tuple[int, int, int, int] | None
    label: str | None
    confidence: float


class CaptionReader:
    def __init__(self, net, labels, minimum, mode="caption"):
        self.net = net.eval()
        self.labels = tuple(labels)
        self.minimum = float(minimum)
        self.mode = mode
        if (
            len(self.labels) < 2
            or self.labels[0] is not None
            or len(set(self.labels)) != len(self.labels)
            or any(not isinstance(s, str) or not s for s in self.labels[1:])
            or mode not in ("caption", "form")
            or not 0 <= self.minimum <= 1
        ):
            raise ValueError("Invalid trained label inventory")

    @classmethod
    def load(cls, path, card):
        raw = Path(path).read_bytes()
        if not card.get("model") or hashlib.sha256(raw).hexdigest() != card["model"]:
            raise ValueError("Unverified reading model")
        net = ReaderNet(len(card["labels"]))
        net.load_state_dict(load(raw), strict=True)
        return cls(net, card["labels"], card["threshold"], card["mode"])

    @torch.inference_mode()
    def read(self, image, items, indices=None):
        ids = cluster(items) if indices is None else tuple(indices)
        if not ids:
            return ()
        if len(ids) != len(set(ids)) or min(ids) < 0 or max(ids) >= len(items):
            raise ValueError("Invalid association")
        gray = grayscale(image)
        regions = [
            neighbor_box(*image.size, items[i].box) if self.mode == "caption" else items[i].box
            for i in ids
        ]
        batch = torch.from_numpy(np.stack([thumbnail(gray, rect) for rect in regions]))
        probs = self.net(batch.unsqueeze(1)).softmax(-1)
        if probs.shape != (len(ids), len(self.labels)) or not torch.isfinite(probs).all():
            raise ValueError("Invalid class distribution")
        mass, chosen = probs.max(-1)
        return tuple(
            Caption(i, b, self.labels[j] if b and p >= self.minimum else None, p)
            for i, b, j, p in zip(ids, regions, chosen.tolist(), mass.tolist(), strict=True)
        )

    def __call__(self, page):
        return self.read(page.plane, page.items)
