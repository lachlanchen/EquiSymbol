"""Read a dense plate at a resolution selected without labels or a collection identifier."""

from __future__ import annotations
from dataclasses import dataclass
from statistics import median

from PIL import Image, ImageOps
import numpy as np
import torch
from torch.nn import functional as F

from radial.stream_locator import line_order, surface, MINIMUM
from radial.stream_rubbing_camera import Inspection, decode, merge, admits
from radial.stream_folio import size_ok

SCALES = (1024, 1536, 2048)


def span(p):
    a, b, r, s = p.box
    return max(r - a, s - b)


def needs_detail(size, spots):
    width = max(size)
    if width <= 1024:
        return False
    return (
        width > 2048 or len(spots) >= 12 or (len(spots) >= 4 and median(map(span, spots)) < 0.05 * width)
    )


def backed(spots):
    """Strength of the best nearby partner. Coordinates are in original pixels."""
    box = np.asarray([s.box for s in spots], np.float64).reshape(-1, 4)
    c = (box[:, :2] + box[:, 2:]) / 2
    width = np.array([span(s) for s in spots], float)
    score = np.array([s.score for s in spots])
    out = score.copy()
    for first in range(0, len(spots), 64):
        i = np.arange(first, min(len(spots), first + 64))
        near = ((c[i, None] - c[None]) ** 2).sum(-1) <= (
            3 * np.maximum(width[i, None], width[None, :])
        ) ** 2
        near[np.arange(len(i)), i] = False
        best = (near * score[None, :]).max(1)
        out[i] = np.where(score[i] >= 0.50, score[i], np.minimum(score[i], best))
    return out


def stage(image, level):
    if level not in SCALES or not size_ok(*image.size):
        raise ValueError("Invalid frame")
    w, h = image.size
    a, b = max(1, round(w * level / max(w, h))), max(1, round(h * level / max(w, h)))
    # Keep only one convolution grid of padding. Its origin is aligned at multiples of 16.
    px, py = (-a) % 16, (-b) % 16
    canvas = Image.new("L", (a + px, b + py), 255)
    canvas.paste(image.convert("L").resize((a, b), Image.Resampling.BILINEAR), (0, 0))
    return canvas, (0, 0, a, b, w, h)


@torch.inference_mode()
def candidates(net, picture, level):
    if net.training:
        raise ValueError("Require frozen detector")
    im, geo = stage(picture, level)
    source = torch.from_numpy(np.array(im)[None, None]).to(next(net.parameters()).device)
    center, dist, q = net(source)
    score = center.sigmoid() * q.sigmoid()
    peaks = (score >= MINIMUM) & (score == F.max_pool2d(score, 3, 1, 1))
    y, x = torch.where(peaks[0, 0])
    coords = torch.stack((x.float(), y.float(), score[0, 0, y, x], *dist[0, :, y, x].unbind(0)), 1)
    return tuple(s for row in coords.cpu().numpy() if (s := decode(row, geo)) is not None)


@dataclass(frozen=True)
class Detail:
    scales: tuple[int, ...]
    threshold: float
    paired: bool

    def __post_init__(self):
        if (
            tuple(sorted(set(self.scales))) != self.scales
            or set(self.scales) - set(SCALES)
            or not 0.15 <= self.threshold <= 0.55
            or not isinstance(self.paired, bool)
        ):
            raise ValueError("unknown scale selection")

    def apply(self, pools):
        items = merge(*(pools[k] for k in self.scales))
        scores = backed(items) if self.paired else [s.score for s in items]
        return line_order(s for s, v in zip(items, scores, strict=True) if v >= self.threshold)


class ScaleCamera:
    def __init__(self, base, policy):
        self.base, self.policy = base, policy

    def propose(self, picture):
        low = self.base.locate([picture])[0]
        if not self.policy.scales or not needs_detail(picture.size, low):
            return low, False
        pool = {k: candidates(self.base.net, picture, k) for k in self.policy.scales}
        return self.policy.apply(pool), True

    def inspect(self, image):
        if not isinstance(image, Image.Image) or not size_ok(*image.size):
            raise ValueError("Require a bounded photograph")
        rgb = ImageOps.exif_transpose(image)
        spots, _ = self.propose(rgb)
        return Inspection(spots, surface(rgb, spots), admits(spots))
