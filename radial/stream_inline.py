"""Detect drawings which take a word position in unmarked printed lines.

The detector has no character vocabulary. Its only outputs are centres, extents
and confidence. Always sample the original RGBA plane for the returned atoms.
"""

from __future__ import annotations
from dataclasses import dataclass
import hashlib
from pathlib import Path
import math

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F

from radial.stream_folio import Folio, Glyph, size_ok

STRIDE = 4
REFERENCE = 32
MAX_PREDICTIONS = 2048
MAX_PIXELS = 2_000_000


class Unit(nn.Sequential):
    def __init__(self, c, d, step=1, gap=1):
        super().__init__(
            nn.Conv2d(c, d, 3, step, gap, dilation=gap, bias=False),
            nn.BatchNorm2d(d),
            nn.SiLU(inplace=True),
        )


class Local(nn.Module):
    def __init__(self, d, gap=1):
        super().__init__()
        self.delta = nn.Sequential(Unit(d, d, gap=gap), Unit(d, d))

    def forward(self, x):
        return x + self.delta(x)


class Heat(nn.Module):
    """Full pixel phases followed by a 4px lattice. Retain fine stroke texture."""

    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(
            nn.PixelUnshuffle(2),
            Unit(4, 16),
            Unit(16, 24, 2),
            Unit(24, 32),
            Local(32),
            Local(32, 2),
            Local(32, 3),
            Local(32),
            Unit(32, 32),
        )
        self.center = nn.Conv2d(32, 1, 1)
        nn.init.constant_(self.center.bias, -3.0)
        self.rectangle = nn.Conv2d(32, 4, 1)

    def forward(self, x):
        y = self.local(x)
        return self.center(y)[:, 0], self.rectangle(y)


def iou(a, b):
    x, y, w, h = a
    i, j, r, s = b
    c = max(0, min(w, r) - max(x, i)) * max(0, min(h, s) - max(y, j))
    return c / max(1, (w - x) * (h - y) + (r - i) * (s - j) - c)


def adjust(region, foreground):
    """Snap the four cuts to nearby low-ink gaps before tightening."""
    h, w = foreground.shape
    x, y, r, b = region
    x = max(0, min(w - 1, round(x)))
    y = max(0, min(h - 1, round(y)))
    r = max(x + 1, min(w, round(r)))
    b = max(y + 1, min(h, round(b)))
    if (r - x) < 2 or (b - y) < 3:
        return

    def gap(v, i, extent):
        radius = min(5, max(1, round(extent * 0.16)))
        lo = max(0, i - radius)
        hi = min(len(v), i + radius)
        return min(
            range(lo, hi + 1),
            key=lambda j: (
                (int(v[j]) if j < len(v) else 0) + (int(v[j - 1]) if j else 0) + 0.39 * abs(i - j),
                abs(i - j),
                j,
            ),
        )

    across = foreground[y:b, :].sum(0)
    x, r = gap(across, x, r - x), gap(across, r, r - x)
    if r <= x:
        return
    down = foreground[:, x:r].sum(1)
    y, b = gap(down, y, b - y), gap(down, b, b - y)
    if b <= y:
        return
    j, i = np.where(foreground[y:b, x:r])
    if len(j) < 5:
        return
    return (x + int(i.min()), y + int(j.min()), x + int(i.max()) + 1, y + int(j.max()) + 1)


@dataclass(frozen=True, slots=True)
class Mark:
    box: tuple
    probability: float


def in_order(marks):
    """Cluster by vertical overlap, with a fresh row when the centre band changes."""
    lines = []
    for m in sorted(marks, key=lambda t: (t.box[1] + t.box[3], t.box[0])):
        x, y, r, b = m.box
        mid = (y + b) / 2
        if not lines or mid - lines[-1][0] > 0.52 * min(lines[-1][1], b - y):
            lines.append((mid, b - y, []))
        lines[-1][-1].append(m)
    return [sorted(row, key=lambda m: m.box[0]) for _, _, row in lines]


def extract(image, marks):
    picture = ImageOps.exif_transpose(image)
    if not size_ok(*picture.size):
        raise ValueError("page exceeds the image limit")
    if len(marks) > MAX_PREDICTIONS:
        raise ValueError("split page into smaller regions")
    cells = []
    for i, line in enumerate(in_order(marks)):
        for m in line:
            x, y, r, b = m.box
            if not (0 <= x < r <= picture.width and 0 <= y < b <= picture.height):
                raise ValueError("out of bounds")
            cells.append(
                Glyph.from_image(
                    picture.crop(m.box),
                    box=tuple(m.box),
                    line=i,
                    method="inline",
                    confidence=m.probability,
                )
            )
    return Folio(tuple(cells))


class Paragraph:
    def __init__(self, net, threshold):
        self.net = net.eval()
        if not 0 <= threshold <= 1:
            raise ValueError("invalid threshold")
        self.threshold = threshold

    @classmethod
    def load(cls, path, *, expected, threshold, device="cpu"):
        from safetensors.torch import load

        data = Path(path).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("wrong inline detector")
        model = Heat()
        model.load_state_dict(load(data))
        return cls(model.to(device), threshold)

    @torch.inference_mode()
    def candidates(self, image, *, floor=0.001):
        if not isinstance(image, Image.Image) or not size_ok(*image.size):
            raise ValueError("expected a bounded PIL image")
        if not (0 <= floor <= 1):
            raise ValueError("bad lower bound")
        work = ImageOps.exif_transpose(image).convert("RGBA")
        bg = Image.new("RGB", work.size, "white")
        bg.paste(work, mask=work.getchannel("A"))
        raw = np.asarray(bg.convert("L"))
        h, w = raw.shape
        a = raw
        if a.size > MAX_PIXELS:
            s = math.sqrt(MAX_PIXELS / a.size)
            a = cv2.resize(a, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        ny, nx = a.shape
        rim = 12
        back = np.pad(1.0 - a.astype("f") / 255, ((rim, rim + (-ny) % 4), (rim, rim + (-nx) % 4)))
        heat, rect = self.net(torch.from_numpy(back)[None, None].to(next(self.net.parameters()).device))
        peaks = (heat == F.max_pool2d(heat, 3, 1, 1)) & (heat.sigmoid() >= floor)
        y, x = peaks[0].nonzero(as_tuple=True)
        if not y.numel():
            return ()
        data = torch.cat(
            [heat[0, y, x].sigmoid()[:, None], x[:, None], y[:, None], rect[0, :, y, x].T], 1
        )
        rows = data.cpu().numpy()
        order = np.argsort(-rows[:, 0], kind="stable")
        hard = raw < 180
        out = []
        occupied = {}

        def slots(b):
            x, y, r, s = b
            for k in range(y // 64, (s - 1) // 64 + 1):
                for i in range(x // 64, (r - 1) // 64 + 1):
                    yield i, k

        for j in order[: MAX_PREDICTIONS * 4]:
            p, px, py, dx, dy, sx, sy = map(float, rows[j])
            cx = (px + 0.5 + dx) * STRIDE - rim
            cy = (py + 0.5 + dy) * STRIDE - rim
            if not (0 <= cx < nx and 0 <= cy < ny):
                continue
            rx = REFERENCE * 0.5 * math.exp(min(1, max(-3, sx)))
            ry = REFERENCE * 0.5 * math.exp(min(1, max(-3, sy)))
            box = adjust(
                ((cx - rx) * w / nx, (cy - ry) * h / ny, (cx + rx) * w / nx, (cy + ry) * h / ny), hard
            )
            if box is None or any(iou(m, box) > 0.35 for k in slots(box) for m in occupied.get(k, ())):
                continue
            for k in slots(box):
                occupied.setdefault(k, []).append(box)
            out.append(Mark(box, p))
            if len(out) == MAX_PREDICTIONS:
                break
        return tuple(out)

    def __call__(self, image):
        return extract(image, self.candidates(image, floor=self.threshold))
