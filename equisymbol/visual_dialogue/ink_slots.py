"""Find non-type marks on horizontal lines, preserving the complete original image.

A perceived address is always a rectangle of the actual input. The coarse detector
can fail, and the contextual model gets no corrective hints about such failures.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from hashlib import sha256
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw
from safetensors.torch import load
import torch
from torch import nn
from radial.stream_folio import Glyph, Folio

DEFAULT = Path(__file__).resolve().parents[2] / "models/glyph-stream/ink-in-context"
HEIGHT = 40
LIMIT = 12


def runs(active):
    x = np.flatnonzero(np.diff(np.r_[0, np.asarray(active, np.int8), 0]))
    return [tuple(map(int, row)) for row in x.reshape(-1, 2)]


def grey(image):
    if (
        not isinstance(image, Image.Image)
        or image.width * image.height > 16_000_000
        or max(image.size) > 8192
    ):
        raise ValueError(
            "Supply an upright, single-column PIL image up to 16 MP and 8192 pixels per side"
        )
    g = image.convert("RGBA")
    page = Image.new("RGB", g.size, "white")
    page.paste(g, mask=g.getchannel("A"))
    return 255 - np.array(page.convert("L"))


def foreground(a):
    if int(np.count_nonzero(a)) * 2 <= a.size:
        return a
    # Keep the original crop for the output, even on off-white paper.
    if not int(a.max()) > int(a.min()):
        return np.zeros_like(a)
    cutoff, _ = cv2.threshold(a, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return np.where(a > cutoff, a, 0).astype(np.uint8)


@dataclass(frozen=True)
class Line:
    top: int
    bottom: int
    pixels: np.ndarray


def lines(ink):
    """Measure all cuts in the input coordinates. Merge small gaps between dots and stems."""
    out = []
    for left, r in runs(ink.any(1)):
        if out and left - out[-1][1] <= 3:
            out[-1] = (out[-1][0], r)
        else:
            out.append((left, r))
    for top, bottom in out:
        height = bottom - top
        if height < 3:
            continue
        image = ink[top:bottom]
        if height > HEIGHT:
            image = cv2.resize(
                image, (ink.shape[1], HEIGHT), interpolation=cv2.INTER_AREA
            )
        u = (HEIGHT - len(image)) // 2
        v = HEIGHT - u - len(image)
        yield Line(top, bottom, np.pad(image, ((u, v), (0, 0))))


def conv(a, b, stride=1):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1, stride=(stride, 1), bias=False),
        nn.BatchNorm2d(b),
        nn.SiLU(),
    )


class LineNet(nn.Module):
    """Return logits for coverage, a left edge and a right edge at each column."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv(2, 12, 2),
            conv(12, 20, 2),
            conv(20, 28),
            conv(28, 40, 2),
            conv(40, 48),
            conv(48, 56),
            nn.AdaptiveMaxPool2d((1, None)),
        )
        self.mix = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(56, 56, 5, padding=2 * d, dilation=d, bias=False),
                    nn.BatchNorm1d(56),
                    nn.SiLU(),
                )
                for d in (1, 2, 4, 8)
            ]
        )
        self.logits = nn.Conv1d(56, 3, 1)

    def forward(self, x):
        z = self.features(torch.stack((x.gt(0), x.gt(127)), 1).float()).squeeze(2)
        for layer in self.mix:
            z = z + layer(z)
        return self.logits(z)

    @classmethod
    def restore(cls, folder=DEFAULT, expected=None):
        bound = (Path(folder) / "detector.json").read_bytes()
        if expected and sha256(bound).hexdigest() != expected:
            raise ValueError("Unexpected drawing detector")
        receipt = json.loads(bound)
        raw = (Path(folder) / "lines.safetensors").read_bytes()
        if sha256(raw).hexdigest() != receipt["state"]:
            raise ValueError("Damaged drawing detector")
        obj = cls()
        obj.load_state_dict(load(raw), strict=True)
        return obj.eval().requires_grad_(False)


def segments(active, scores):
    """Jointly choose disjoint groups of consecutive strokes, with an empty option.

    The score of one group is the sum of its coverage logits and the log
    odds of starting and ending there. It can span internal white space.
    The best previous endpoint is carried as a single running maximum.
    """
    if scores.shape != (3, len(active)) or not np.isfinite(scores).all():
        raise ValueError("Three finite logits per column required")
    parts = runs(active)
    s = np.asarray(scores, dtype=np.float64)
    a, b = s[1:]
    pref = np.r_[0.0, np.cumsum(s[0])]
    best = np.zeros(len(parts) + 1)
    jump = []
    prev = -np.inf
    index = None
    for j, (left, r) in enumerate(parts):
        v = best[j] + a[left] - pref[left]
        if v > prev:
            prev, index = v, j
        whole = prev + b[r - 1] + pref[r]
        if whole > best[j]:
            jump.append(index)
            best[j + 1] = whole
        else:
            jump.append(None)
            best[j + 1] = best[j]
    j = len(parts)
    reverse = []
    while j:
        i = jump[j - 1]
        if i is None:
            j -= 1
            continue
        left, r = parts[i][0], parts[j - 1][1]
        reverse.append((left, r, float(best[j] - best[i])))
        j = i
    return reverse[::-1]


def tight(ink, left, top, right, bottom):
    y, x = np.nonzero(ink[top:bottom, left:right])
    if not len(x):
        raise ValueError("An empty interval is not a glyph")
    return (
        left + int(x.min()),
        top + int(y.min()),
        left + int(x.max()) + 1,
        top + int(y.max()) + 1,
    )


@dataclass(frozen=True)
class Slot:
    box: tuple[int, int, int, int]
    line: tuple[int, int]
    score: float


@torch.inference_mode()
def locate(net, image):
    a = foreground(grey(image))
    bands = list(lines(a))
    if not bands:
        return ()
    budget = max(1, 24576 // image.width)
    result = []
    device = next(net.parameters()).device
    for i in range(0, len(bands), budget):
        batch = bands[i : i + budget]
        x = torch.from_numpy(np.stack([g.pixels for g in batch])).to(device)
        out = net(x).cpu().numpy()
        for line, y in zip(batch, out, strict=True):
            u, v = line.top, line.bottom
            for left, r, mass in segments(a[u:v].any(0), y):
                box = tight(a, left, u, r, v)
                result.append(Slot(box, (u, v), mass / (r - left)))
    result.sort(key=lambda r: -r.score)
    return tuple(sorted(result[:LIMIT], key=lambda r: (r.line, r.box[0])))


def frame(image, slots):
    """Erase detected content. Derive replacement centers from the surviving print.

    Within one blank gap, adjacent erasures have equal shares. Given the
    residual print, line bands and number of marks in each gap, the result
    does not depend on the actual extent of a mark within its gap.
    """
    a = foreground(grey(image))
    out = image.convert("RGB")
    gaps = {}
    for s in slots:
        x, y, r, b = s.box
        u, v = s.line
        if not (0 <= x < r <= image.width and 0 <= u <= y < b <= v <= image.height):
            raise ValueError("Bad occurrence")
        a[y:b, x:r] = 0
        out.paste((255, 255, 255), (x, y, r, b))
    for j, s in enumerate(slots):
        x, y, r, b = s.box
        u, v = s.line
        active = np.flatnonzero(a[u:v].any(0))
        left = int(np.max(active[active < x], initial=-1)) + 1
        h = int(np.min(active[active >= r], initial=image.width))
        gaps.setdefault((u, v, left, h), []).append(j)
    draw = ImageDraw.Draw(out)
    centers = [None] * len(slots)
    for (u, v, left, h), ids in gaps.items():
        row = np.flatnonzero(a[u:v].any(1))
        mid = u + int((row[0] + row[-1]) // 2) if len(row) else (u + v) // 2
        for i, j in enumerate(ids):
            cx = left + ((2 * i + 1) * (h - left)) // (2 * len(ids))
            rad = min(8, (h - left) // (2 * len(ids)) - 1, mid - u, v - 1 - mid)
            if rad >= 1:
                draw.rectangle(
                    (cx - rad, mid - rad, cx + rad, mid + rad),
                    outline=(36, 36, 36),
                    width=min(2, rad),
                )
            else:
                draw.point((cx, mid), fill=(36, 36, 36))
            centers[j] = (cx, mid)
    return out, tuple(centers)


def glyphs(image, slots):
    """Return the unmodified foreground patches. All names remain unset."""
    return Folio(tuple(Glyph.from_image(image.crop(s.box)) for s in slots))
