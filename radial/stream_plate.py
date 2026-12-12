"""From a scan to a sequence of visual items, independently of a reading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import math

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load as load_st

from .stream_folio import Folio, Glyph, size_ok

ROLES = ("column", "strip", "head", "box")
STEP = 4
BASE = 32.0
SIDE = 864
LIMIT = 512


def conv(inc, out, stride=1, k=3):
    return nn.Sequential(
        nn.Conv2d(inc, out, k, stride, padding=k // 2, bias=False),
        nn.BatchNorm2d(out),
        nn.SiLU(inplace=True),
    )


class Specimens(nn.Module):
    """A resolution pyramid. Each centre sees both strokes and local layout."""

    def __init__(self):
        super().__init__()
        self.fine = nn.Sequential(conv(1, 12, 2), conv(12, 24, 2), conv(24, 24))
        self.mid = nn.Sequential(conv(24, 32, 2), conv(32, 32), conv(32, 32))
        self.wide = nn.Sequential(conv(32, 48, 2), conv(48, 48), conv(48, 48))
        self.fuse = nn.Sequential(conv(32 + 48, 32), conv(32, 24, k=1))
        self.head = nn.Sequential(conv(24 + 24, 40), conv(40, 32), nn.Conv2d(32, 5 + len(ROLES), 1))
        with torch.no_grad():
            self.head[-1].bias.zero_()
            self.head[-1].bias[0] = -3.0

    def forward(self, ink):
        low = self.fine(ink)
        middle = self.mid(low)
        high = self.wide(middle)
        fused = self.fuse(torch.cat([middle, F.interpolate(high, size=middle.shape[2:])], 1))
        return self.head(torch.cat([low, F.interpolate(fused, size=low.shape[2:])], 1))


def plane(picture):
    if not isinstance(picture, Image.Image) or not size_ok(*picture.size):
        raise ValueError("Expected bounded original scan")
    w, h = picture.size
    factor = SIDE / max(w, h)
    u, v = max(1, round(w * factor)), max(1, round(h * factor))
    if "A" in picture.getbands() or "transparency" in picture.info:
        target = Image.new("RGB", picture.size, "white")
        rgba = picture.convert("RGBA")
        target.paste(rgba, mask=rgba.getchannel("A"))
        picture = target
    scan = np.asarray(picture.convert("L"))
    raster = cv2.resize(scan, (u, v), interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR)
    x = np.zeros(((v + 15) // 16 * 16, (u + 15) // 16 * 16), dtype=np.float32)
    x[:v, :u] = (255 - raster) * (1.0 / 255.0)
    return x, (u / w, v / h)


@dataclass(frozen=True)
class Candidate:
    p: float
    role: str
    rect: tuple[float, float, float, float]

    def box(self, w, h, pad):
        a, b, c, d = self.rect
        dx = (c - a) * pad
        dy = (d - b) * pad
        x = min(w - 1, max(0, math.floor(a - dx)))
        y = min(h - 1, max(0, math.floor(b - dy)))
        return x, y, min(w, max(x + 1, math.ceil(c + dx))), min(h, max(y + 1, math.ceil(d + dy)))


@dataclass(frozen=True)
class Item:
    p: float
    role: str
    box: tuple[int, int, int, int]


def overlap(a, b):
    x, y, u, v = a
    l0, t, r, h = b
    inter = max(0, min(r, u) - max(x, l0)) * max(0, min(h, v) - max(y, t))
    return inter / max(1e-12, (u - x) * (v - y) + (r - l0) * (h - t) - inter)


def unpack(pred, scale, size, minimum=0.15):
    """Find local maxima on the raw centre map then suppress overlaps."""
    w, h = size
    sx, sy = scale
    if pred.ndim != 3 or pred.shape[0] != 5 + len(ROLES) or not np.isfinite(pred).all():
        raise ValueError("Bad model output")
    z = pred[0]
    loc = (z == cv2.dilate(z, np.ones((5, 5), "u1"))) & (z >= math.log(minimum / (1 - minimum)))
    y, x = np.where(loc)
    if not len(x):
        return ()
    result = []
    for j in np.argsort(-z[y, x], kind="stable")[:1024]:
        iy, ix = int(y[j]), int(x[j])
        v = pred[:, iy, ix]
        cx = ((ix + 0.5) * STEP + 8 * float(v[1])) / sx
        cy = ((iy + 0.5) * STEP + 8 * float(v[2])) / sy
        if not (0 <= cx < w and 0 <= cy < h):
            continue
        dx, dy = BASE * np.exp(np.clip(v[3:5].astype("f8"), -3.2, 1.75)) / np.array([sx, sy]) / 2
        rect = tuple(map(float, (cx - dx, cy - dy, cx + dx, cy + dy)))
        if any(overlap(other.rect, rect) > 0.38 for other in result):
            continue
        p = 1.0 / (1.0 + math.exp(-float(v[0])))
        result.append(Candidate(p, ROLES[int(np.argmax(v[5:]))], rect))
        if len(result) == LIMIT:
            break
    return tuple(result)


def sort_items(rows):
    """Use visual reading order. Vertical specimens remain in top-down order."""
    if not rows:
        return ()
    if sum(r.role in ("head", "box") for r in rows) * 2 > len(rows):
        # Locate a page gutter via a broad blank interval in the proposals.
        x = np.array([(r.box[0] + r.box[2]) / 2 for r in rows])
        widths = [r.box[2] - r.box[0] for r in rows]
        seq = np.sort(x)
        if len(seq) >= 4:
            d = np.diff(seq)
            j = int(np.argmax(d))
            if d[j] > 1.72 * np.median(widths) and d[j] > 0.19 * (seq[-1] - seq[0]):
                cut = (seq[j] + seq[j + 1]) / 2
                return _rows([r for r, v in zip(rows, x) if v < cut]) + _rows(
                    [r for r, v in zip(rows, x) if v >= cut]
                )
    return _rows(rows)


def _rows(items):
    seq = sorted(items, key=lambda r: sum(r.box[1::2]))
    ordered = []
    start = 0
    for j, r in enumerate(seq):
        lo = seq[start].box
        if sum(r.box[1::2]) - lo[1] - lo[3] > 1.18 * (lo[3] - lo[1]):
            ordered.extend(sorted(seq[start:j], key=lambda t: t.box[0]))
            start = j
    ordered.extend(sorted(seq[start:], key=lambda t: t.box[0]))
    return tuple(ordered)


def select(raw, size, threshold, padding):
    return sort_items([Item(r.p, r.role, r.box(*size, padding)) for r in raw if r.p >= threshold])


def capture(image, items):
    """Keep the entire rectangle in original, uncompressed RGBA including alpha."""
    if not isinstance(image, Image.Image) or not size_ok(*image.size):
        raise ValueError("Invalid page")
    w, h = image.size
    cells = []
    total = 0
    for i, t in enumerate(items):
        a, b, c, d = t.box
        if t.role not in ROLES or not (0 <= a < c <= w and 0 <= b < d <= h):
            raise ValueError("Invalid plate")
        total += (c - a) * (d - b)
        if total > 64_000_000 or i >= LIMIT:
            raise ValueError("Split a dense page")
        cells.append(
            Glyph.from_image(
                image.crop(t.box), box=t.box, confidence=t.p, method="drawing-" + t.role, line=i
            )
        )
    return Folio(tuple(cells))


class PageReader:
    def __init__(self, net, threshold, pad, device="cpu"):
        if not 0.15 <= threshold < 1 or not 0 <= pad <= 0.5:
            raise ValueError("Unsupported operating point")
        self.device = torch.device(device)
        self.net = net.eval().to(self.device, memory_format=torch.channels_last)
        self.threshold = threshold
        self.pad = pad

    @torch.inference_mode()
    def proposals(self, image):
        x, scale = plane(image)
        pred = self.net(torch.from_numpy(x)[None, None].to(self.device))[0].float().cpu().numpy()
        return unpack(pred, scale, image.size)

    def read(self, image):
        return select(self.proposals(image), image.size, self.threshold, self.pad)

    def __call__(self, image):
        return capture(image, self.read(image))

    @classmethod
    def load(cls, path, sha256, *, device="cpu"):
        path = Path(path)
        card = path.read_bytes()
        if not sha256 or hashlib.sha256(card).hexdigest() != sha256:
            raise ValueError("Missing or modified page reader record")
        entry = json.loads(card)
        raw = (path.parent / "reader.safetensors").read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry["weight"]:
            raise ValueError("Changed page reader weights")
        state = Specimens()
        state.load_state_dict(load_st(raw), strict=True)
        return cls(state, entry["threshold"], entry["pad"], device)
