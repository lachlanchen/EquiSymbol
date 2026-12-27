"""Copy an explicitly requested sequence of ink rectangles from a printed atlas.

The model gets a raster of the question. Its alphabet consists of the ink
digests of the caption apertures and a blank. No transcription is involved.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from itertools import groupby, permutations
from pathlib import Path
import json

import numpy as np
from PIL import Image
import torch
from torch import nn
from safetensors.torch import load as restore
from radial.stream_folio import Glyph
from .visual_order import labels

BASE = Path(__file__).resolve().parents[2] / "models/glyph-stream/named-drawings"
HEIGHT, WIDTH = 32, 1664
COUNT = 6


def strip(photo):
    """Order the visible baselines of a short printed request, then resample.

    For the mildly tilted case choose the shear that concentrates dark ink
    on the fewest scan lines. Resample the ink only if the selected angle is nonzero.
    """
    if not isinstance(photo, Image.Image) or photo.width * photo.height > (32 << 20):
        raise ValueError("Use a short printed question of at most 32 megapixels")
    photo = photo.convert("L")
    if max(photo.size) > 2400:
        photo.thumbnail((2400, 2400), Image.Resampling.LANCZOS)
    a = 255 - np.asarray(photo)
    out = np.zeros((HEIGHT, WIDTH), np.uint8)
    y, x = np.nonzero(a > 116)
    if not x.size:
        return out
    # Keep full-resolution stripes for regular typesetting. Align slanted
    # questions in the foreground frame to avoid fusing adjacent lines.
    center = photo.width // 2
    z = x.astype(np.float32) - center
    samples = max(1, x.size // 28000)

    def cost(k):
        v = y[::samples] + np.rint(z[::samples] * k / 256).astype(np.int32)
        cnt = np.bincount(v - v.min()).astype(np.float64)
        return float(cnt @ cnt)

    k = max([0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6], key=cost)
    if k:
        A = k / 256
        image = photo.transform(
            (photo.width, photo.height + 64),
            Image.Transform.AFFINE,
            (1, 0, 0, -A, 1, center * A - 32),
            Image.Resampling.BILINEAR,
            fillcolor=255,
        )
        a = 255 - np.asarray(image)
    ys = np.flatnonzero(a.max(1) > 116)
    if not len(ys):
        return out
    lines = []
    for rows in np.split(ys, np.where(np.diff(ys) > 6)[0] + 1):
        row = a[max(0, rows[0] - 1) : rows[-1] + 2]
        col = np.flatnonzero(row.max(0) > 116)
        if len(col) and len(rows) > 2:
            row = row[:, max(0, col[0] - 1) : col[-1] + 2]
            w = max(1, round(row.shape[1] * 28 / max(12, len(row))))
            lines.append((Image.fromarray(row), w))
    if not lines:
        return out
    if len(lines) > 12:
        raise ValueError("Keep named-form instructions to twelve lines")
    usable = WIDTH - 12 - 10 * len(lines)
    scale = min(1, usable / sum(w for _, w in lines))
    left = 6
    for row, w in lines:
        w = max(1, int(w * scale))
        out[2:30, left : left + w] = np.asarray(
            row.resize((w, 28), Image.Resampling.BILINEAR)
        )
        left += w + 10
    return out


def layer(i, j, shape, step):
    return nn.Sequential(
        nn.Conv2d(i, j, shape, stride=step, padding=1, bias=False),
        nn.BatchNorm2d(j),
        nn.SiLU(),
    )


class Context(nn.Module):
    def __init__(self, width, d):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=d, dilation=d, bias=False),
            nn.BatchNorm1d(width),
            nn.SiLU(),
            nn.Conv1d(width, width, 1, bias=False),
            nn.BatchNorm1d(width),
        )

    def forward(self, x):
        return torch.nn.functional.silu(x + self.f(x))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision = nn.Sequential(
            layer(1, 20, 3, 2),
            layer(20, 32, 3, 2),
            layer(32, 48, 3, (2, 1)),
            layer(48, 64, 3, 2),
            nn.Conv2d(64, 96, (2, 1), bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(),
        )
        self.context = nn.Sequential(*(Context(96, d) for d in (1, 2, 4, 2, 1)))
        self.project = nn.Conv1d(96, COUNT + 1, 1)
        self.register_buffer(
            "code",
            (torch.eye(COUNT + 1) - 1 / (COUNT + 1)) * ((COUNT + 1) / COUNT) ** 0.5,
        )

    def forward(self, x):
        if x.ndim != 3 or tuple(x.shape[1:]) != (HEIGHT, WIDTH):
            raise ValueError("Invalid optical strip")
        z = self.vision(x[:, None].float() / 255)
        t = self.project(self.context(z.squeeze(2))).transpose(1, 2)
        return t.float() @ self.code.T


def paths(prob, limit=3):
    """CTC path mass for all nonrepeating sequences up to the given length.

    Recurrence in float64. Never divide by mass retained by the constraint.
    p0 is mass whose last frame is blank. p1 ends on the last identity.
    """
    p = np.asarray(prob, dtype=np.float64)
    if (
        p.ndim != 2
        or not 2 <= p.shape[1] <= COUNT + 1
        or not 0 <= limit <= 3
        or not np.isfinite(p).all()
        or p.min(initial=0) < 0
        or not np.allclose(p.sum(1), 1, atol=1e-10, rtol=1e-10)
    ):
        raise ValueError("Invalid frame probabilities")
    items = [()] + [
        s for n in range(1, limit + 1) for s in permutations(range(1, p.shape[1]), n)
    ]
    pos = {s: i for i, s in enumerate(items)}
    last = np.array([s[-1] for s in items[1:]], dtype=int)
    prior = np.array([pos[s[:-1]] for s in items[1:]], dtype=int)
    pb = np.zeros(len(items))
    pn = np.zeros_like(pb)
    pb[0] = 1
    for row in p:
        total = pb + pn
        pn[1:] = (pn[1:] + total[prior]) * row[last]
        pb = row[0] * total
    return dict(zip(items, (pb + pn).tolist()))


def greedy(prob):
    return tuple(k for k, _ in groupby(map(int, np.argmax(prob, axis=1))) if k)


def key(caption):
    return sha256(caption.tobytes()).hexdigest()


@dataclass(frozen=True)
class Sequence:
    captions: tuple
    mass: float
    left_out: float
    confident: bool

    def bind(self, page, boxes):
        """Use only the visible caption and payload rectangles, counted from one."""
        if not self.confident:
            return "uncertain", ()
        if not self.captions:
            return "empty", ()
        if len(self.captions) > 3 or len(set(self.captions)) != len(self.captions):
            return "repeated_or_long", ()
        words = [key(x) for x in labels(page, boxes)]
        if any(words.count(k) != 1 for k in self.captions):
            return "unavailable", ()
        return "complete", tuple(words.index(k) + 1 for k in self.captions)

    def read(self, page, boxes):
        status, order = self.bind(page, boxes)
        return (
            status,
            order,
            tuple(Glyph.from_image(page.crop(boxes[i - 1])) for i in order),
        )


class Reader:
    def __init__(self, net, identities):
        self.ids = tuple(identities)
        if (
            len(self.ids) != COUNT
            or sorted(set(self.ids)) != list(self.ids)
            or any(len(i) != 64 or bytes.fromhex(i).hex() != i for i in self.ids)
        ):
            raise ValueError("Invalid visual alphabet")
        self.net = net.cpu().eval()

    @classmethod
    def load(cls, root=BASE, *, pin=None):
        root = Path(root)
        raw = (root / "reader.json").read_bytes()
        if pin and sha256(raw).hexdigest() != pin:
            raise ValueError("Wrong reader")
        meta = json.loads(raw)
        state = (root / "reader.safetensors").read_bytes()
        if meta["format"] != 1 or sha256(state).hexdigest() != meta["state"]:
            raise ValueError("Changed visual parameters")
        net = Net()
        net.load_state_dict(restore(state), strict=True)
        return cls(net, meta["captions"])

    @torch.inference_mode()
    def recognize(self, photo):
        x = torch.from_numpy(strip(photo))
        p = self.net(x[None])[0].double().softmax(-1).numpy()
        mass = paths(p)
        winner = max(mass, key=mass.get)
        g = greedy(p)
        omitted = 1 - sum(mass.values())
        if omitted < -1e-10:
            raise ArithmeticError("Alignment weights exceed one")

        def result(s, ok):
            return Sequence(
                tuple(self.ids[i - 1] for i in s),
                mass.get(s, 0.0),
                max(0.0, omitted),
                ok,
            )

        return result(winner, mass[winner] > 0.5 + 1e-10), result(g, True)
