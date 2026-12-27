"""Read the desired names and the location of their subject on one optical strip."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import fsum, isfinite
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from safetensors.torch import load as restore

from . import named_drawings as names, shape_names

BASE = names.BASE.parent / "point-and-read"
WIDTH, HEIGHT, STEP = 2048, 32, 8
TOLERANCE = 1e-10


@dataclass(frozen=True)
class Region:
    """Two coordinate frames for a line, in units of pixels at the outer edges."""

    x: int
    y: int
    w: int
    h: int
    start: int
    length: int

    def project(self, x, y):
        return (
            self.start + (x - self.x) * self.length / self.w,
            2 + (y - self.y) * 28 / self.h,
        )

    def inverse(self, u, v):
        return (
            self.x + (u - self.start) * self.w / self.length,
            self.y + (v - 2) * self.h / 28,
        )


@dataclass
class Strip:
    frame: Image.Image
    ink: np.ndarray
    lines: tuple[Region, ...]
    shear: float

    def target(self, x, y):
        """Teacher only. Forward map from the supplied full-resolution print."""
        v = y + (x - self.frame.width // 2) * self.shear + 32
        line = min(self.lines, key=lambda r: abs(v - r.y - r.h * 0.5))
        return line.project(x, v)

    def focus(self, u, v):
        if not isfinite(u) or not isfinite(v) or not 0 <= v < HEIGHT:
            return None
        for row in self.lines:
            if row.start <= u < row.start + row.length:
                return row.inverse(u, v)
        return None


def unroll(photo):
    """Find baselines by projection, keeping the inverse of each local resize."""
    if not isinstance(photo, Image.Image) or photo.width * photo.height > 32000000:
        raise ValueError("Use a short photographed question")
    gray = shape_names.grey(photo)
    if max(gray.size) > 3000:
        gray.thumbnail((3000, 3000), Image.Resampling.LANCZOS)
    y, x = np.nonzero(np.asarray(gray) < 139)
    dst = np.zeros((HEIGHT, WIDTH), np.uint8)
    if not len(x):
        return Strip(gray, dst, (), 0.0)
    stride = max(1, len(x) // 20000)
    mid = gray.width // 2
    dx = (x[::stride] - mid).astype(np.float32) / 256

    def cost(k):
        ys = y[::stride] + np.rint(dx * k).astype(np.int32)
        hist = np.bincount(ys - ys.min()).astype(np.float64)
        return hist @ hist

    shear = max(sorted(range(-6, 7), key=abs), key=cost) / 256.0
    frame = gray.transform(
        (gray.width, gray.height + 64),
        Image.Transform.AFFINE,
        (1, 0, 0, -shear, 1, mid * shear - 32),
        Image.Resampling.BILINEAR,
        fillcolor=255,
    )
    a = 255 - np.asarray(frame)
    ys = np.flatnonzero(a.max(axis=1) > 116)
    pieces = []
    for line in np.split(ys, np.flatnonzero(np.diff(ys) > 6) + 1):
        if len(line) < 3:
            continue
        top = max(0, int(line[0]) - 1)
        stop = min(a.shape[0], int(line[-1]) + 2)
        cols = np.flatnonzero(a[top:stop].max(0) > 116)
        if not len(cols):
            continue
        left = max(0, int(cols[0]) - 1)
        right = min(a.shape[1], int(cols[-1]) + 2)
        w = right - left
        h = stop - top
        pieces.append((left, top, w, h, 28 * w / max(h, 16)))
    if len(pieces) > 12:
        raise ValueError("Give the reader a question of at most twelve lines")
    factor = min(
        1, (WIDTH - 16 - 12 * len(pieces)) / max(sum(p[-1] for p in pieces), 1)
    )
    rows = []
    start = 8
    for x, y, w, h, size in pieces:
        length = max(1, int(size * factor))
        dst[2:30, start : start + length] = np.asarray(
            Image.fromarray(a[y : y + h, x : x + w]).resize(
                (length, 28), Image.Resampling.BILINEAR
            )
        )
        rows.append(Region(x, y, w, h, start, length))
        start += length + 12
    return Strip(frame, dst, tuple(rows), shear)


class Net(names.Net):
    """Share all visual and context layers. One attention head and two offsets."""

    def __init__(self):
        super().__init__()
        self.focus = nn.Conv1d(96, 3, 1)

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (HEIGHT, WIDTH):
            raise ValueError("Invalid visual input")
        t = self.context(self.vision(x[:, None].float() / 255).squeeze(2))
        labels = self.project(t).transpose(1, 2)
        return labels.float() @ self.code.T, self.focus(t).transpose(1, 2).float()


def centre(j):
    return j * STEP + STEP / 2


def certified(u, v):
    """Strict majority for every coupling of the two marginals."""
    if not 0 <= u <= 1 + TOLERANCE or not 0 <= v <= 1 + TOLERANCE:
        raise ValueError("Invalid marginal")
    return u + v > 1.5 + TOLERANCE


def read_point(strip, alphabet, x, y):
    pos = strip.focus(x, y)
    if pos is None:
        return None
    return asdict(alphabet.read(strip.frame, *pos))


def infer(strip, alphabet, keys, frames, logits, *, probes=4):
    if probes not in range(1, 5) or logits.shape != (WIDTH // STEP, 3):
        raise ValueError("Invalid point request")
    if not np.isfinite(logits).all() or frames.shape != (len(logits), len(keys) + 1):
        raise ValueError("Invalid network output")
    probs = names.paths(frames)
    best = max(probs, key=probs.get)
    v = probs[best]
    seq = names.Sequence(
        tuple(keys[k - 1] for k in best),
        v,
        max(0.0, 1 - fsum(probs.values())),
        v > 0.5 + TOLERANCE,
    )
    a = logits[:, 0].astype(np.float64)
    q = np.exp(a - a.max())
    q /= q.sum()
    records = []
    mass = {}
    chosen = None
    first = None
    for j in np.argsort(-q, kind="stable")[:probes]:
        x = centre(int(j)) + float(logits[j, 1]) * STEP
        y = 16 + float(logits[j, 2]) * STEP
        event = read_point(strip, alphabet, x, y)
        records.append(
            dict(frame=int(j), weight=float(q[j]), strip_x=x, strip_y=y, location=event)
        )
        if event is None or event["title"] is None:
            continue
        name = event["title"]
        u = mass[name] = mass.get(name, 0.0) + float(q[j])
        if certified(u, v):
            chosen = name
            if len(records) == 1:
                first = name
            break
    return seq, dict(
        points=records,
        mass=mass,
        title=chosen,
        first=first,
        lower=max(0.0, v + max(mass.values(), default=0.0) - 1),
        order=asdict(seq),
    )


class Reader:
    def __init__(self, net, keys):
        self.net = net.cpu().eval()
        self.keys = tuple(keys)
        if (
            len(set(keys)) != names.COUNT
            or tuple(sorted(keys)) != self.keys
            or any(len(k) != 64 or len(bytes.fromhex(k)) != 32 for k in keys)
        ):
            raise ValueError("Invalid visual caption set")

    @classmethod
    def load(cls, root=BASE, *, pin=None):
        folder = Path(root)
        raw = (folder / "reader.json").read_bytes()
        if pin and sha256(raw).hexdigest() != pin:
            raise ValueError("Unexpected visual reader")
        x = json.loads(raw)
        state = (folder / "reader.safetensors").read_bytes()
        if x["format"] != "point-1" or x["state"] != sha256(state).hexdigest():
            raise ValueError("Altered visual state")
        net = Net()
        net.load_state_dict(restore(state), strict=True)
        return cls(net, x["captions"])

    @torch.inference_mode()
    def read(self, photo, alphabet):
        strip = unroll(photo)
        frame, point = self.net(torch.from_numpy(strip.ink)[None])
        return infer(
            strip,
            alphabet,
            self.keys,
            frame[0].double().softmax(-1).numpy(),
            point[0].numpy(),
        )
