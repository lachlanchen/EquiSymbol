"""Learn a reading at a visual line boundary without changing a physical glyph.

The camera gives optional spellings, positions and row identities. Keep that stream
as the witness. The model can reallocate only layout cells, never image cells.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import unicodedata

import torch
from torch import nn

LABELS = ("\n", " ", "")
POLICIES = ("camera", "space", "join", "learned")
HOME = Path("models/glyph-stream/flow")
WIDTH = 64
CATEGORIES = 11
FEATURES = 21 + 6 * CATEGORIES
UNKNOWN = "\ufffc"


@dataclass(frozen=True)
class Line:
    raw: str
    box: tuple[float, float, float, float]


@lru_cache(maxsize=16384)
def shape(c):
    """Only coarse typographic classes reach the boundary network."""
    if c == UNKNOWN:
        return 0
    t = unicodedata.category(c)
    if c.isspace():
        return 1
    if t.startswith("P"):
        return 2 if unicodedata.east_asian_width(c) in ("W", "F") else 3
    if t.startswith("N"):
        return 4
    if unicodedata.east_asian_width(c) in ("W", "F"):
        return 5
    if t == "Lu":
        return 6
    if t == "Ll":
        return 7
    if t.startswith("L"):
        return 8
    if t.startswith("S"):
        return 9
    return 10


def summary(s):
    n = max(1, len(s))
    return (sum(c.isspace() for c in s) / n, sum(shape(c) in (2, 5) for c in s) / n)


EYE = tuple(tuple(int(i == j) for j in range(CATEGORIES)) for i in range(CATEGORIES))


def vectors(rows):
    """Use relative geometry so page resolution is absent from the decision."""
    if len(rows) < 2:
        return []
    left = min(r.box[0] for r in rows)
    end = max(r.box[2] for r in rows)
    summaries = [summary(r.raw) for r in rows]
    sizes = [max(1, r.box[3] - r.box[1]) for r in rows]
    unit = sorted(sizes)[len(sizes) // 2]
    width = max(end - left, 1)
    features = []
    for j, (a, b) in enumerate(zip(rows, rows[1:])):
        x, t, y, u = a.box
        p, r, q, s = b.box
        h = max(1, (u - t + s - r) / 2)
        before = a.raw
        z = b.raw
        first = z.partition(" ")[0]
        g = (end - y) / h
        word = len(first) * (q - p) / max(1, len(z)) / h
        fields = [
            (y - x) / width,
            (q - p) / width,
            (end - y) / width,
            (p - left) / width,
            min(g, 5),
            min((p - left) / h, 4),
            max(-3, min(3, (x - p) / h)),
            max(-3, min(3, (r - u) / h)),
            (u - t) / h,
            (s - r) / h,
            h / unit,
            min(len(before) / 40, 3),
            min(len(z) / 40, 3),
            min(word, 6),
            min(6, max(-6, g - word)),
            *summaries[j],
            *summaries[j + 1],
            *summary(before[-12:] + z[:12]),
        ]
        for v in (before[::-1], z):
            for k in range(3):
                fields.extend(EYE[shape(v[k])] if k < len(v) else EYE[0])
        assert len(fields) == FEATURES
        features.append(fields)
    return features


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(FEATURES, WIDTH),
            nn.SiLU(),
            nn.Linear(WIDTH, 32),
            nn.SiLU(),
            nn.Linear(32, len(LABELS)),
        )

    def forward(self, x):
        return self.net(x.float())

    @classmethod
    def load(cls, pin, path=HOME):
        from safetensors.torch import load

        buf = (Path(path) / "boundary.safetensors").read_bytes()
        if not pin or sha256(buf).hexdigest() != pin:
            raise ValueError("Boundary model does not match the selected weights")
        model = cls()
        model.load_state_dict(load(buf), strict=True)
        return model.eval().requires_grad_(False)


@dataclass(frozen=True)
class Break:
    at: int
    choice: int
    distribution: tuple[float, ...]


@dataclass(frozen=True)
class Surface:
    value: str
    # Every output position refers to an address in the original stream.
    positions: tuple[int, ...]
    excluded: tuple[int, ...]

    def interval(self, start, end):
        if not 0 <= start < end <= len(self.value):
            raise ValueError("Outside the visible reading")
        return self.positions[start], self.positions[end - 1] + 1


@dataclass(frozen=True)
class Plan:
    source: str
    breaks: tuple[Break, ...]

    def apply(self, method="learned", *, values=None):
        text = self.source if values is None else values
        if len(text) != len(self.source) or not isinstance(text, str) or method not in POLICIES:
            raise ValueError("Provide one character per original address and a supported policy")
        if method == "camera":
            return Surface(text, tuple(range(len(text))), ())
        parts = list(text)
        last = -1
        for b in self.breaks:
            if (
                not last < b.at < len(text)
                or self.source[b.at] != "\n"
                or not 0 <= b.choice < len(LABELS)
            ):
                raise ValueError("A prediction cannot overwrite an ordinary cell")
            last = b.at
            parts[b.at] = LABELS[b.choice] if method == "learned" else (" " if method == "space" else "")
        keep = tuple(i for i, t in enumerate(parts) if t)
        drop = tuple(i for i, t in enumerate(parts) if not t)
        return Surface("".join(parts), keep, drop)


def extract(raw, fields):
    """Convert a camera receipt to one row per contiguous line. No substring realignment."""
    if len(raw) != len(fields):
        raise ValueError("Geometry does not match the letters")
    marks = [
        i for i, (c, v) in enumerate(zip(raw, fields)) if c == "\n" and v[1] == "layout" and v[0] is None
    ]
    if not marks:
        return (), []
    left = 0
    rows = []
    for end in [*marks, len(raw)]:
        boxes = [u[0] for u in fields[left:end] if u[0] is not None]
        if not boxes:
            return (), []
        x, y, w, h = zip(*boxes)
        rows.append(Line(raw[left:end], (min(x), min(y), max(w), max(h))))
        left = end + 1
    return tuple(marks), vectors(rows)


@torch.inference_mode()
def read(model, raw, fields):
    cuts, observation = extract(raw, fields)
    if not cuts:
        return Plan(raw, ())
    if model.training:
        raise ValueError("Use frozen parameters")
    scores = model(
        torch.as_tensor(observation, device=next(model.parameters()).device, dtype=torch.float32)
    )
    if not torch.isfinite(scores).all():
        raise ValueError("Invalid break scores")
    p = scores.softmax(1).cpu().tolist()
    return Plan(
        raw,
        tuple(
            Break(j, k, tuple(values))
            for j, k, values in zip(cuts, scores.argmax(1).tolist(), p, strict=True)
        ),
    )


def captured(model, original, *, readings=None):
    """Take visual cells as they are. Preserve the provisional text as a separate view."""
    parts = []
    fields = []
    for g in original.cells:
        c = g.text if g.text is not None else g.suggested
        parts.append(c if c is not None else UNKNOWN)
        fields.append((g.box, g.method, g.line))
    raw = "".join(parts)
    planned = read(model, raw, fields)
    return planned, planned.apply(values=readings)
