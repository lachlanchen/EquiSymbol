"""Predict visible regions of a ruled entry from a picture of a question.

The only outputs here are a view of the original and its source coordinates.
This module has no access to a book index, a tokenizer or an answer decoder.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from .fovea import stage, Block
from .spot_ink import sample


class Glance(nn.Module):
    """One visual query, any number of visual keys. No class-specific outputs."""

    def __init__(self):
        super().__init__()
        self.words = nn.Sequential(
            stage(1, 24, 2),
            Block(24),
            stage(24, 48, 2),
            Block(48),
            stage(48, 96, 2),
            Block(96),
            stage(96, 128, (2, 1)),
            Block(128),
            stage(128, 128, (1, 2)),
            Block(128),
            nn.Conv2d(128, 192, 1),
        )
        self.predict = nn.Sequential(
            nn.LayerNorm(384), nn.Linear(384, 192), nn.SiLU(), nn.Linear(192, 96)
        )
        self.title = nn.Sequential(
            stage(1, 16, 2),
            Block(16),
            stage(16, 32, 2),
            Block(32),
            stage(32, 48, 2),
            Block(48),
            nn.AdaptiveAvgPool2d((1, 6)),
            nn.Flatten(),
            nn.Linear(288, 128),
            nn.SiLU(),
            nn.Linear(128, 96),
        )

    def forward(self, request, headings):
        z = self.words(request).float()
        q = self.predict(torch.cat([z.amax((-2, -1)), z.mean((-2, -1))], 1))
        k = self.title(headings)
        return 16 * (F.normalize(q.float()) @ F.normalize(k.float()).T - 0.25)


@dataclass(frozen=True)
class Rules:
    top: int
    bands: tuple[tuple[int, int], ...]

    def labels(self, page):
        """Retain complete heading regions, independent of the number of printed lines."""
        cells = []
        for y, bottom in self.bands:
            crop = 255 - np.asarray(page.crop((72, y, 456, bottom - 1)).convert("L"))
            rows = np.flatnonzero(crop.max(1) > 0)
            if not len(rows):
                raise ValueError("Empty heading")
            bare = Image.fromarray(crop[rows[0] : rows[-1] + 1])
            bare.thumbnail((192, 32), Image.Resampling.LANCZOS)
            cell = Image.new("L", (192, 32))
            cell.paste(bare, (0, (32 - bare.height) // 2))
            cells.append(np.asarray(cell))
        return np.stack(cells)

    def keep(self, page, indices):
        """Zero-based row addresses. Reassemble original pixel strips with their rules."""
        if (
            not indices
            or tuple(indices) != tuple(sorted(set(indices)))
            or indices[0] < 0
            or indices[-1] >= len(self.bands)
        ):
            raise ValueError("Expected increasing physical row addresses")
        bands = [
            (0, self.top),
            *(self.bands[j] for j in indices),
            (self.bands[-1][-1], page.height),
        ]
        result = Image.new(page.mode, (page.width, sum(b - a for a, b in bands)))
        offset = 0
        for y, end in bands:
            result.paste(page.crop((0, y, page.width, end)), (0, offset))
            offset += end - y
        return result


def detect(page):
    """Read the horizontal rules of the book compositor, without using its boxes."""
    if (
        not isinstance(page, Image.Image)
        or page.width != 1192
        or not 128 <= page.height <= 4096
    ):
        return None
    centre = np.asarray(page.convert("L"))[:, 12:1181]
    black = np.flatnonzero((centre == 0).all(1))
    ends = np.flatnonzero((centre == 204).all(1)) + 1
    if (
        len(black) != 2
        or black[0] + 1 != black[1]
        or black[0] < 32
        or not 1 <= len(ends) <= 9
        or ends[-1] != page.height - 8
    ):
        return None
    first = int(black[1] + 1)
    stops = [first, *map(int, ends)]
    rows = tuple(zip(stops, stops[1:]))
    return Rules(first, rows) if min(b - a for a, b in rows) >= 72 else None


@dataclass(frozen=True)
class Focused:
    view: Image.Image
    scores: tuple[float, ...]
    indices: tuple[int, ...]
    boxes: tuple[tuple[int, int, int, int], ...]
    status: str

    def record(self):
        return dict(
            status=self.status,
            scores=self.scores,
            indices=self.indices,
            boxes=self.boxes,
        )


def select(page, rules, scores, *, displace=0):
    if len(scores) != len(rules.bands) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite logit per visible heading")
    kept = tuple(
        sorted((i + displace) % len(scores) for i, x in enumerate(scores) if x > 0)
    )
    status = "focused"
    if not kept:
        kept = tuple(range(len(scores)))
        status = "empty"
    elif len(kept) == len(scores):
        status = "all"
    view = rules.keep(page, kept)
    boxes = tuple((0, rules.bands[i][0], page.width, rules.bands[i][1]) for i in kept)
    return Focused(view, tuple(scores), kept, boxes, status)


class Reader:
    def __init__(self, network):
        self.net = network.eval()

    @classmethod
    def load(cls, path, digest, device="cpu"):
        from safetensors.torch import load

        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Check the visual attention weights")
        n = Glance()
        n.load_state_dict(load(raw))
        return cls(n.to(device))

    @torch.inference_mode()
    def look(self, question, page):
        fail = Focused(page, (), (), (), "unrecognized")
        rules = detect(page)
        if rules is None:
            return fail
        try:
            q = sample(question)
            k = rules.labels(page)
        except ValueError:
            return fail
        dev = next(self.net.parameters()).device
        h, w = q.shape
        padded = np.zeros(
            (((h + 31) // 32) * 32, ((w + 63) // 64) * 64), dtype=np.uint8
        )
        padded[:h, :w] = q
        a, b = (
            torch.as_tensor(x, device=dev).unsqueeze(1).float() / 255
            for x in (padded[None], k)
        )
        return select(page, rules, self.net(a, b)[0].tolist())
