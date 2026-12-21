"""A compact reader of the writer's paper. No vocabulary or grammar at inference."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
from hashlib import sha256
import math
import numpy as np
from safetensors.torch import load
import torch
from torch import nn

from radial.stream_folio import Folio, Glyph

SIDE = 12
AREA = SIDE * SIDE
EXTRA = 7
CHANNELS = AREA + EXTRA
DEFAULT = Path(__file__).resolve().parents[1] / "models/glyph-stream/visible-answer"


def _shape(width, height, rgba):
    mark = Glyph(width, height, rgba)
    if max(width, height) > 4096 or width * height > 1_048_576:
        raise ValueError("Downsample a large picture before using it as a letter")
    y = np.asarray(mark.visual(SIDE).convert("L"), dtype=np.float32)
    return 1.0 - y.ravel() / 255.0


def samples(line: Folio):
    """Position, length and a 12-pixel view. No character identities."""
    if not isinstance(line, Folio) or not 1 <= len(line) <= 8192:
        raise ValueError("Give a nonempty strip of at most 8192 marks")
    n = len(line)
    a = np.empty((n, CHANNELS), np.float32)
    seen = {}
    for j, v in enumerate(line.cells):
        key = v.width, v.height, v.rgba
        if key not in seen:
            seen[key] = _shape(*key)
        a[j, :AREA] = seen[key]
    left = np.arange(n, dtype=np.float32)
    right = left[::-1]
    a[:, AREA:] = np.column_stack(
        (
            left / max(n - 1, 1),
            left == 0,
            right == 0,
            1 / (left + 1),
            1 / (right + 1),
            np.log1p(right) / 6,
            np.full(n, math.log(n) / 6),
        )
    )
    return torch.from_numpy(a)


class Edge(nn.Module):
    def __init__(self, dilation, width):
        super().__init__()
        self.conv = nn.Conv1d(width, width, 5, padding=2 * dilation, dilation=dilation)
        self.norm = nn.LayerNorm(width)

    def forward(self, x, keep):
        v = self.conv((x * keep).transpose(1, 2)).transpose(1, 2)
        return self.norm(x + nn.functional.silu(v))


class Reader(nn.Module):
    def __init__(self, *, position_only=False):
        super().__init__()
        width = 32
        self.position_only = position_only
        self.eye = nn.Sequential(
            nn.Linear(CHANNELS, width), nn.LayerNorm(width), nn.SiLU()
        )
        self.blocks = nn.ModuleList(Edge(d, width) for d in (1, 2, 4, 8))
        self.read = nn.Linear(width, 2)

    def forward(self, rows, mask):
        if self.position_only:
            rows = torch.cat(
                (torch.zeros_like(rows[..., :AREA]), rows[..., AREA:]), dim=-1
            )
        x = self.eye(rows)
        for block in self.blocks:
            x = block(x, mask.unsqueeze(-1))
        return self.read(x)

    @classmethod
    def load(cls, folder=DEFAULT, *, position_only=False, expected=None):
        base = Path(folder)
        receipt = (base / "fit.json").read_bytes()
        if expected and sha256(receipt).hexdigest() != expected:
            raise ValueError("Unexpected visible answer model")
        meta = json.loads(receipt)
        f = "position.safetensors" if position_only else "visual.safetensors"
        raw = (base / f).read_bytes()
        if sha256(raw).hexdigest() != meta["files"][f]:
            raise ValueError("Damaged visible answer weights")
        obj = cls(position_only=position_only)
        obj.load_state_dict(load(raw), strict=True)
        return obj.requires_grad_(False).eval()

    @torch.inference_mode()
    def select(self, ink: Folio):
        x = samples(ink)
        keep = torch.ones(1, len(ink), dtype=torch.bool)
        scores = self(x.unsqueeze(0), keep)
        return excerpt(ink, scores[0])


def log_mass(scores, mask):
    """Log sum over all nonempty intervals. Only right padding is allowed."""
    start, end = scores.unbind(-1)
    upto = torch.logcumsumexp(start, dim=1) + end
    return torch.logsumexp(upto.masked_fill(~mask, -torch.inf), dim=1)


def nll(scores, mask, accepted):
    """Mean negative log probability of any labelled occurrence per reply."""
    den = log_mass(scores, mask)
    owner, left, right = accepted.T
    mass = scores[owner, left, 0] + scores[owner, right - 1, 1]
    # Subtract detached maxima before summing exponentials by case.
    shift = torch.full_like(den, -torch.inf)
    shift.scatter_reduce_(0, owner, mass.detach(), reduce="amax", include_self=False)
    z = torch.zeros_like(den).scatter_add(0, owner, (mass - shift[owner]).exp())
    return (den - shift - z.log()).mean()


@dataclass(frozen=True)
class Selection:
    start: int
    stop: int
    mass: float
    glyphs: Folio


def excerpt(line, scores):
    """Joint mode of the two endpoints with start strictly before stop."""
    if (
        scores.shape != (len(line), 2)
        or not len(line)
        or not torch.isfinite(scores).all()
    ):
        raise ValueError("One finite score per endpoint and position is required")
    x = scores.detach().cpu().double()
    s, t = x.numpy().T
    # Prefix max, then first argmax on ties. Stops are exclusive.
    end = int(np.argmax(np.maximum.accumulate(s) + t))
    start = int(np.argmax(s[: end + 1]))
    norm = log_mass(x[None], torch.ones(1, len(line), dtype=torch.bool))
    prob = math.exp(min(0.0, float(s[start] + t[end]) - norm.item()))
    return Selection(
        start, end + 1, prob, Folio(line.cells[start : end + 1]).strip_labels()
    )
