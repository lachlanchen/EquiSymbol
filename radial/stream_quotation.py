"""Learn a distribution over single-line visual quotations.

A question and a printed page cross this boundary as two Folios. Only the
raster of a line break is special. An unencodable shape is a valid part of
a question, comparison or answer.
"""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .stream_folio import Folio, Glyph
from .stream_spot import D, Local, ink

PAGE = 2048
QUESTION = 256
MAXIMUM = 32
MODES = ("blind", "match")


def overlap(page, question):
    """Longest substring beginning and ending here, capped at MAXIMUM."""
    # page and question share an injective indexing of the original pixels.
    table = np.equal.outer(page, question)
    if table.ndim != 2 or min(table.shape) == 0:
        raise ValueError("Two nonempty sequences required")
    runs = table.copy()
    y = np.zeros((len(page), 2), np.int64)
    for size in range(1, min(*table.shape, MAXIMUM) + 1):
        if size > 1:
            runs = runs[:-1, :-1] & table[size - 1 :, size - 1 :]
        active = runs.any(1)
        if not active.any():
            break
        y[: len(active), 0][active] = size
        y[size - 1 :, 1][active] = size
    return y


def layout(addresses, cut):
    """Left and right physical extents. Both are zero at a line break."""
    i = np.arange(len(addresses))
    skip = addresses == cut
    past = i - np.maximum.accumulate(np.where(skip, i, -1))
    future = np.minimum.accumulate(np.where(skip, i, len(i))[::-1])[::-1] - i
    return np.stack([past, future], axis=1)


def link(q: Folio, p: Folio, line: Glyph, mode):
    if (
        not isinstance(q, Folio)
        or not isinstance(p, Folio)
        or not (1 <= len(q) <= QUESTION and 1 <= len(p) <= PAGE)
    ):
        raise ValueError("Use a question of 1–256 cells and a page of 1–2048 cells")
    if mode not in MODES:
        raise ValueError("Unknown reader")
    palette = {}
    shapes = []

    def bind(g):
        key = (g.width, g.height, g.rgba)
        if key not in palette:
            palette[key] = len(shapes)
            shapes.append(g)
        return palette[key]

    cut = bind(line)
    a = np.fromiter((bind(g) for g in q.cells), dtype=np.int64)
    b = np.fromiter((bind(g) for g in p.cells), dtype=np.int64)
    bounds = layout(b, cut)
    if not bounds.any():
        raise ValueError("No cells on this page")
    matches = overlap(b, a) if mode == "match" else np.zeros_like(bounds)
    ink_view = np.stack([ink(g) for g in shapes])
    return ink_view[a], ink_view[b], bounds, matches


class Cross(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(D)
        self.query = nn.Linear(D, D)
        self.kv = nn.Linear(D, 2 * D)
        self.mix = nn.Linear(D, D)

    def forward(self, x, text, alive):
        b, length, _ = x.shape
        q = self.query(self.norm(x)).view(b, length, 4, D // 4).transpose(1, 2)
        k, v = self.kv(text).view(b, -1, 2, 4, D // 4).permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=alive[:, None, None, :])
        return x + self.mix(attended.transpose(1, 2).reshape(b, length, D))


def columns(qmask, pmask, distance, common):
    past, future = distance.unbind(2)
    left, right = common.unbind(2)
    idx = torch.arange(pmask.size(1), device=pmask.device)

    def scales(v):
        return [v / 32, *[v >= i for i in (1, 2, 3, 4, 6, 8, 12, 16, 24)]]

    pose = [
        idx[None, :].expand_as(pmask) / PAGE,
        past / 128,
        future / 128,
        torch.log1p(past.float()) / 5,
        torch.log1p(future.float()) / 5,
        past == 0,
        past == 1,
        future == 1,
        past <= 4,
        future <= 4,
    ]
    question = torch.arange(qmask.size(1), device=pmask.device)
    a = question[None, :].expand_as(qmask)
    b = qmask.long().sum(1, keepdim=True) - 1 - a
    return torch.stack((a / 64, b / 64, a == 0, b == 0), 2).float(), torch.stack(
        pose + scales(left) + scales(right), 2
    ).float()


class LineReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(256, D, bias=False), nn.LayerNorm(D))
        self.page = nn.Linear(30, D)
        self.question = nn.Linear(4, D)
        self.encoder = nn.ModuleList([Local(1), Local(2), Local(4)])
        self.norm = nn.LayerNorm(D)
        self.layers = nn.ModuleList(
            [Local(1), Local(2), Cross(), Local(4), Local(8), Cross(), Local(16), Local(32), Local(1)]
        )
        self.readout = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D), nn.SiLU(), nn.Linear(D, 2))

    def forward(self, q, p, qsize, psize, dist, common):
        mq = torch.arange(q.size(1), device=q.device)[None, :] < qsize[:, None]
        mp = torch.arange(p.size(1), device=p.device)[None, :] < psize[:, None]
        sq, sp = columns(mq, mp, dist, common)
        t = self.project(q) + self.question(sq)
        x = self.project(p) + self.page(sp)
        for layer in self.encoder:
            t = layer(t, mq[:, :, None])
        t = self.norm(t)
        for layer in self.layers:
            x = layer(x, t, mq) if isinstance(layer, Cross) else layer(x, mp[:, :, None])
        logits = self.readout(x).float()
        valid = mp & (dist[:, :, 0] != 0)
        return logits.masked_fill(~valid[:, :, None], -torch.inf)


def losses(logits, dist, span):
    """Starts and last cells are both inclusive within the objective."""
    a, b = logits.unbind(2)
    s, t = span.unbind(1)
    n = dist[:, :, 1].gather(1, s[:, None])
    pos = torch.arange(b.size(1), device=b.device)[None, :] - s[:, None]
    b = b.masked_fill((pos < 0) | (pos >= n), -torch.inf)
    return F.cross_entropy(a, s, reduction="none") + F.cross_entropy(b, t, reduction="none")


def maximum(logits, dist):
    """Exact joint mode via two suffix scans on every nonempty line."""
    a, b = np.asarray(logits, dtype=np.float64).T
    good = np.asarray(dist)[:, 0] > 0
    if not np.any(good) or not (np.isfinite(a[good]).all() and np.isfinite(b[good]).all()):
        raise ValueError("No valid probability law")
    norm = np.logaddexp.reduce(a[good])
    best = -math.inf
    s = t = None
    for i in reversed(range(len(a))):
        if not good[i]:
            continue
        if dist[i, 1] == 1:
            k = i
            total = b[i]
        else:
            total = np.logaddexp(b[i], total)
            if b[i] >= b[k]:
                k = i
        lp = (a[i] - norm) + (b[k] - total)
        if lp >= best:
            s, t, best = i, k, float(lp)
    return s, t + 1, best


@dataclass(frozen=True)
class Quotation:
    begin: int
    end: int
    chosen: Folio
    logp: float
    mode: str

    def summary(self):
        return dict(
            mode=self.mode,
            begin=self.begin,
            end=self.end,
            logp=self.logp,
            pixels=self.chosen.fingerprint,
        )


class Reader:
    def __init__(self, net: LineReader, line: Glyph, mode):
        if mode not in MODES or not isinstance(line, Glyph):
            raise ValueError("Reader inputs")
        self.mode = mode
        self.line = line
        self.net = net.eval().requires_grad_(False)
        self.device = next(net.parameters()).device

    @classmethod
    def load(cls, weights, expected, line, mode, device="cpu"):
        from safetensors.torch import load

        b = Path(weights).read_bytes()
        if not expected or sha256(b).hexdigest() != expected:
            raise ValueError("Unexpected weights")
        net = LineReader()
        net.load_state_dict(load(b), strict=True)
        return cls(net.to(device), line, mode)

    @torch.inference_mode()
    def quote(self, question: Folio, page: Folio):
        q, p, dist, matches = link(question, page, self.line, self.mode)
        data = [
            torch.as_tensor(v, device=self.device)[None] for v in (q, p, len(q), len(p), dist, matches)
        ]
        scores = self.net(*data)[0].cpu().numpy()
        a, b, lp = maximum(scores, dist)
        return Quotation(a, b, page.take(range(a, b)), lp, self.mode)
