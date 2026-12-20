"""A structured visual readout on the original, ordered proposals of one page."""

from __future__ import annotations
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import visual_trace as trace

ARMS = ("visual", "geometry", "predictive")
SIZE = 192
HEADS = 6
LAYERS = 3
LENGTHS = 16
VECTOR = 2048
FIELDS = 28 * 16 * trace.CHANNELS
PAIR = 32
DROP = 0.1
GEOMETRY = 24 + 3 * 2 * 6


def geometry(boxes, lines, scores, size):
    """Local and whole-page measurements only. No recognized string or crop ID."""
    b = np.asarray(boxes, np.float32).reshape(-1, 4)
    labels = np.asarray(lines, np.int32)
    c = np.asarray(scores, np.float32)
    h, w = size
    n = len(b)
    if not n:
        return torch.empty((0, GEOMETRY))
    x0, y0, x1, y1 = b.T
    width, height = x1 - x0, y1 - y0
    if not (
        n == len(labels) == len(c)
        and min(h, w) > 0
        and np.isfinite(b).all()
        and np.isfinite(c).all()
        and (width > 0).all()
        and (height > 0).all()
    ):
        raise ValueError("Invalid spatial measurement")
    center_x, center_y = (x0 + x1) / (2 * w), (y0 + y1) / (2 * h)
    scale = max(1.0, float(np.median(height)))
    relative = labels - labels.min()
    begin = np.r_[True, labels[1:] != labels[:-1]]
    end = np.r_[begin[1:], True]
    order = np.arange(n)
    since = order - np.maximum.accumulate(order * begin)
    until = np.minimum.accumulate(np.where(end, order, n)[::-1])[::-1] - order
    gap_x = np.r_[0.0, x0[1:] - x1[:-1]] / scale
    gap_y = np.r_[0.0, (center_y[1:] - center_y[:-1]) * h] / scale
    following_x = np.r_[gap_x[1:], 0.0]
    following_y = np.r_[gap_y[1:], 0.0]
    features = [
        x0 / w,
        y0 / h,
        x1 / w,
        y1 / h,
        center_x,
        center_y,
        np.log1p(width / scale),
        np.log(height / scale),
        np.log1p(width / height),
        np.log1p(100 * height / h),
        c,
        (order + 0.5) / n,
        (relative + 0.5) / (relative.max() + 1),
        begin,
        end,
        since / (1 + since + until),
        np.log1p(since),
        np.log1p(until),
    ]
    features.extend(np.arcsinh(v) for v in (gap_x, gap_y, following_x, following_y))
    features.extend([np.full(n, np.log1p(n) / 5), np.full(n, np.log(w / h))])
    for f in (center_x, center_y, (order + 0.5) / n):
        for k in (1, 2, 4, 8, 16, 32):
            a = f * (2 * math.pi * k)
            features.extend((np.cos(a), np.sin(a)))
    m = np.stack(features, 1).astype(np.float32, copy=False)
    if m.shape != (n, GEOMETRY) or not np.isfinite(m).all():
        raise ValueError("Geometry shape")
    return torch.from_numpy(m)


@dataclass
class Request:
    geometry: torch.Tensor  # B x N x G
    valid: torch.Tensor  # B x N
    words: torch.Tensor | None = None  # B x N x D
    fields: torch.Tensor | None = None  # B x V x N x F
    question: torch.Tensor | None = None  # B x V x D


@dataclass
class Scores:
    spans: torch.Tensor  # B x V x N x W
    prediction: torch.Tensor | None  # B

    def mode(self):
        flat = self.spans.flatten(2)
        best = flat.argmax(-1)
        begin = best // LENGTHS
        end = begin + best % LENGTHS + 1
        logp = flat.gather(-1, best[..., None]).squeeze(-1) - flat.logsumexp(-1)
        return begin, end, logp


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.local_norm = nn.LayerNorm(SIZE)
        self.filter = nn.Conv1d(SIZE, SIZE, kernel_size=3, padding=1)
        self.attn_norm = nn.LayerNorm(SIZE)
        self.qkv = nn.Linear(SIZE, SIZE * 3)
        self.mix = nn.Linear(SIZE, SIZE)
        self.ff = nn.Sequential(
            nn.LayerNorm(SIZE),
            nn.Linear(SIZE, 3 * SIZE),
            nn.GELU(),
            nn.Dropout(DROP),
            nn.Linear(3 * SIZE, SIZE),
        )
        self.drop = nn.Dropout(DROP)

    def forward(self, z, valid):
        b, n, d = z.shape
        # Mask before convolution to keep padding from entering the last word.
        a = (self.local_norm(z) * valid[:, :, None]).transpose(1, 2)
        z = z + self.drop(F.silu(self.filter(a)).transpose(1, 2))
        qkv = self.qkv(self.attn_norm(z)).view(b, n, 3, HEADS, d // HEADS)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :])
        z = z + self.drop(self.mix(h.transpose(1, 2).reshape(b, n, d)))
        return z + self.drop(self.ff(z))


def right(x):
    """For each start gather its possible ordered ends, including itself."""
    return F.pad(x, (0, 0, 0, LENGTHS - 1)).unfold(1, LENGTHS, 1).transpose(2, 3)


def band(raw, valid):
    """All and only contiguous legal spans. A position represents a word image."""
    sizes = (1, 1, 1, LENGTHS, PAIR, PAIR)
    start, end, middle, length, u, v = raw.float().split(sizes, dim=-1)
    agreement = (u[:, :, None] * right(v)).sum(-1) / math.sqrt(PAIR)
    inside = right(middle).squeeze(-1).cumsum(-1)
    divisor = torch.arange(1, LENGTHS + 1, device=raw.device, dtype=torch.float32)
    field = start + right(end).squeeze(-1) + inside / divisor + length + agreement
    possible = right(valid[:, :, None]).squeeze(-1)
    return field.masked_fill(~possible, -torch.inf)


def centered(z, mask):
    z = z.float()
    w = mask[:, :, None].float()
    return (z - (z * w).sum(1, keepdim=True) / w.sum(1, keepdim=True)) * w


def predict_distance(picture, reference, mask):
    x = centered(picture, mask)
    y = centered(reference.detach(), mask)
    dist = (1 - F.cosine_similarity(x, y, dim=-1, eps=1e-6)) * mask
    count = mask.sum(-1)
    return (dist.sum(-1) / count).masked_fill(count <= 1, 0.0)


class Pointer(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unknown condition")
        self.arm = arm
        self.layout = nn.Sequential(
            nn.Linear(GEOMETRY, SIZE), nn.SiLU(), nn.Linear(SIZE, SIZE)
        )
        if arm != "geometry":
            self.read = nn.Sequential(
                nn.Dropout(DROP),
                nn.Linear(FIELDS, SIZE),
                nn.SiLU(),
                nn.Linear(SIZE, SIZE),
            )
            self.page = nn.Sequential(
                nn.Dropout(DROP), nn.Linear(VECTOR, SIZE), nn.LayerNorm(SIZE)
            )
            self.ask = nn.Sequential(
                nn.Dropout(DROP), nn.Linear(VECTOR, SIZE), nn.LayerNorm(SIZE)
            )
            self.interact = nn.Linear(3 * SIZE, SIZE)
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.norm = nn.LayerNorm(SIZE)
        self.output = nn.Linear(SIZE, 3 + LENGTHS + 2 * PAIR)
        if arm == "predictive":
            self.predictor = nn.Sequential(
                nn.Linear(SIZE, 256), nn.GELU(), nn.Linear(256, SIZE)
            )

    def forward(self, r: Request):
        b, n = r.valid.shape
        z = self.layout(r.geometry)
        count = 1
        if self.arm != "geometry":
            a = self.read(r.fields.float() / trace.SCALE)
            count = a.size(1)
            w = self.page(trace.unpack(r.words))[:, None, :, :].expand(
                -1, count, -1, -1
            )
            q = self.ask(trace.unpack(r.question))[:, :, None, :].expand(-1, -1, n, -1)
            z = z[:, None, :, :] + a + self.interact(torch.cat((w, q, w * q), -1))
            z = z.reshape(b * count, n, SIZE)
        valid = r.valid[:, None, :].expand(-1, count, -1).reshape(b * count, n)
        for block in self.blocks:
            z = block(z, valid)
        z = self.norm(z)
        logits = band(self.output(z), valid).view(b, count, n, LENGTHS)
        aux = None
        if self.arm == "predictive" and count == 2:
            u = z.view(b, 2, n, SIZE)
            aux = predict_distance(self.predictor(u[:, 1]), u[:, 0], r.valid)
        return Scores(logits, aux)
