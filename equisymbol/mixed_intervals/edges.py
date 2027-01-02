"""Exact scoring in a band of glyph intervals.

Offsets always refer to individual observed marks, even when several marks
share a hidden state. Position i, width index j denotes the half-open
interval [i, i+j+1). There is one normalizer per question.
"""

from dataclasses import dataclass
import math
import torch
from torch import nn
import torch.nn.functional as F

HEADS = 1152
AUX = 20
WIDTH = 48
WINDOW = 128
DROPOUT = 0.1


def band(values, lengths, bias):
    """Enumerate all and only legal intervals, in left-edge then width order."""
    b, n, c = values.shape
    if c != 3 or lengths.shape != (b,) or bias.ndim != 1 or not len(bias) or not n:
        raise ValueError("One nonempty interval space per item")
    width = min(n, len(bias))
    start, stop, inside = values.float().unbind(-1)
    offset = torch.arange(width, device=values.device)
    i = torch.arange(n, device=values.device)
    end = i[:, None] + offset[None, :]
    legal = end[None, :, :] < lengths[:, None, None]
    j = end.clamp(max=n - 1)
    prefix = F.pad(inside.cumsum(1), (1, 0))
    mass = (prefix[:, j + 1] - prefix[:, :-1, None]) * torch.rsqrt(offset.float() + 1)
    energy = start[:, :, None] + stop[:, j] + mass + bias[:width].float()
    return energy.masked_fill(~legal, -torch.inf)


@dataclass(frozen=True)
class Interval:
    start: int
    stop: int
    probability: float
    runner_up: float
    count: int


def read(scores):
    if scores.ndim != 2 or not scores.numel():
        raise ValueError("No interval to read")
    a = scores.flatten().double()
    k = int(torch.argmax(a))
    p = torch.softmax(a, dim=0)
    v = float(p[k])
    if not math.isfinite(v) or v <= 0:
        raise ArithmeticError("Invalid interval law")
    i, width = divmod(k, scores.shape[1])
    second = float(p.topk(2).values[-1]) if len(p) > 1 else 0.0
    return Interval(i, i + width + 1, v, second, int(torch.isfinite(a).sum()))


def count(n):
    w = min(WINDOW, n)
    return w * n - w * (w - 1) // 2


def loss(output, lengths, start, stop):
    values, bias = output
    scores = band(values, lengths, bias)
    k = start * scores.shape[-1] + stop - start - 1
    items = F.cross_entropy(scores.flatten(1), k, reduction="none")
    pad = (
        torch.arange(values.shape[1], device=values.device)[None, :] >= lengths[:, None]
    )
    for z, goal in zip(values.float().unbind(-1)[:2], (start, stop - 1), strict=True):
        items = items + 0.2 * F.cross_entropy(
            z.masked_fill(pad, -torch.inf), goal, reduction="none"
        )
    return items


class Window(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.read = nn.Conv1d(WIDTH, WIDTH, 5, padding=dilation * 2, dilation=dilation)
        self.fuse = nn.Sequential(
            nn.GELU(), nn.Dropout(DROPOUT), nn.Linear(WIDTH, WIDTH)
        )

    def forward(self, x, active):
        y = self.norm(x) * active
        y = self.read(y.transpose(1, 2)).transpose(1, 2)
        return (x + self.fuse(y)) * active


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(
            nn.Dropout(DROPOUT), nn.Linear(HEADS, WIDTH), nn.LayerNorm(WIDTH), nn.GELU()
        )
        self.shape = nn.Linear(AUX, WIDTH)
        self.windows = nn.ModuleList([Window(d) for d in (1, 3, 9)])
        self.finish = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 3))
        self.bias = nn.Parameter(torch.zeros(WINDOW))

    def forward(self, heads, features, indices, lengths):
        y = self.context(heads.float() / 32)
        steps = torch.arange(y.shape[0], device=y.device)[:, None]
        active = (
            torch.arange(features.shape[1], device=y.device)[None, :] < lengths[:, None]
        ).unsqueeze(-1)
        x = (self.shape(features.float()) + y[steps, indices]) * active
        for w in self.windows:
            x = w(x, active)
        return self.finish(x), self.bias

    @torch.inference_mode()
    def predict(self, record):
        a, b, j = record
        device = self.bias.device
        if (
            self.training
            or len(j) != len(b)
            or len(j) < 1
            or min(j) < 0
            or max(j) >= len(a)
        ):
            raise ValueError("Invalid inference state")
        state, bias = self(
            *[torch.as_tensor(x, device=device).unsqueeze(0) for x in (a, b, j)],
            torch.tensor([len(b)], device=device),
        )
        result = read(band(state, torch.tensor([len(j)], device=device), bias)[0])
        if result.count != count(len(j)):
            raise ArithmeticError("Incomplete band")
        return result
