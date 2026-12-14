"""An image-only reader with interchangeable whole and additive spelling tables."""

from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from radial.glyph_line import conv, Residual
from radial.stream_reading_layer import codes, FIELD

LABELS = 34840
RANK = 160
ARMS = ("dense", "field")
SENSOR = 16 * 16 + 48 * 48


def images(planes):
    """Convert [small baseline, large centered] bytes to paired optical views."""
    if planes.dtype != torch.uint8 or planes.ndim != 2 or planes.shape[1] != SENSOR:
        raise ValueError("Every mark needs both native sensor views")
    low = planes[:, :256].reshape(-1, 1, 16, 16).float()
    high = planes[:, 256:].reshape(-1, 1, 48, 48).float()
    return torch.cat((high, F.interpolate(low, scale_factor=3, mode="nearest")), 1) / 255.0


class Ink(nn.Module):
    """Only appearance enters the network. Names and style are two predictions."""

    def __init__(self, arm, classes=LABELS):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Choose dense or field")
        self.arm = arm
        self.classes = classes
        self.extract = nn.Sequential(
            conv(2, 32, (2, 2)),
            Residual(32),
            conv(32, 64, (2, 2)),
            Residual(64),
            Residual(64),
            conv(64, 96, (2, 2)),
            Residual(96),
            Residual(96),
            conv(96, 128, (2, 2)),
            Residual(128),
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 9, RANK, bias=False), nn.BatchNorm1d(RANK)
        )
        self.style = nn.Linear(128, 3)
        word = codes(classes) + torch.arange(4) * FIELD
        self.register_buffer("word", word if arm == "field" else None, persistent=False)
        self.table = nn.Parameter(torch.randn(4 * FIELD if arm == "field" else classes, RANK) * 0.04)

    def sizes(self):
        return dict(
            total=sum(w.numel() for w in self.parameters()),
            table=self.table.numel(),
            rows=len(self.table),
            width=RANK,
            labels=self.classes,
            temporary_logits_per_tile=self.classes,
            expanded_directions=self.classes * RANK,
        )

    def directions(self):
        weight = self.table.float()
        if self.word is not None:
            weight = weight.index_select(0, self.word.flatten()).reshape(-1, 4, RANK).sum(1)
        return F.normalize(weight)

    def observe(self, x):
        state = self.extract((x.float() - 0.18) * 3.0)
        return F.normalize(self.head(state).float()), self.style(state.mean((-2, -1)))

    def forward(self, x):
        z, style = self.observe(x)
        return 32 * F.linear(z, self.directions()), style

    @torch.inference_mode()
    def predict(self, planes, *, directions=None):
        if self.training:
            raise ValueError("Batch statistics must be frozen for prediction")
        if directions is None:
            directions = self.directions()
        z, style = self.observe(images(planes))
        top, index = (32 * F.linear(z, directions)).float().softmax(-1).max(-1)
        return index, top, style.float().softmax(-1)


def trust(prob, style):
    """Keep the contextual reader unless both conditions hold on a visible mark."""
    return (style[..., 1:].sum(dim=-1) >= 0.95) & (prob >= 0.50)
