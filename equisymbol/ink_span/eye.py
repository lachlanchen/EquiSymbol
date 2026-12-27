"""Locate printed cells on a line and project them onto a semantic direction.

The scanner has no character names, word boundaries or token encoder.
The projections to meaning and to form layout both take probability vectors.
"""

import math
import torch
from torch import nn
from torch.nn import functional as F

HEIGHT = 32
DIM = 96
STRIDE = 4
TEMPERATURE = 32.0


def stage(u, v, step=1, k=3):
    return nn.Sequential(
        nn.Conv2d(u, v, k, step, k // 2, bias=False),
        nn.BatchNorm2d(v),
        nn.SiLU(inplace=True),
    )


class Eye(nn.Module):
    """One location posterior and one direction per four columns."""

    def __init__(self, n):
        super().__init__()
        self.trunk = nn.Sequential(
            stage(1, 24, 2),
            stage(24, 32),
            stage(32, 48, 2),
            stage(48, 64),
            stage(64, 80, (2, 1)),
            stage(80, 96),
            stage(96, 96, (2, 1)),
            stage(96, 128),
            nn.Conv2d(128, 160, (2, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(160),
            nn.SiLU(inplace=True),
        )
        self.boxes = nn.Conv1d(160, 37, 1)
        self.point = nn.Sequential(
            nn.Conv1d(160, 160, 1, bias=False),
            nn.BatchNorm1d(160),
            nn.SiLU(inplace=True),
            nn.Conv1d(160, DIM, 1),
        )
        self.basis = nn.Parameter(torch.randn(n, DIM) / math.sqrt(DIM))

    def keys(self):
        return F.normalize(self.basis.float())

    def forward(self, ink):
        if ink.ndim != 3 or ink.shape[1] != HEIGHT or ink.shape[2] % STRIDE:
            raise ValueError("Use height 32 and a width divisible by four")
        h = self.trunk(
            (ink[:, None].float() / 255).contiguous(memory_format=torch.channels_last)
        ).squeeze(2)
        return self.boxes(h).transpose(1, 2).float(), self.point(h).transpose(1, 2)

    def score(self, query):
        return (TEMPERATURE * F.normalize(query.float(), dim=-1)) @ self.keys().T

    def read(self, query, hard=False):
        scores = self.score(query).float()
        if hard:
            return F.one_hot(scores.argmax(-1), self.basis.shape[0]).float()
        return scores.softmax(-1)


class Regions(nn.Module):
    """Five monotone portions of the page, compressed across physical lines."""

    def __init__(self):
        super().__init__()
        self.paths = nn.GRU(DIM, 96, num_layers=1, batch_first=True, bidirectional=True)
        self.choose = nn.Linear(192, 5)

    def forward(self, z):
        return self.choose(self.paths(z)[0])


def count(model):
    return sum(p.numel() for p in model.parameters())
