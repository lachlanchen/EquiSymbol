"""A local scoring function and a small joint visual embedding.

Only training calls access the moving target encoder. Online and target
visibility are explicit. The same online network serves every joint arm.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .paper_index import DIM, NAMES


class Tower(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = nn.Linear(DIM, 96, bias=False)
        self.project = nn.Linear(96, 48, bias=False)
        self.norm = nn.LayerNorm(96, elementwise_affine=False)

    def forward(self, x):
        h = self.norm(self.base(x))
        return F.normalize(self.project(F.silu(h)), dim=-1, eps=1.0e-6)


class Predictor(nn.Module):
    """Return one scalar per segment. No question address or article ID."""

    def __init__(self, dual):
        super().__init__()
        self.local = nn.Sequential(
            nn.Linear(len(NAMES), 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        self.register_buffer(
            "scale", torch.tensor([0.2] + [1.0] * (len(NAMES) - 1)), persistent=False
        )
        self.dual = dual
        if dual:
            self.paper = Tower()
            self.question = Tower()

    def forward(self, pair, query, field):
        base = self.local(pair * self.scale).squeeze(-1)
        if self.dual:
            doc = self.paper(field)
            q = self.question(query)
            base = base + 3.0 * (doc * q[:, None, :]).sum(-1)
            return base, q, doc
        return base, None, None


def objective(net, pair, query, field, valid, labels, teacher=None, target=None):
    logits, q, z = net(pair, query, field)
    logp = F.log_softmax(logits.masked_fill(~valid, -1.0e9), dim=1)
    rank = -(labels * logp).sum(1)
    align = rank.new_zeros(rank.shape)
    if teacher is not None:
        with torch.no_grad():
            positive = teacher(field)
            goal = F.normalize(
                (positive * target[..., None]).sum(1), dim=-1, eps=1.0e-6
            )
        align = 1.0 - (q * goal).sum(1)
    hit = labels.gather(1, logp.argmax(1, keepdim=True)).gt(0)
    return (rank + 0.5 * align).mean(), torch.stack(
        (rank.detach().sum(), align.detach().sum(), hit.sum())
    )


@torch.no_grad()
def average(teacher, online):
    for dst, src in zip(teacher.parameters(), online.parameters(), strict=True):
        dst.lerp_(src, 0.01)
