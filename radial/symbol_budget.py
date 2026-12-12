"""Matched flat and conditional text prediction with optional visual side information."""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F
from radial.block import Block

ARMS = ("full", "tied", "native", "factor", "tier", "tier-ink", "tier-random",
        "factor-ink", "factor-random")
VOCAB = 6400


@dataclass(frozen=True)
class Config:
    width: int = 384
    rank: int = 96
    layers: int = 8
    heads: int = 6
    length: int = 256


def init(layer):
    if isinstance(layer, (nn.Linear, nn.Embedding)):
        nn.init.normal_(layer.weight, std=.02)
        if getattr(layer, 'bias', None) is not None:
            nn.init.zeros_(layer.bias)


class BudgetLM(nn.Module):
    def __init__(self, arm, ink, c=Config()):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm, self.config = arm, c
        base, _, visual = arm.partition("-")
        self.conditional = base in ("tier", "native")
        self.factored = base in ("factor", "tier")
        d, r = c.width, c.rank
        self.trunk = nn.Sequential(*(Block(d, c.heads) for _ in range(c.layers)), nn.LayerNorm(d))
        self.pos = nn.Parameter(torch.empty(c.length, d))
        self.trunk.apply(init)
        nn.init.normal_(self.pos, std=.02)
        for layer in list(self.trunk)[:-1]:
            for linear in (layer.ff[-1], layer.proj):
                nn.init.normal_(linear.weight, std=.02/math.sqrt(c.layers*2))
        self.embedding = nn.Embedding(VOCAB, r if self.factored else d)
        init(self.embedding)
        if self.factored:
            self.lift = nn.Linear(r, d, bias=False)
            nn.init.normal_(self.lift.weight, std=r**-.5)
        if base == "full":
            self.untied = nn.Linear(d, VOCAB, bias=False)
            init(self.untied)
        if self.conditional:
            self.groups = nn.Linear(d, 100, bias=False)
            self.offsets = nn.Linear(d, 64, bias=False)
            init(self.groups)
            init(self.offsets)
            if base == "native":
                self.query = nn.Linear(d, 32, bias=False)
                self.keys = nn.Embedding(VOCAB, 32)
                init(self.query)
                init(self.keys)
        if visual:
            if ink.shape != (VOCAB, 128):
                raise ValueError("Need the complete legend")
            if visual == "random":
                ink = ink[torch.randperm(VOCAB, generator=torch.Generator().manual_seed(2917))]
            # Keep the average per-coordinate contribution close to one word embedding.
            ink = ink.float()/255
            ink = ink - ink.mean(0, keepdim=True)
            self.register_buffer("legend", ink/ink.square().sum(-1).mean().sqrt().clamp(min=1e-6))
            self.glyph = nn.Linear(128, d, bias=False)
            init(self.glyph)

    def hidden(self, x):
        h = self.embedding(x)
        if self.factored:
            h = self.lift(h)
        if hasattr(self, "glyph"):
            h = h + self.glyph(self.legend[x])
        return self.trunk(h + self.pos[:x.size(1)])

    def readout(self, h, group=None):
        if self.factored:
            latent = F.linear(h, self.lift.weight.T)
            keys = self.embedding.weight
        elif self.conditional:
            latent, keys = self.query(h), self.keys.weight
        else:
            keys = self.untied.weight if self.arm == "full" else self.embedding.weight
            return F.linear(h, keys), None
        if not self.conditional:
            return F.linear(latent, keys), None
        root, offset = self.groups(h), self.offsets(h)
        if group is None:
            cond = F.linear(latent, keys).unflatten(-1, (100, 64))
            return root, cond + offset.unsqueeze(-2)
        # One indexed conditional per target. No other slot is needed for its likelihood.
        subset = keys.view(100, 64, -1).to(latent.dtype)[group]
        return root, torch.bmm(subset, latent.unsqueeze(2)).squeeze(2) + offset

    def forward(self, x, y):
        h = self.hidden(x).flatten(0, 1)
        target = y.flatten()
        if not self.conditional:
            return F.cross_entropy(self.readout(h)[0], target)
        g = target // 64
        root, row = self.readout(h, g)
        return F.cross_entropy(root, g) + F.cross_entropy(row, target % 64)

    def log_probs(self, x):
        h = self.hidden(x)
        logits, cond = self.readout(h)
        parent = logits.float().log_softmax(-1)
        if self.conditional:
            return (parent.unsqueeze(-1) + cond.float().log_softmax(-1)).flatten(-2)
        return parent
