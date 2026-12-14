"""Two visual pointers. Neither the head nor a text embedding is supplied."""

from __future__ import annotations
import math

import torch
from torch import nn
from torch.nn import functional as F

from .form_order import S, STOP
from .form_ink import MAXLEN

D = 96
H = 4
KEYS = 48


class Window(nn.Module):
    """A residual neighbourhood, zero at missing cells or page boundaries."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(D)
        self.window = nn.Linear(5 * D, D)
        self.out = nn.Linear(D, D)

    def forward(self, x, mask):
        x0 = self.norm(x) * mask.unsqueeze(-1)
        p = F.pad(x0, (0, 0, 2, 2))
        context = torch.cat([p[:, i : i + x.size(1)] for i in range(5)], -1)
        return x + self.out(F.silu(self.window(context)))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(D)
        self.qkv = nn.Linear(D, 3 * D)
        self.out = nn.Linear(D, D)
        self.post = nn.LayerNorm(D)
        self.up = nn.Linear(D, 2 * D)
        self.down = nn.Linear(2 * D, D)

    def forward(self, x, mask=None):
        b, t, _ = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, t, 3, H, D // H).permute(2, 0, 3, 1, 4).unbind(0)
        z = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None if mask is None else mask[:, None, None, :]
        )
        x = x + self.out(z.transpose(1, 2).reshape(b, t, D))
        return x + self.down(F.silu(self.up(self.post(x))))


def coordinates():
    t = torch.arange(MAXLEN, dtype=torch.float32)
    period = math.log(128.0) * torch.arange(D // 2, dtype=torch.float32) / (D // 2 - 1)
    theta = t[:, None] * torch.exp(-period)
    return 0.22 * torch.cat([torch.sin(theta), torch.cos(theta)], -1)


class Selector(nn.Module):
    def __init__(self):
        super().__init__()
        self.ink = nn.Sequential(
            nn.Linear(256, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, D), nn.LayerNorm(D)
        )
        self.brush = nn.ModuleList([Window(), Window()])
        self.positions = nn.Parameter(torch.randn(1, S, D) * 0.55)
        self.global_read = nn.ModuleList([Block() for _ in range(3)])
        self.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 1))
        self.key = nn.Linear(D, KEYS)
        self.summary = nn.Linear(D, D)
        self.composer = Block()
        self.refine = nn.LayerNorm(D)
        self.look = nn.Linear(D, KEYS)
        self.stop = nn.Linear(D, 1)
        self.register_buffer("pos", coordinates(), persistent=False)
        self.register_buffer("row", torch.arange(MAXLEN), persistent=False)

    def read(self, pixels, lengths):
        """Inputs are 16 by 16 averaged ink intensities in [0,1]."""
        b, t, _ = pixels.shape
        m = self.row[None, :t] < lengths[:, None]
        z = self.ink(pixels)
        for block in self.brush:
            z = block(z, m)
        z = z + self.pos[None, :t].to(z.dtype)
        latent = self.positions.to(z.dtype).expand(b, -1, -1)
        x = torch.cat([latent, z], 1)
        visible = F.pad(m, (S, 0), value=True)
        for block in self.global_read:
            x = block(x, visible)
        p = self.head(x[:, S:]).squeeze(-1).float()
        return p.masked_fill(~m, -1e6), x[:, :S]

    def plan(self, latent, headers, available):
        """Six addresses share one visual key function and one symmetric pool."""
        h = self.ink(headers)
        evidence = torch.matmul(available[:, None, :].to(h.dtype), h)
        y = latent + 0.5 * self.summary(evidence)
        y = self.refine(self.composer(y))
        keys = self.key(h)
        score = self.look(y) @ keys.transpose(-1, -2)
        logits = torch.cat((score / math.sqrt(KEYS), self.stop(y)), -1).float()
        return logits - logits.mean(-1, keepdims=True)

    def forward(self, pixels, lengths, headers, available):
        p, latent = self.read(pixels, lengths)
        return p, self.plan(latent, headers, available)


def loss(p, logits, target_position, plans, codes, incidence, joint):
    """Sum per query, no penalties for positions following the first true stop."""
    head = F.cross_entropy(p, target_position)
    logp = F.log_softmax(logits.float(), -1)
    if joint:
        cost = F.cross_entropy(logp.flatten(1) @ incidence.T, codes)
    else:
        cost = F.nll_loss(logp.flatten(0, 1), plans.flatten(), ignore_index=-1, reduction="sum") / len(p)
    return head, cost


def average_ink(v):
    # Allows either pre-padded query batches or an unbatched sequence of headers.
    shape = v.shape[:-2]
    return v.float().reshape(*shape, 16, 2, 16, 2).sum((-3, -1)).flatten(-2) * (1 / 1020.0)


def matched_header_order(positions):
    if len(positions) != STOP or set(positions) != set(range(STOP)):
        raise ValueError("Address permutation required")
    return tuple(positions.index(v) for v in range(STOP))
