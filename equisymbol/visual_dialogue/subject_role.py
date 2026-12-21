"""One visual site competes with every other site in the question."""

from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

from . import fovea as f

WIDTH = 128
HEADS = 4
DEPTH = 3


class Context(nn.Module):
    """Exchange evidence over valid coarse cells, including across lines."""

    def __init__(self):
        super().__init__()
        self.first = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
        self.out = nn.Linear(WIDTH, WIDTH, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(WIDTH),
            nn.Linear(WIDTH, 2 * WIDTH),
            nn.GELU(),
            nn.Linear(2 * WIDTH, WIDTH),
        )

    def forward(self, x, valid):
        b, n, c = x.shape
        q, k, v = (
            self.qkv(self.first(x))
            .reshape(b, n, 3, HEADS, c // HEADS)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :])
        x = x + self.out(z.transpose(1, 2).reshape(b, n, c))
        return x + self.ff(x)


def coordinates(wh, h, w):
    y, x = torch.meshgrid(
        torch.arange(h, device=wh.device),
        torch.arange(w, device=wh.device),
        indexing="ij",
    )
    grid = torch.stack((x, y), -1).reshape(1, h * w, 2) * 16
    keep = (grid < wh[:, None, :]).all(-1)
    xy = 2 * (grid.float() + 8) / wh[:, None, :].float() - 1
    phase = xy[..., None] * torch.tensor([1.0, 2.0, 4.0], device=wh.device) * math.pi
    return keep, torch.cat((xy, phase.sin().flatten(2), phase.cos().flatten(2)), dim=-1)


class RoleNet(f.PointNet):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(80 + 14, WIDTH)
        self.blocks = nn.ModuleList(Context() for _ in range(DEPTH))
        self.feedback = nn.Sequential(
            nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 80, bias=False)
        )

    def exchange(self, coarse, wh):
        b, c, h, w = coarse.shape
        keep, xy = coordinates(wh, h, w)
        x = coarse.flatten(2).transpose(1, 2)
        z = self.embed(torch.cat((x, xy.to(dtype=x.dtype)), dim=-1))
        for block in self.blocks:
            z = block(z, keep)
        x = x + self.feedback(z)
        x = x.masked_fill(~keep[:, :, None], 0)
        return x.transpose(1, 2).reshape(b, c, h, w)

    def forward(self, x, wh):
        if x.ndim != 4 or x.shape[1] != 1 or wh.shape != (x.size(0), 2):
            raise ValueError("Need one monochrome field and original size per input")
        fine = self.strokes(x)
        coarse = self.exchange(self.lines(fine), wh)
        context = F.interpolate(coarse, size=fine.shape[-2:], mode="nearest")
        z = self.merge(torch.cat((fine, context), dim=1)).float()
        b, _, h, w = z.shape
        row = torch.arange(h, device=x.device) * f.STRIDE
        col = torch.arange(w, device=x.device) * f.STRIDE
        xy = torch.stack(torch.meshgrid(col, row, indexing="xy"), dim=-1)
        valid = (xy[None] < wh[:, None, None, :]).all(-1)
        logits = F.pad(z[:, 0].masked_fill(~valid, -torch.inf).reshape(b, -1), (0, 1))
        locations = xy + f.STRIDE / 2 + z[:, 1:].permute(0, 2, 3, 1).tanh() * f.STRIDE
        return logits, locations.reshape(b, -1, 2)


def network(model):
    if model == "local":
        return f.PointNet()
    if model in ("global", "group"):
        return RoleNet()
    raise ValueError("Unknown subject reader")


def cover(loss):
    if loss.ndim != 1 or not loss.numel() or loss.numel() % 4:
        raise ValueError("Need complete sets of four")
    return torch.logsumexp(loss.reshape(-1, 4), dim=1) - math.log(4)


def objective(model, logits, locations, centre, columns):
    n = locations.size(1)
    idx = f.target(centre, columns, n)
    if model not in ("local", "global", "group") or n % columns != 0:
        raise ValueError("Invalid model or shape")
    pos = locations[torch.arange(len(idx), device=idx.device), idx]
    shift = F.smooth_l1_loss(pos, centre)
    losses = F.cross_entropy(logits, idx, reduction="none")
    site = losses.mean()
    group = cover(losses).mean()
    obj = ((site + group) * 0.5 if model == "group" else site) + 0.25 * shift
    return obj, site.detach(), group.detach(), shift.detach()
