"""Fit a short regression on the question and measure each candidate's extra cost."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .stream_glance import Selector

ARMS = ("scalar", "ridge")
SEED = 861406
DIM = 16
WIDTH = 64
EXPAND = 96
DESIGN = "6556ac73f47eb0162d86a46f2385b1f55f2e5fb2779dde37c011f1babe8f1861"


def innovations(keys, values, lengths, method):
    """Predict value columns and the residual of inserting one cell.

    The state is two batched 16 x 16 matrices. Neither ridge fitting nor
    evaluation constructs a question by passage attention table.
    """
    if (
        keys.ndim != 3
        or values.shape != keys.shape
        or lengths.shape != (len(keys),)
        or keys.dtype != values.dtype
        or keys.dtype not in (torch.float32, torch.float64)
        or lengths.dtype not in (torch.long, torch.int32)
    ):
        raise ValueError("Need aligned keys, values and question lengths")
    b, n, d = keys.shape
    torch._assert_async(((lengths > 0) & (lengths < n)).all(), "No question or no passage")
    with torch.autocast(device_type=keys.device.type, enabled=False):
        index = torch.arange(n, device=keys.device)
        kq = keys.masked_fill((index >= lengths[:, None])[..., None], 0)
        # Multiplying against the masked left factor selects only question positions.
        right = torch.cat((keys, values), dim=-1)
        c, rhs = (kq.mT @ right).split(d, dim=-1)
        if method == "ridge":
            eye = torch.eye(d, device=keys.device, dtype=keys.dtype)
            sol, info = torch.linalg.solve_ex(
                c + eye, torch.cat((rhs, eye.expand(b, -1, -1)), dim=-1), check_errors=False
            )
            torch._assert_async((info == 0).all(), "Failed to solve question system")
            prediction, gain = (keys @ sol).split(d, dim=-1)
        elif method == "scalar":
            scale = 1 + c.diagonal(dim1=1, dim2=2).mean(-1).reshape(b, 1, 1)
            gain = keys / scale
            prediction = gain @ rhs
        else:
            raise ValueError("Unknown question regression")
        leverage = (keys * gain).sum(dim=-1, keepdim=True).clamp_min(0)
        delta = (values - prediction) * torch.rsqrt(1 + leverage)
        return prediction, delta, leverage


class Cost(nn.Module):
    def __init__(self, method):
        super().__init__()
        if method not in ARMS:
            raise ValueError("Unknown question regression")
        self.method = method
        self.kv = nn.Linear(WIDTH, 2 * DIM, bias=False)
        self.hidden = nn.Linear(WIDTH + 3 * DIM + 1, EXPAND)
        self.write = nn.Linear(EXPAND, WIDTH)
        nn.init.zeros_(self.write.weight)
        nn.init.zeros_(self.write.bias)

    def forward(self, h, sizes):
        x = F.layer_norm(h.float(), (WIDTH,))
        k, v = self.kv(x).float().chunk(2, dim=-1)
        k = F.normalize(k, dim=-1, eps=1.0e-6)
        q = sizes[:, 0]
        y, d, leverage = innovations(k, v.tanh(), q, self.method)
        joined = torch.cat((x, y, d, d.square(), leverage), dim=-1)
        update = self.write(F.gelu(self.hidden(joined)))
        j = torch.arange(h.size(1), device=h.device)
        keep = (j >= q[:, None]) & (j < sizes.sum(-1, keepdim=True))
        return h + update.to(h.dtype).masked_fill(~keep[..., None], 0)


class Admission(Selector):
    def __init__(self, method):
        super().__init__("shift")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(SEED)
            self.extension = Cost(method)
        if not self.dimensions()["total"] <= 405661:
            raise ValueError("Model exceeds compact budget")

    def states(self, page, bank):
        return self.extension(super().states(page, bank), page.sizes)
