"""Predict a visual mark from two shifted causal streams.

The alphabet has 128 rows and 64 columns in the fixed optical order. A tied
synthesis/analysis table is materialized once when using a frozen reader.
"""

from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

H, W, D, T = 128, 64, 192, 64
N = H * W


def frame(n):
    if n < 1 or n & (n - 1):
        raise ValueError("Use a dyadic dimension")
    x = torch.ones(1, 1)
    while len(x) < n:
        u = torch.cat((x, x), 1)
        v = torch.cat((x, -x), 1)
        x = torch.cat((u, v))
    return x / math.sqrt(n)


def product_coefficients(left, right):
    """Equivalent unrestricted coefficients, including every crossed address."""
    return left[:, None, :] * right[None, :, :]


class Codes(nn.Module):
    def __init__(self, method):
        super().__init__()
        self.method = method
        self.register_buffer("rows", frame(H), persistent=False)
        self.register_buffer("columns", frame(W), persistent=False)
        if method == "product":
            self.left = nn.Parameter(torch.randn(H, D) * math.sqrt(0.02))
            self.right = nn.Parameter(torch.randn(W, D) * math.sqrt(0.02))
        elif method == "dense":
            self.weight = nn.Parameter(torch.randn(H, W, D) * 0.02)
        else:
            raise ValueError("Expected dense or product")

    def forward(self):
        with torch.autocast(self.rows.device.type, enabled=False):
            if self.method == "product":
                table = product_coefficients(
                    self.rows @ self.left, self.columns @ self.right
                )
            else:
                transformed = (self.rows @ self.weight.flatten(1)).view(H, W, D)
                table = self.columns @ transformed
            return table.reshape(N, D)


class Causal(nn.Module):
    """Forward and reverse lanes share parameters but do not interact."""

    def __init__(self):
        super().__init__()
        self.attend = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D * 3))
        self.out = nn.Linear(D, D)
        self.ff = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, 4 * D),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * D, D),
        )

    def forward(self, x):
        n, t, _ = x.shape
        q, k, v = (
            self.attend(x).view(n, t, 3, 3, D // 3).permute(2, 0, 3, 1, 4).unbind()
        )
        z = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(z.transpose(1, 2).reshape(n, t, D))
        return x + self.ff(x)


class Context(nn.Module):
    def __init__(self):
        super().__init__()
        self.marker = nn.Parameter(torch.randn(D) * 0.02)
        self.boundary = nn.Parameter(torch.randn(D) * 0.02)
        self.position = nn.Parameter(torch.randn(T, D) * 0.01)
        self.transform = nn.Sequential(*[Causal() for _ in range(4)], nn.LayerNorm(D))
        self.both = nn.Sequential(
            nn.Linear(2 * D, 2 * D),
            nn.GELU(approximate="tanh"),
            nn.Linear(2 * D, D),
            nn.LayerNorm(D),
        )

    def forward(self, x, table, hole, targets=None):
        n, t = x.shape
        if not 0 < t <= T:
            raise ValueError("Use one through 64 observations")
        h = F.embedding(x.long(), table)
        h = torch.where((x == hole).unsqueeze(-1), self.marker, h)
        path = torch.cat((h, h.flip(1)), dim=0)
        path = torch.cat((self.boundary.expand(2 * n, 1, D), path[:, :-1]), dim=1)
        left, right = self.transform((path + self.position[:t]) * 16).chunk(2)
        context = torch.cat((left, right.flip(1)), dim=-1)
        if targets is not None:
            context = context.gather(1, targets[:, :, None].expand(-1, -1, 2 * D))
        return self.both(context)


class Reader(nn.Module):
    def __init__(self, method, hole):
        super().__init__()
        if not 0 <= hole < N:
            raise ValueError("Expected one excluded address")
        self.context = Context()
        self.code = Codes(method)
        self.hole = int(hole)
        self.register_buffer("addresses", torch.arange(N) == hole, persistent=False)
        self.register_buffer("lookup", None, persistent=False)

    @torch.no_grad()
    def cache(self):
        if self.training:
            raise RuntimeError("Only cache a frozen projection")
        self.lookup = self.code().detach()
        return self

    def train(self, mode=True):
        self.lookup = None
        return super().train(mode)

    def forward(self, x, targets=None):
        table = self.code() if self.lookup is None or self.training else self.lookup
        features = self.context(x, table, self.hole, targets)
        return F.linear(features, table).masked_fill(self.addresses, -torch.inf)
