"""A translated regular simplex in the writer's own coordinates.

The two small tables live inside one operation. The base network stays
frozen. Supplying an inventory creates a fresh, immutable batch context.
"""

from dataclasses import replace
import math
import torch
from torch import nn
from torch.nn import functional as F
from equisymbol.following_ink.model import Writer
from .symbols import CAP


def project(rows):
    """Closest centered frame, center and log scale, computed on the CPU."""
    rows = rows.detach().to(device="cpu", dtype=torch.float64)
    if rows.ndim != 2 or rows.shape[0] != CAP or rows.shape[1] < CAP - 1:
        raise ValueError("Width below the dimension of the simplex")
    basis = rows.new_zeros(CAP, CAP - 1)
    for j in range(CAP - 1):
        basis[: j + 1, j] = 1
        basis[j + 1, j] = -(j + 1)
        basis[:, j] /= math.sqrt((j + 1) * (j + 2))
    left, singular, right = torch.linalg.svd(basis.T @ rows, full_matrices=False)
    if singular.min() <= 1e-12:
        raise ValueError("Degenerate digit rows")
    frame = basis @ (left @ right)
    if not torch.allclose(
        frame @ frame.T, torch.eye(CAP, dtype=frame.dtype) - 1 / CAP, atol=1e-12, rtol=0
    ):
        raise ValueError("Frame lost its geometry")
    return frame.float(), rows.mean(0).float(), singular.mean().log().float()


class Tables(nn.Module):
    def __init__(self, digit_rows, kind):
        super().__init__()
        if kind not in ("frame", "free"):
            raise ValueError("Choose frame or free")
        self.kind = kind
        frame, center, radius = project(digit_rows)
        if kind == "frame":
            self.register_buffer("frame", frame, persistent=False)
            self.scale = nn.Parameter(radius.repeat(2))
            self.center = nn.Parameter(center.repeat(2, 1))
            self.bias = nn.Parameter(torch.zeros(1))
        else:
            init = center + radius.exp() * frame
            self.rows = nn.Parameter(init.repeat(2, 1, 1))
            self.bias = nn.Parameter(torch.zeros(CAP))

    def forward(self):
        if self.kind == "frame":
            rows = (
                self.center[:, None, :] + self.scale.exp()[:, None, None] * self.frame
            )
        else:
            rows = self.rows
        return rows[0], rows[1], self.bias.expand(CAP)

    @classmethod
    def from_writer(cls, base, kind):
        # ASCII byte b has action b−30.
        first = ord("1") - 30
        rows = base.embedding.weight[first : first + CAP]
        return cls(rows, kind).to(device=rows.device)


class Active:
    """Duck type for the shared causal hidden-state and incremental KV code."""

    hidden = Writer.hidden

    def __init__(self, base, extra, counts):
        self.base = base
        self.cosine, self.sine, self.layers = base.cosine, base.sine, base.layers
        self.source, self.output = base.source, base.output
        self.x, self.y, self.bias = extra()
        self.use = (
            torch.arange(CAP, device=counts.device)[None, None, :]
            < counts[:, None, None]
        )

    def embedding(self, ids):
        n = self.base.shape.rows
        indexes = (ids - n).clamp_min(0)
        physical = self.base.embedding(torch.where(ids < n, ids, 0))
        more = F.embedding(indexes, self.x)
        return torch.where((ids < n)[..., None], physical, more)

    def decisions(self, h, source):
        parent = self.base.decisions(h, source)
        add = F.linear(h, self.y, self.bias).masked_fill(~self.use, -torch.inf)
        return replace(parent, logits=torch.cat([parent.logits, add], -1))

    def teach(self, ids, letters, steps):
        return Writer.forward(self, ids, letters, steps)
