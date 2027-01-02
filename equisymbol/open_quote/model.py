"""Add 128 temporary read and write addresses to a frozen language model."""

from dataclasses import replace
import math

import torch
from torch import nn
from torch.nn import functional as F

from equisymbol.following_ink.model import Writer
from .pages import CAP

ARMS = ("frozen", "shared", "free")


def anchors(tape):
    """Select the first 128 complete singleton actions in permanent mark order."""
    return tuple(tape.abc.indices[(i,)] for i in range(2, CAP + 2))


def prototypes(base, tape):
    keys = torch.tensor(anchors(tape), dtype=torch.long, device=base.output.device)
    with torch.no_grad():
        return base.embedding(keys).detach()


def simplex(rows):
    """Nearest centered orientation by orthogonal Procrustes, with optimal scalar radius."""
    rows = rows.detach().to(device="cpu", dtype=torch.float64)
    if rows.ndim != 2 or rows.shape[0] != CAP or rows.shape[1] < CAP - 1:
        raise ValueError("A full frame needs at least 127 coordinates")
    z = rows.new_zeros(CAP, CAP - 1)
    for i in range(1, CAP):
        z[:i, i - 1] = 1
        z[i, i - 1] = -i
        z[:, i - 1] /= math.sqrt(i * (i + 1))
    u, s, v = torch.linalg.svd(z.T @ rows, full_matrices=False)
    if s.min() <= 1e-12:
        raise ValueError("Rank deficient anchor table")
    basis = z @ (u @ v)
    gram = torch.eye(CAP, dtype=z.dtype) - 1 / CAP
    if not torch.allclose(basis @ basis.T, gram, atol=2e-12, rtol=0):
        raise ValueError("Nonregular frame")
    return basis.float(), rows.mean(0).float(), s.mean().log().float()


class Registers(nn.Module):
    def __init__(self, prototype, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unknown frame")
        self.arm = arm
        basis, center, radius = simplex(prototype)
        if arm == "free":
            initial = center + radius.exp() * basis
            self.rows = nn.Parameter(initial.repeat(2, 1, 1))
            self.bias = nn.Parameter(torch.zeros(CAP))
        else:
            # Keep the actual frame with the checkpoint so a change of linear
            # algebra library cannot silently rotate a trained local dictionary.
            self.register_buffer("basis", basis)
            self.center = nn.Parameter(center.repeat(2, 1))
            self.radius = nn.Parameter(radius.repeat(2))
            self.bias = nn.Parameter(torch.zeros(1))
        self.requires_grad_(arm != "frozen")

    def forward(self):
        if self.arm == "free":
            rows = self.rows
        else:
            rows = (
                self.center[:, None, :] + self.radius.exp()[:, None, None] * self.basis
            )
        return rows[0], rows[1], self.bias.expand(CAP)

    def sizes(self):
        return dict(
            fitted=sum(p.numel() for p in self.parameters() if p.requires_grad),
            scalars=sum(v.numel() for v in self.state_dict().values()),
            bytes=sum(v.numel() * v.element_size() for v in self.state_dict().values()),
        )


class Attached:
    """No copy of the language model. The shared rotary/KV path sees local ink as one step."""

    hidden = Writer.hidden

    def __init__(self, base, registers):
        self.body = base
        a = base.shape
        self.shape = replace(a, choices=a.choices + CAP, rows=a.rows + CAP)
        self.cosine, self.sine, self.layers = base.cosine, base.sine, base.layers
        self.output = base.output
        self.x, self.y, self.bias = registers()

    def embedding(self, ids):
        r = ids - self.body.shape.choices
        here = (r >= 0) & (r < CAP)
        normal = torch.where(r >= CAP, ids - CAP, ids)
        original = self.body.embedding(normal.masked_fill(here, 0))
        local = F.embedding(r.masked_fill(~here, 0), self.x).to(original.dtype)
        return torch.where(here.unsqueeze(-1), local, original)

    def head(self, h):
        old = self.body.head(h).float()
        added = F.linear(h.float(), self.y, self.bias)
        return torch.cat((old, added), -1)

    def teach(self, ids, locations, count):
        h, _ = self.hidden(ids)
        rows = h.flatten(0, 1).index_select(0, locations)
        v = self.head(rows)
        owners = locations.div(ids.shape[1], rounding_mode="floor")
        used = count.index_select(0, owners)
        allowed = torch.arange(CAP, device=ids.device)[None, :] < used[:, None]
        n = self.body.shape.choices
        return torch.cat([v[:, :n], v[:, n:].masked_fill(~allowed, -torch.inf)], -1)
