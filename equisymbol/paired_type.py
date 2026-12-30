"""Refine the existing literal event with two image coordinates or one full table."""

import torch
from torch import nn
from torch.nn import functional as F

from . import line_encoder as enc, visual_grid as g


def normalized(y):
    # Use double in independent gradient checks, float for training and deployment.
    return y.log_softmax(
        -1, dtype=torch.float64 if y.dtype == torch.float64 else torch.float32
    )


class Refinement(nn.Module):
    def __init__(self, arm, dim=enc.DIM):
        super().__init__()
        self.arm = arm
        if arm == "pair":
            self.layer = nn.Linear(dim, g.ROWS + g.COLS - 2)
            self.register_buffer("u", enc.basis(g.ROWS).float(), persistent=False)
            self.register_buffer("v", enc.basis(g.COLS).float(), persistent=False)
        elif arm == "table":
            self.layer = nn.Linear(dim, g.N)
        else:
            raise ValueError("Use pair or table")

    def axes(self, h):
        raw = self.layer(h)
        if self.arm == "table":
            return (normalized(raw),)
        x, y = raw.split((g.ROWS - 1, g.COLS - 1), dim=-1)
        return normalized(F.linear(x, self.u)), normalized(F.linear(y, self.v))

    def dense(self, h):
        a = self.axes(h)
        if len(a) == 1:
            return a[0]
        return (a[0].unsqueeze(-1) + a[1].unsqueeze(-2)).flatten(-2)

    def chosen(self, h, slots):
        """Return only the requested *joint* log probabilities."""
        axes = self.axes(h)
        if len(axes) == 1:
            return axes[0].gather(-1, slots)
        x = axes[0].gather(-1, slots // g.COLS)
        y = axes[1].gather(-1, slots % g.COLS)
        return x + y


def joint_choice(coarse, h, law):
    """Match a full first maximum, including ties introduced by adding the gate."""
    root, location = coarse[..., : g.EXT].max(-1)
    gate = coarse[..., g.EXT]
    needed = gate > root
    keep = torch.nonzero(needed.flatten()).flatten()
    if not keep.numel():
        return root, location
    selected = h.reshape(-1, h.shape[-1]).index_select(0, keep)
    branch = gate.flatten().index_select(0, keep)
    if law.arm == "pair":
        a, b = law.axes(selected)
        # Scalar addition is nondecreasing, so in this order the first optimal
        # row competes against its own best column, even for rounded ties.
        maximum_i = branch[:, None] + (a + b.max(-1, keepdim=True).values)
        i = maximum_i.argmax(-1)
        expanded = branch[:, None] + (a.gather(-1, i[:, None]) + b)
        mass, j = expanded.max(-1)
        k = i * g.COLS + j
    else:
        axes = law.axes(selected)[0]
        mass, k = (branch[:, None] + axes).max(-1)
    top = root.flatten().index_select(0, keep)
    right = mass > top
    old = location.flatten().index_select(0, keep)
    location = location.flatten().index_copy(
        0, keep, torch.where(right, k + g.EXT, old)
    )
    updated = root.flatten().index_copy(0, keep, torch.where(right, mass, top))
    return updated.reshape(gate.shape), location.reshape(gate.shape)


class Eye(enc.Eye):
    def __init__(self, arm):
        super().__init__()
        self.refine = Refinement(arm)

    def read(self, x):
        h = self.context(self.scan(x))
        return normalized(self.score(h)), h

    def full(self, x):
        p, h = self.read(x)
        return torch.cat([p[..., : g.EXT], p[..., g.EXT :] + self.refine.dense(h)], -1)

    def forward(self, x):
        p, h = self.read(x)
        return joint_choice(p, h, self.refine)
