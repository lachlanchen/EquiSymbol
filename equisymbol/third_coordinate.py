"""One extra shared visual coordinate, normalized over the entire character table."""

import math

import torch
from torch import nn
from . import paired_type as parent, visual_grid as g


def signs(n):
    """Sylvester matrix with natural binary column order."""
    if n < 1 or n & (n - 1):
        raise ValueError("The number of rows must be a power of two")
    x = torch.ones(1, 1)
    while x.shape[0] < n:
        x = torch.cat([torch.cat([x, x], 1), torch.cat([x, -x], 1)])
    return x


class Coordinate(parent.Refinement):
    def __init__(self, arm, dim=parent.enc.DIM):
        if arm not in ("row", "cross"):
            raise ValueError("Use a shared row or a crossed coordinate")
        super().__init__("pair", dim)
        self.arm = arm
        self.contrast = nn.Linear(dim, g.ROWS - 1)
        nn.init.zeros_(self.contrast.weight)
        nn.init.zeros_(self.contrast.bias)
        H = signs(g.ROWS)
        assert g.COLS <= g.ROWS
        self.register_buffer("rows", H, persistent=False)
        Q = H[: g.COLS].clone()
        if arm == "row":
            Q.fill_(1)
        self.register_buffer("columns", Q, persistent=False)
        self.register_buffer(
            "addresses", self.code(torch.arange(g.N)), persistent=False
        )

    def code(self, slots):
        row = slots // g.COLS
        return row if self.arm == "row" else row ^ (slots % g.COLS)

    def moments(self, h):
        """The character gate and both initial coordinates follow Pair.

        The third coordinate multiplies relative masses. Center it at the
        initial constant so Z and its logarithm start at one and zero exactly.
        """
        raw = self.layer(h)
        a, b = raw.split((g.ROWS - 1, g.COLS - 1), dim=-1)
        x = parent.normalized(parent.F.linear(a, self.u))
        y = parent.normalized(parent.F.linear(b, self.v))
        # Never contract a signed transform in the input autocast dtype.
        with torch.autocast(h.device.type, enabled=False):
            r = parent.F.linear(self.contrast(h.to(x.dtype)), self.u)
            factor = 1.0 + 31.0 * torch.sigmoid(r - math.log(31.0))
            shift = factor / (1 + 31 / 32) - 1
            dot = (x.exp() @ self.rows) * (y.exp() @ self.columns)
            centered = (dot * (shift @ self.rows)).sum(-1, keepdim=True) / g.ROWS
            return x, y, torch.log1p(shift), torch.log1p(centered)

    def chosen(self, h, slots):
        x, y, log_f, log_z = self.moments(h)
        return (
            x.gather(-1, slots // g.COLS)
            + y.gather(-1, slots % g.COLS)
            + log_f.gather(-1, self.code(slots))
            - log_z
        )

    def axes(self, h):
        """The legacy search compares all extension signs only at eligible frames."""
        x, y, log_f, log_z = self.moments(h)
        joint = (x.unsqueeze(-1) + y.unsqueeze(-2)).flatten(-2)
        return (joint + log_f.index_select(-1, self.addresses) - log_z,)


class Eye(parent.Eye):
    def __init__(self, arm):
        super().__init__("pair")
        if arm in ("row", "cross"):
            self.refine = Coordinate(arm)
        elif arm not in ("hands", "repeat", "cover"):
            raise ValueError(arm)
