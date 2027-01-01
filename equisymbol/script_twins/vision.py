"""A masked binary branch within an existing product alphabet."""

from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

from equisymbol import visual_grid as g, paired_type as pair, line_encoder as enc


class Branch(pair.Refinement):
    def __init__(self, split):
        super().__init__("pair")
        mask = torch.as_tensor(split, dtype=torch.bool)
        if mask.shape != (g.N,):
            raise ValueError("One membership bit per product address is required")
        self.register_buffer("split", mask, persistent=False)
        self.style = nn.Linear(enc.DIM, 1)
        with torch.no_grad():
            nn.init.zeros_(self.style.weight)
            self.style.bias.fill_(-1.5)

    def log_forms(self, h):
        value = self.style(h)
        if value.dtype in (torch.bfloat16, torch.float16):
            value = value.float()
        return F.logsigmoid(torch.cat([-value, value], -1))

    def chosen(self, h, slots):
        # Existence of the requested forms is checked once, when encoding the labels.
        base = slots % g.N
        roots = super().chosen(h, base)
        terms = self.log_forms(h).gather(-1, slots // g.N)
        return roots + terms.masked_fill(~self.split[base], 0)

    def dense(self, h):
        p = super().dense(h)
        q = self.log_forms(h)
        plain = p + torch.where(self.split, q[..., 0, None], 0.0)
        twin = (p + q[..., 1, None]).masked_fill(~self.split, -torch.inf)
        return torch.cat((plain, twin), -1)

    def branch_max(self, h):
        """Full chunked comparison for diagnostics. The release uses a smaller search."""
        parts = []
        for rows in h.split(256):
            top, key = self.dense(rows).max(-1)
            parts.append((top, key))
        return tuple(torch.cat(v) for v in zip(*parts))


class Eye(pair.Eye):
    def __init__(self, split):
        enc.Eye.__init__(self)
        self.refine = Branch(split)

    def forward(self, x):
        p, h = self.read(x)
        score, label = p[..., : g.EXT].max(-1)
        gate = p[..., g.EXT].flatten()
        pos = torch.nonzero(gate > score.flatten()).flatten()
        if not pos.numel():
            return score, label
        values, keys = self.refine.branch_max(h.flatten(0, 1).index_select(0, pos))
        cand = gate.index_select(0, pos) + values
        old = score.flatten().index_select(0, pos)
        winner = torch.where(
            cand > old, keys + g.EXT, label.flatten().index_select(0, pos)
        )
        return (
            score.flatten().index_copy(0, pos, torch.maximum(old, cand)).view_as(score),
            label.flatten().index_copy(0, pos, winner).view_as(label),
        )
