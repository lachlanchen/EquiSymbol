"""A reader over ordered triples of glyphs, with optional access to words.

The optical path is a function of (question length, text length,
visual observations, visual agreements) alone. It never receives the
word segmentation or the teacher's indices. The last group in each
field can contain one or two marks. No group spans the separator.
"""

from __future__ import annotations

from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F

from .phrase_reader import D, LOCAL, Reader as Phrases, Field

STRIDE = 3


class Grid(NamedTuple):
    owner: torch.Tensor
    active: torch.Tensor
    indices: torch.Tensor
    valid: torch.Tensor
    roles: torch.Tensor
    marks: torch.Tensor


def tile(sizes, width):
    """Two fields, independent partial groups. Space for CLS and three separators."""
    device = sizes.device
    length = sizes.long()
    groups = (length + STRIDE - 1) // STRIDE
    boundary = groups[:, :1] + 1
    last = groups.sum(1, keepdim=True) + 3
    # ceil(a/3)+ceil(b/3)<=ceil((a+b)/3)+1
    slots = (width + STRIDE - 1) // STRIDE + 5
    at = torch.arange(width, device=device)[None, :]
    q = length[:, :1]
    end = length.sum(1, keepdim=True)
    active = at < end
    question = at < q
    local = torch.where(question, at, at - q)
    owner = torch.where(question, 1 + at // STRIDE, boundary + 2 + local // STRIDE)
    owner = owner.masked_fill(~active, 0)
    marks = (
        owner
        | ((local % STRIDE == 0).long() << 10)
        | (((local % STRIDE == STRIDE - 1) | (at + 1 == q) | (at + 1 == end)).long() << 11)
        | ((local == 0).long() << 12)
        | (((at + 1 == q) | (at + 1 == end)).long() << 13)
    ).masked_fill(~active, 0)
    j = torch.arange(slots, device=device)[None, :]
    left = (j >= 1) & (j < boundary)
    right = (j >= boundary + 2) & (j < last)
    role = torch.where(left | right, 3, 2).masked_fill(j == 0, 0).masked_fill(j > last, 1)
    first = torch.where(left, (j - 1) * STRIDE, q + (j - boundary - 2) * STRIDE)
    raw = first[..., None] + torch.arange(STRIDE, device=device)
    allowed = (left | right)[..., None] & (raw < torch.where(left, q, end)[..., None])
    return Grid(owner, active, raw.masked_fill(~allowed, 0), allowed, role, marks)


def gather(x, g):
    """Ordered, zero-padded triples. The arguments describe a physical grid."""
    b, n, _ = g.indices.shape
    indices = g.indices.view(b, n * STRIDE, 1).expand(-1, -1, x.size(-1))
    y = x.gather(1, indices).view(b, n, STRIDE, x.size(-1))
    return y.masked_fill(~g.valid.unsqueeze(-1), 0)


class Triples(nn.Module):
    def __init__(self):
        super().__init__()
        self.roles = nn.Parameter(torch.zeros(4, D))
        self.group = nn.Sequential(
            nn.LayerNorm(STRIDE * LOCAL),
            nn.Linear(STRIDE * LOCAL, D),
            nn.GELU(),
            nn.Linear(D, D, bias=False),
        )
        nn.init.normal_(self.group[-1].weight, std=0.005)

    def forward(self, cells, g):
        parts = gather(cells, g)
        offset = self.group(parts.flatten(2))
        return F.embedding(g.roles, self.roles) + offset.masked_fill(
            (g.roles != 3).unsqueeze(-1), 0
        ), parts.sum(2)


class Reader(Phrases):
    """Both pathways use exactly the same six global layers and interval scorer."""

    def __init__(self, count=None, *, train_projection=False):
        super().__init__(count if count is not None else 6)
        if count is None:
            del self.book
        self.triples = Triples()
        if train_projection:
            self.predict = nn.Linear(D, D, bias=False)
            nn.init.zeros_(self.predict.weight)

    @torch.no_grad()
    def start_from(self, trained):
        miss = self.load_state_dict(trained, strict=False)
        if miss.unexpected_keys or set(miss.missing_keys) != {
            k for k in self.state_dict() if k.startswith(("triples.", "predict."))
        }:
            raise ValueError("Incorrect lexical parent")
        self.triples.roles.copy_(self.book.special[:4])
        return self

    def states(self, optics, layout, sizes, grid):
        f = Field(grid.roles, grid.marks, optics, layout, sizes)
        owner, active, cells = self.features(f)
        code, total = self.triples(cells, grid)
        ix = torch.arange(code.size(1), device=code.device)
        z = self.dropout(self.start(code + self.sequence[ix] + self.fuse(total)))
        visible = (grid.roles != 1)[:, None, None, :]
        for layer in self.layers:
            z = layer(z, visible)
        return self.pick(f, z, cells, owner, active), z

    def images(self, optics, layout, sizes):
        g = tile(sizes, optics.size(1))
        return self.states(optics, layout, sizes, g)[0]

    def forward(self, field, blend=0.0):
        if not hasattr(self, "book"):
            if blend != 0:
                raise ValueError("No auxiliary blocks")
            return self.images(field.optics, field.layout, field.sizes)
        return super().forward(field, blend)

    def inventory(self):
        if hasattr(self, "predict"):
            raise ValueError("Drop the training-only predictor before inference")
        modules = {k: sum(p.numel() for p in m.parameters()) for k, m in self.named_children()}
        modules["sequence"] = self.sequence.numel()
        assert sum(modules.values()) == sum(p.numel() for p in self.parameters())
        return dict(
            floating=sum(modules.values()),
            assignments=self.book.codes.numel() if hasattr(self, "book") else 0,
            groups=modules,
        )
