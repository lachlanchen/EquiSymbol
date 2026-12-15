"""Transfer the *change* a question makes at each position of a visible carrier.

The teacher can split an ink mark across several pieces or give one
piece to many marks. Its coordinates end at the training interface.
Only the reader and its original answer path are used for inference.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import prediction as local

MODES = ("hidden", "moved", "detached", "visible")
WIDTH = 64
BASIS = 20261230


@dataclass(frozen=True)
class Link:
    """One sparse token-to-mark map. All token and mark indices start at zero."""

    pieces: tuple[int, ...]
    marks: tuple[int, ...]
    width: int
    entries: int

    @classmethod
    def of(cls, n, intervals):
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise ValueError("Expected a nonempty carrier")
        p, m = [], []
        entries = 0
        for i, (a, b) in enumerate(intervals):
            if (
                not isinstance(a, int)
                or isinstance(a, bool)
                or not isinstance(b, int)
                or isinstance(b, bool)
                or not 0 <= a <= b <= n
            ):
                raise ValueError("Offset outside carrier")
            entries += 1
            p.extend([i] * (b - a))
            m.extend(range(a, b))
        return cls(tuple(p), tuple(m), n, entries)

    def matrix(self, device="cpu"):
        """Reference pullback. Missing marks remain zero with zero weight."""
        z = torch.zeros(self.width, self.entries, device=device, dtype=torch.float)
        z[list(self.marks), list(self.pieces)] = 1
        return z / z.sum(dim=1, keepdim=True).clamp_min(1)


def projection(width=1024, k=WIDTH, seed=BASIS):
    """Signed, randomly subsampled Walsh rows, orthonormal up to floating point."""
    if width <= 0 or width & (width - 1) or not 1 <= k <= width:
        raise ValueError("Invalid projection dimensions")
    rng = np.random.Generator(np.random.PCG64(seed))
    h = np.array([[1]], np.float32)
    while len(h) < width:
        h = np.block([[h, h], [h, -h]])
    rows = rng.permutation(width)[:k]
    sign = 1 - 2 * rng.integers(0, 2, width)
    return torch.from_numpy((h[rows, :] * sign / np.sqrt(width)).T.astype(np.float32, order="C"))


def centered(states, valid, basis):
    """Per-mark arithmetic centering *before* unit normalization."""
    if (
        states.ndim != 3
        or states.shape[:2] != valid.shape
        or valid.dtype != torch.bool
        or states.size(2) != basis.size(0)
        or basis.ndim != 2
    ):
        raise ValueError("Incompatible carrier, mask or projection")
    hide = ~valid.unsqueeze(-1)
    x = states.float().masked_fill(hide, 0.0)
    mean = x.sum(1, keepdim=True) / valid.sum(1).clamp_min(1)[:, None, None]
    y = (x - mean).masked_fill(hide, 0.0) @ basis.float()
    return F.normalize(y, dim=-1, eps=1.0e-12)


@torch.no_grad()
def transfer(full, erased, links, start, basis):
    """Batched, ragged pullback from two teacher passes to the same physical slots.

    Accumulate duplicate subpieces before centering. Right padding and every
    non-passage token are excluded. 'start' is a list of passage token offsets.
    """
    if (
        not links
        or len(links) != len(start)
        or full.ndim != 3
        or full.shape != erased.shape
        or len(full) != len(links)
    ):
        raise ValueError("One link per pair required")
    b, w, d = full.shape
    n = max(q.width for q in links)
    left, right = [], []
    for i, (link, u) in enumerate(zip(links, start, strict=True)):
        if not 0 <= u <= w - link.entries:
            raise ValueError("Misplaced teacher passage")
        left.extend(i * w + u + j for j in link.pieces)
        right.extend(i * n + j for j in link.marks)

    def index(a):
        return torch.tensor(a, dtype=torch.long, device=full.device)

    from_token, to_slot = index(left), index(right)
    delta = (full.float() - erased.float()).reshape(-1, d)
    summed = delta.new_zeros((b * n, d)).index_add_(0, to_slot, delta.index_select(0, from_token))
    count = delta.new_zeros(b * n).index_add_(0, to_slot, delta.new_ones(len(right)))
    pulled = (summed / count[:, None].clamp_min(1)).view(b, n, d)
    return centered(pulled, count.view(b, n) > 0, basis)


def match(views):
    """Ignore uncovered or zero-effect sites, including after displacement."""
    pred, z, other, hidden = views
    if (
        pred.shape != z.shape
        or z.shape != other.shape
        or hidden.shape != pred.shape[:2]
        or hidden.dtype != torch.bool
    ):
        raise ValueError("Missing aligned predictions")

    def score(x):
        masks = hidden & x.float().square().sum(-1).gt(0)
        p = local.cosine(pred, x.detach()).masked_fill(~masks, 0.0)
        return p.sum(), masks.sum()

    total, n = score(z)
    with torch.no_grad():
        alt, m = score(other)
        note = torch.stack([n.double(), total.double(), m.double(), alt.double(), hidden.sum().double()])
    # A constant zero is correct for a batch with no supervised positions.
    return (n - total) / n.clamp_min(1), note


class Mentor(nn.Module):
    """Disposable head accepting mark-aligned tensors from any state encoder."""

    def __init__(self, reader):
        super().__init__()
        self.reader = reader
        d = reader.field.shape.output
        self.head = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, WIDTH)
        )

    def forward(self, page, bank, mask, target, mode):
        if mode not in MODES or target.shape != (*mask.shape, WIDTH) or mask.shape != page.source.shape:
            raise ValueError("Need a state at every training address")
        if mask.dtype != torch.bool:
            raise TypeError("Mask must be boolean")
        pos = torch.arange(mask.size(1), device=mask.device)[None]
        ok = (pos >= page.sizes[:, 0:1]) & (pos < page.sizes.sum(1, keepdim=True))
        torch._assert_async((~mask | ok).all(), "Sites outside passage")
        z = target.detach().masked_fill(~ok[..., None], 0)
        moved = local.displace(z, page.sizes)
        if mode == "moved":
            z, moved = moved, z
        if mode == "visible":
            states = self.reader.states(page, bank)
        else:
            states = local.masked_states(self.reader, page, bank, mask)
            if mode == "detached":
                states = states.detach() + states * 0
        return local.Views(self.head(states), z, moved, mask)
