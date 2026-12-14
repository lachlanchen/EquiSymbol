"""Read every position inside a proposed quotation, in one pair of offset scans.

All indexing is on the visual stream. Internal intervals [s, s+d] are
inclusive. The public Folio API retains half-open original glyph coordinates.
"""

from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F
from .stream_glance import Selector, RANK
from .stream_image_pointer import joint, INTERVAL

W = INTERVAL
SEED = 834821
ARMS = ("teach", "vote")


def scans(left, right):
    """Two sums per [start, distance]. Out-of-range entries are ignored downstream."""
    if left.ndim != 3 or left.shape != right.shape or min(left.shape) < 1:
        raise ValueError("Require two matching (batch, glyph, distance) fields")
    n, t, w = left.shape
    x = torch.arange(t, device=left.device)[:, None]
    k = torch.arange(w, device=left.device)[None, :]
    after = (x + k).clamp_max(t - 1).expand(n, t, w)
    before = (x - k).clamp_min(0).expand(n, t, w)
    a = left.gather(1, after).cumsum(2)
    b = right.gather(1, before).cumsum(2)
    return a + b.gather(1, after)


def fields(projection, width=W):
    """Per-glyph log evidence. Accumulate bfloat16 and half activations in float32."""
    if (
        projection.ndim != 3
        or projection.shape[-1] != 1 + 2 * width
        or width <= 0
        or not projection.is_floating_point()
    ):
        raise ValueError("One membership score and two complete distance laws required")
    if projection.dtype in (torch.float16, torch.bfloat16):
        projection = projection.float()
    b, a, z = projection.split((1, width, width), -1)
    return b, F.log_softmax(a, -1), F.log_softmax(z, -1)


def evidence(b, left, right):
    """Support relative to a pair of independent uniform offsets."""
    w = left.size(-1)
    length = torch.arange(1, w + 1, device=b.device, dtype=left.dtype)
    return (scans(left + b, right) / length + 2 * math.log(w)).flatten(1)


def auxiliary(b, left, right, sizes, labels):
    """Average the loss over true positions, *within* each target interval first.

    Only actual intervals need a local loss. This sparse gather costs
    O(N*K*W) at K acceptable locations, with no dense target volume.
    """
    n, t, w = left.shape
    if (
        labels.ndim != 2
        or labels.size(0) != n
        or not labels.size(1)
        or labels.dtype not in (torch.int32, torch.int64)
        or sizes.shape != (n, 2)
    ):
        raise ValueError("Expected lengths and a padded set of target intervals")
    q = sizes[:, :1]
    total = sizes.sum(1, keepdim=True)
    keep = labels >= 0
    first = labels.long().clamp_min(0) // w
    last = labels.long().clamp_min(0) % w
    ok = (labels == -1) | ((first >= q) & (first + last < total))
    torch._assert_async(
        (ok.all() & keep.any(1).all() & (sizes > 0).all() & (total <= t).all()),
        "Missing or invalid target interval",
    )
    offsets = torch.arange(w, device=left.device)
    rows = torch.arange(n, device=left.device)[:, None, None]
    good = keep[..., None] & (offsets <= last[..., None])
    i = (first[..., None] + offsets).masked_fill(~good, 0)
    j = (last[..., None] - offsets).masked_fill(~good, 0)
    logp = left[rows, i, offsets] + right[rows, i, j]
    benefit = F.softplus(-b[rows, i, 0]) - 0.5 * logp
    positive = benefit.masked_fill(~good, 0).sum(-1) / (last + 1)
    x = torch.arange(t, device=left.device)[None, :]
    valid = (x >= q) & (x < total)
    penalty = F.softplus(b[..., 0]).masked_fill(~valid, 0).sum(-1) / sizes[:, 1]
    return positive.sum(-1) / keep.sum(-1) + penalty


class Votes(nn.Module):
    def __init__(self, parent):
        super().__init__()
        if not isinstance(parent, Selector) or parent.arm != "shift" or parent.field.shape.output != 64:
            raise ValueError("Use an intact shifted visual reader")
        self.reader = parent
        self.arm = parent.arm
        device = parent.length.device
        # Only seed a private CPU stream. Do not advance the caller's CPU or GPU generators.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(SEED)
            self.vote = nn.Linear(64, 1 + 2 * W, device="cpu")
            nn.init.normal_(self.vote.weight, std=0.02)
            nn.init.zeros_(self.vote.bias)
        self.vote.to(device=device, dtype=parent.length.dtype)

    def endpoints(self, h, sizes):
        first, last, a, z = self.reader.ends(h).split((1, 1, RANK, RANK), -1)
        return joint(first[..., 0], last[..., 0], a, z, self.reader.length, sizes[:, 0], sizes.sum(-1))

    def predict_both(self, page, bank):
        h = self.reader.states(page, bank)
        ends = self.endpoints(h, page.sizes)
        return ends, ends + 0.5 * evidence(*fields(self.vote(h)))

    def forward(self, page, bank):
        return self.predict_both(page, bank)[1]

    def supervise(self, page, bank, labels, arm):
        if arm not in ARMS:
            raise ValueError("No such interior intervention")
        h = self.reader.states(page, bank)
        ends = self.endpoints(h, page.sizes)
        local = fields(self.vote(h))
        logits = ends + 0.5 * evidence(*local) if arm == "vote" else ends
        return logits, auxiliary(*local, page.sizes, labels)
