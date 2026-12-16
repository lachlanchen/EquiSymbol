"""Training-only supervision for whole short replies on an arbitrary visual alphabet.

Zero is an empty position. Other classes refer to an exact raster, ordered by
its bytes. Positions are always packed on the left, including when the
response is supervised from its last mark. Nothing here changes inference.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Shapes:
    """A finite set of physical tiles. Labels and Unicode play no role."""

    tiles: tuple[bytes, ...]

    def __post_init__(self):
        if not self.tiles or any(not isinstance(t, bytes) or not t for t in self.tiles):
            raise ValueError("Supply nonempty pixel records")
        if self.tiles != tuple(sorted(set(self.tiles))) or len({len(t) for t in self.tiles}) != 1:
            raise ValueError("Expected distinct byte-sorted pictures of one size")

    @classmethod
    def from_tiles(cls, tiles):
        return cls(tuple(sorted(set(tiles))))

    def pack(self, sequences, slots, *, device=None):
        if isinstance(slots, bool) or not isinstance(slots, int) or slots < 1:
            raise ValueError("Positive number of positions required")
        code = {t: k + 1 for k, t in enumerate(self.tiles)}

        def pack_one(row):
            values = [code.get(t) for t in row]
            if None in values or len(values) > slots:
                raise ValueError("No truncation or unknown pictures in a training label")
            return values + [0] * (slots - len(values))

        rows = [pack_one(row) for row in sequences]
        if not rows:
            raise ValueError("Empty batch")
        return torch.tensor(rows, dtype=torch.long, device=device)


def align(labels, edge, classes):
    """Place the active interval in reading order or reflect about its own center."""
    if edge not in ("first", "last", "isolated"):
        raise ValueError("Unknown alignment")
    if labels.ndim != 2 or labels.dtype != torch.long or labels.numel() == 0:
        raise ValueError("Expected a nonempty int64 batch-by-slot rectangle")
    filled = labels != 0
    length = filled.sum(dim=1, keepdim=True)
    k = torch.arange(labels.size(1), device=labels.device)
    valid = (labels >= 0) & (labels <= classes) & (filled == (k < length))
    torch._assert_async(valid.all(), "Out-of-bank label or internal vacancy")
    if edge == "last":
        # Empty slots remain empty. Do not reveal the width as a feature.
        return labels.gather(1, torch.where(filled, length - 1 - k, k))
    return labels


class Parallel(nn.Module):
    """Predict a whole strip from the state before the first drawing.

    Inputs may be [batch, features] or [batch, time, features]. In the latter
    case the network providing the states must be causal. The caller is
    responsible for checking this on real histories.
    """

    modes = ("isolated", "first", "last")

    def __init__(self, width, slots, classes):
        super().__init__()
        if any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in (width, slots, classes)):
            raise ValueError("Positive width, slot count, and alphabet size required")
        self.slots = slots
        self.classes = classes
        self.map = nn.Linear(width, slots * (classes + 1))
        nn.init.zeros_(self.map.weight)
        nn.init.zeros_(self.map.bias)

    def logits(self, states, *, mode):
        if mode not in self.modes:
            raise ValueError("Unknown alignment")
        if states.ndim == 3 and states.shape[1] > 0:
            states = states[:, 0]
        if states.ndim != 2 or states.size(-1) != self.map.in_features:
            raise ValueError("State geometry mismatch")
        if mode == "isolated":
            states = states.detach()
        return self.map(states).reshape(states.size(0), self.slots, self.classes + 1)

    def forward(self, states, labels, *, mode):
        if labels.shape != (states.shape[0], self.slots):
            raise ValueError("Expected fixed-width labels for every first state")
        scores = self.logits(states, mode=mode)
        y = align(labels, mode, self.classes)
        return F.cross_entropy(scores.flatten(0, 1), y.flatten())
