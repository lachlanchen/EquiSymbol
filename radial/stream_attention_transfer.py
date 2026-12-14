"""Locate an answering interval from ink, order, and physical repeats.

No vocabulary, teacher tensors or predicted names enter the selector.
"""

from __future__ import annotations
import numpy as np
import torch
from torch import nn
from .stream_image_pointer import Page, Pointer, joint, DIM, INTERACTION, CELLS
from .stream_pointer_vision import pairs, LENGTH

COLUMNS = (*range(16, 24), *range(28, 38))
SIDE = len(COLUMNS)
ARMS = ("alone", "native", "partner", "shifted")


def visual(page):
    """Remove every teacher measurement and all estimated reading channels."""
    if page.layout.size(-1) != 48:
        raise ValueError("Require a complete legacy observation")
    position = page.layout[..., 16:24]
    repeated = page.layout[..., 28:38]
    return Page(page.source, torch.cat((position, repeated), -1), None, page.sizes)


def positions(index, question):
    """Rebuild the 18 retained channels with no call to a character classifier."""
    if index.ndim != 1 or not 0 < question < len(index) or index.min() < 1:
        raise ValueError("Nonempty question and article required")
    columns = np.empty((len(index), SIDE), np.uint8)
    for split, flag in ((columns[:question], 255), (columns[question:], 0)):
        k = len(split)
        t = np.arange(k)
        split[:, 0] = flag
        split[:, 1] = 255 * (t == 0)
        split[:, 2] = 255 * (t == k - 1)
        split[:, 3] = np.rint(255 * t / max(1, k - 1))
        split[:, 4] = np.rint(255 / np.sqrt(t + 1))
        split[:, 5] = np.rint(255 / np.sqrt(k - t))
        split[:, 6] = round(255 * k / 1024)
        split[:, 7] = 255 * (t % LENGTH == 0)
    columns[:, 8:] = 255 * pairs(index, question)
    return columns


class Selector(Pointer):
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("Unknown training condition")
        super().__init__("image")
        del self.mass
        self.arm = arm
        small = nn.Linear(SIDE, DIM)
        with torch.no_grad():
            small.weight.copy_(self.form.weight[:, COLUMNS])
            small.bias.copy_(self.form.bias)
        self.form = small

    def dimensions(self):
        return dict(stored=sum(p.numel() for p in self.parameters()), glyph=384, observations=SIDE)

    def forward(self, page, bank, *, states=False):
        keys, aux, attention, sizes = page
        b, t = keys.shape
        if (
            attention is not None
            or not 2 <= t <= CELLS
            or aux.shape != (b, t, SIDE)
            or sizes.shape != (b, 2)
        ):
            raise ValueError("Require glyph measurements and positions alone")
        lo = sizes[:, 0]
        n = sizes.sum(-1)
        valid = torch.arange(t, device=keys.device)[None, :] < n[:, None]
        x = self.ink(bank[keys].float() * self.scale) + self.form(aux.float() / 255.0)
        for block in self.context:
            x = block(x, valid, self.rope[:, :t])
        h = self.edges[0](x)
        first, last, q, k = self.edges[1](h).split([1, 1, INTERACTION, INTERACTION], dim=-1)
        spans = joint(first.squeeze(-1), last.squeeze(-1), q, k, self.length, lo, n)
        return (spans, h) if states else spans
