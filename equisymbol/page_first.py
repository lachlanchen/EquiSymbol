"""A query-independent visual memory and a late question-conditioned read.

The working vocabulary groups observations. Decisions are still made over
the original glyph locations, including unknown pictures. See page-first/.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import NamedTuple

import torch

from .phrase_reader import Reader as Backbone, Field, LOCAL


class Reading(NamedTuple):
    scores: torch.Tensor
    store: torch.Tensor
    joint: torch.Tensor


@dataclass(frozen=True)
class Memory:
    """One side only. No match features from a particular request."""

    h: torch.Tensor
    visual: torch.Tensor


def pool(owner, features, n):
    out = torch.zeros((owner.shape[0], n, LOCAL), device=features.device, dtype=torch.float32)
    return out.scatter_add_(1, owner[..., None].expand_as(features), features.float())


def split(words):
    """Use the two explicit delimiters, even for a virtual leading space.

    The first physical mark need not own the first run of its passage.
    A separately segmented virtual prefix can precede it.
    """
    return (words == 2).to(torch.int32).argmax(1, keepdim=True) + 1


def independent(field):
    geometry = field.layout.clone()
    geometry[:, :, 8:] = 0
    return field._replace(layout=geometry)


class Reader(Backbone):
    def __init__(self, count, *, joint=False):
        super().__init__(count)
        del self.layers[3]
        self.joint = joint

    @torch.no_grad()
    def inherit(self, reference):
        if len(reference.layers) != 6 or len(reference.extra):
            raise ValueError("Initialize from a single six-block reader")
        initial = {k: v for k, v in reference.state_dict().items() if not k.startswith("layers.")}
        missing, unexpected = self.load_state_dict(initial, strict=False)
        if unexpected or not all(k.startswith(("layers.", "predict.")) for k in missing):
            raise ValueError("Incompatible reader")
        for layer, i in zip(self.layers, (0, 1, 2, 4, 5), strict=True):
            layer.load_state_dict(reference.layers[i].state_dict(), strict=True)
        return self

    def encode(self, words, local, positions, allowed):
        vectors = self.book(words) + self.sequence[positions.clamp(0, 511)] + self.fuse(local)
        hidden = self.dropout(self.start(vectors))
        for i in range(3):
            hidden = self.layers[i](hidden, allowed)
        return hidden

    def decide(self, field, owner, valid, cells, early, initial):
        n = field.words.size(1)
        h = early
        if not self.joint:
            # Late evidence is the change in cell features from revealing
            # the match channels, with no new inference parameters.
            h = h + self.fuse(pool(owner, cells - initial, n))
        valid_keys = (field.words != 1)[:, None, None, :]
        for i in range(3, 5):
            h = self.layers[i](h, valid_keys)
        scores = self.pick(field, h, cells, owner, valid)
        return Reading(scores, early, h)

    def states(self, field: Field):
        owner, valid, cells = self.features(field)
        words = field.words.long()
        n = words.size(1)
        positions = torch.arange(n, device=words.device)[None, :]
        mask = (words != 1)[:, None, None, :]
        initial = cells
        if not self.joint:
            start = split(words)
            side = positions >= start
            mask = mask & (side[:, None, :, None] == side[:, None, None, :])
            words = words.masked_fill(positions == start, 0)
            positions = torch.where(side, positions - start, positions)
            initial = self.features(independent(field))[2]
        source = self.encode(words, pool(owner, initial, n), positions, mask)
        return self.decide(field, owner, valid, cells, source, initial)

    def forward(self, field):
        return self.states(field).scores

    def retain(self, words, marks, optics, layout, *, question):
        """Encode one unpadded sequence including its two delimiters.

        Marks have side-local run addresses (starting at one). No caller
        needs to supply another side's length, membership or geometry.
        """
        if self.joint or self.training:
            raise ValueError("Use a frozen page-first reader")
        n = words.size(1)
        t = marks.size(1)
        lengths = (t, 0) if question else (0, t)
        sizes = words.new_tensor([lengths], dtype=torch.long)
        owner, _, cells = self.features(independent(Field(words, marks, optics, layout, sizes)))
        position = torch.arange(n, device=words.device)[None]
        live = (words != 1)[:, None, None, :]
        hidden = self.encode(words.long(), pool(owner, cells, n), position, live)
        return Memory(hidden, cells)

    def read_memory(self, field, prompt, passage):
        """The two caches feed the original visual evidence to the same decision."""
        if self.joint or self.training:
            raise ValueError("Use a frozen page-first reader")
        owner, valid, cells = self.features(field)
        hidden = torch.cat((prompt.h, passage.h), dim=1)
        previous = torch.cat((prompt.visual, passage.visual), dim=1)
        if hidden.size(1) != field.words.size(1) or previous.shape != cells.shape:
            raise ValueError("Unaligned memory")
        return self.decide(field, owner, valid, cells, hidden, previous).scores
