"""Visual interval reader with twelve, or four retained, contextual blocks.

The two sizes share the same visual vocabulary and interval head. The
deployment path has no target encoder and performs no feature prediction.
"""

from __future__ import annotations

from itertools import chain

import torch
from torch import nn

from .phrase_reader import Reader, LOCAL


class EvidenceReader(Reader):
    """Group consecutive layers in threes; retain the leading one in each group."""

    def __init__(self, count, depth=4, *, fade=False):
        if depth not in (4, 12) or (depth != 4 and fade):
            raise ValueError("Expected a teacher or a short reader")
        super().__init__(count, twelve=fade or depth == 12)
        if depth == 12 or fade:
            layers = list(chain.from_iterable(zip(self.layers, self.extra, strict=True)))
            keep = list(range(0, 12, 3)) if fade else list(range(12))
            self.layers = nn.ModuleList(layers[i] for i in keep)
            self.extra = nn.ModuleList(layer for i, layer in enumerate(layers) if i not in keep)
        else:
            self.layers = self.layers[:4]
        assert len(self.layers) == depth and len(self.extra) == (8 if fade else 0)

    @torch.no_grad()
    def inherit(self, teacher):
        """Transfer all 12 actual layers before any optimizer state exists."""
        if len(teacher.layers) == 6 and len(teacher.extra) == 6:
            blocks = list(chain.from_iterable(zip(teacher.layers, teacher.extra, strict=True)))
        elif len(teacher.layers) == 12 and not teacher.extra:
            blocks = list(teacher.layers)
        else:
            raise ValueError("Require all twelve blocks")
        order = []
        if len(self.layers) == 12:
            order = list(self.layers)
        elif len(self.extra) == 8:
            for i, layer in enumerate(self.layers):
                order.extend((layer, self.extra[i * 2], self.extra[i * 2 + 1]))
        else:
            raise ValueError("Cannot silently discard active training blocks")
        for dst, src in zip(order, blocks, strict=True):
            dst.load_state_dict(src.state_dict())
        other = {
            k: t for k, t in teacher.state_dict().items() if not k.startswith(("layers.", "extra."))
        }
        missing, unexpected = self.load_state_dict(other, strict=False)
        assert all(k.startswith(("layers.", "extra.")) for k in missing) and not unexpected
        return self

    def context(self, field, owner, cells, blend):
        if not blend:
            return super().context(field, owner, cells, 0)
        if len(self.extra) != 8 or not 0 < blend <= 1:
            raise ValueError("Only the training student can use a fading block")
        words = field.words.long()
        b, p = words.shape
        total = torch.zeros((b, p, LOCAL), device=cells.device, dtype=torch.float32)
        total.scatter_add_(1, owner[..., None].expand(-1, -1, LOCAL), cells.float())
        pos = torch.arange(p, device=cells.device).clamp_max(511)
        x = self.dropout(self.start(self.book(words) + self.sequence[pos] + self.fuse(total)))
        keep = (words != 1)[:, None, None, :]
        for i, layer in enumerate(self.layers):
            x = layer(x, keep)
            for j in (2 * i, 2 * i + 1):
                y = self.extra[j](x, keep)
                x = y if blend == 1 else torch.lerp(x, y, blend)
        return x

    @torch.no_grad()
    def targets(self, field):
        """Frozen teacher. The features are physically local, prior to neighbor mixing."""
        if self.training or len(self.layers) != 12:
            raise ValueError("Use the full frozen inference model")
        owner, active, cells = self.features(field)
        x = self.context(field, owner, cells, 0)
        semantic = self.pick.state(x).gather(1, owner[..., None].expand(-1, -1, LOCAL))
        locations = self.pick.normal(semantic + cells).masked_fill(~active[..., None], 0)
        return self.pick(field, x, cells, owner, active), locations.float()
