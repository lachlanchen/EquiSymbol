"""Learn to read an interval of the same visual stream across changes of alphabet.

A cell retains its optical vector and original pixels. The high flag below indicates
a cell outside the run vocabulary. It is unrelated to whether the answer contains
that cell. It can be present on all the distractors and on no answer.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .phrase_reader import D, LOCAL, HEADS, BLOCKS

FLAG = 1 << 14
RANK = 8
ENTRIES = 16 * BLOCKS * D * RANK + LOCAL + D


class LowRank(nn.Module):
    """A trainable change around a frozen map, initialized at exactly zero."""

    def __init__(self, left, right):
        super().__init__()
        self.down = nn.Linear(left, RANK, bias=False)
        self.up = nn.Linear(RANK, right, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, linear, x):
        return linear(x) + self.up(self.down(x))


class Adapt(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = LowRank(D, 3 * D)
        self.out = LowRank(D, D)
        self.up = LowRank(D, 4 * D)
        self.down = LowRank(4 * D, D)

    def forward(self, layer, x, visible):
        b, p, d = x.shape
        q, k, v = self.qkv(layer.qkv, x).view(b, p, 3, HEADS, d // HEADS).permute(2, 0, 3, 1, 4).unbind()
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=visible)
        a = self.out(layer.out, h.transpose(1, 2).reshape(b, p, d))
        y = layer.norm(x + layer.drop(a))
        return layer.norm2(y + layer.drop(self.down(layer.down, F.gelu(self.up(layer.up, y)))))


class Update(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(Adapt() for _ in range(BLOCKS))
        self.cell = nn.Parameter(torch.zeros(LOCAL))
        self.role = nn.Parameter(torch.zeros(D))
        assert sum(p.numel() for p in self.parameters()) == ENTRIES


def signs(field):
    m = field.marks.long()
    t = torch.arange(m.shape[-1], device=m.device)
    return (
        (m & FLAG != 0) & (t[None] >= field.sizes[:, :1]) & (t[None] < field.sizes.sum(-1, keepdim=True))
    )


def evaluate(reader, update, field):
    """Return contextual word states as well as the ordinary, unrestricted span logits."""
    words = field.words.long()
    b, p = words.shape
    owner, active, cells = reader.features(field)
    hidden = signs(field)
    cells = cells + hidden[..., None] * update.cell.to(cells.dtype)
    pooled = torch.zeros((b, p, LOCAL), dtype=torch.float32, device=cells.device)
    pooled.scatter_add_(1, owner[..., None].expand_as(cells), cells.float())
    flags = pooled.new_zeros((b, p)).scatter_add_(1, owner, hidden.float()) > 0
    ticks = torch.arange(p, device=cells.device).clamp_max(511)
    x = reader.book(words) + reader.sequence[ticks] + reader.fuse(pooled)
    x = reader.dropout(reader.start(x + flags[..., None] * update.role))
    keep = (words != 1)[:, None, None, :]
    for layer, adapter in zip(reader.layers, update.layers, strict=True):
        x = adapter(layer, x, keep)
    return x, reader.pick(field, x, cells, owner, active)


class Adapted(nn.Module):
    """Share one complete backbone, even on a mixed stream."""

    def __init__(self, reader, update):
        super().__init__()
        if (
            len(reader.layers) != BLOCKS
            or len(reader.extra)
            or any(p.requires_grad for p in reader.parameters())
        ):
            raise ValueError("The six-block reader must be frozen")
        self.reader = reader
        self.update = update

    @property
    def extra(self):
        return self.reader.extra

    @property
    def book(self):
        return self.reader.book

    def forward(self, field):
        return evaluate(self.reader, self.update, field)[1]


@dataclass(frozen=True)
class Vocabulary:
    base: object

    @property
    def scores(self):
        return self.base.scores

    @property
    def bytes(self):
        return self.base.bytes

    def group(self, keys, sizes):
        group = self.base.group(keys, sizes)
        a = np.asarray(keys)
        pairs = np.asarray(sizes)
        ends = np.cumsum(pairs.sum(axis=1))
        if ends[-1] != len(a):
            raise ValueError("Missing cells")
        for (q, p), end in zip(pairs, ends, strict=True):
            at = int(end - p)
            group.owners[at : int(end)] |= (a[at : int(end)] == 0).astype(np.uint16) * FLAG
        return group


class Reader:
    """Select the update from the page alone. Erasing a query never changes this gate."""

    def __init__(self, core, weights, *, capture=False):
        from .phrase_execution import Execution

        self.core = core
        self.lexicon = core.lexicon
        self.overlay = Execution(
            Adapted(core.net, weights).eval(), Vocabulary(core.lexicon), capture=capture
        )
        self.device = core.device
        self.last_layout = None

    def __call__(self, keys, optics, geometry, q):
        active = np.any(np.asarray(keys)[q:] == 0)
        execution = self.overlay if active else self.core
        result = execution(keys, optics, geometry, q)
        self.last_layout = execution.last_layout
        return result
