"""Contextual endpoint selection without a spelling table.

The deployed model takes one vector per pictured position. Only the training
script supplies a pretrained lexical table. Context vectors use the same
post-residual normalization as the pinned CKIP encoder.
"""

import torch
from torch import nn
from torch.nn import functional as F

D = 768
HEADS = 12
KEEP = tuple(i for i in range(12) if i != 6)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(D, 3 * D)
        self.combine = nn.Linear(D, D)
        self.first = nn.LayerNorm(D, eps=1e-12)
        self.hidden = nn.Linear(D, 4 * D)
        self.down = nn.Linear(4 * D, D)
        self.last = nn.LayerNorm(D, eps=1e-12)

    def forward(self, x, mask):
        n, length, d = x.shape
        parts = self.qkv(x).reshape(n, length, 3, HEADS, d // HEADS)
        q, k, v = parts.permute(2, 0, 3, 1, 4).unbind(0)
        mix = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = self.first(x + self.combine(mix.transpose(1, 2).reshape(n, length, d)))
        return self.last(x + self.down(F.gelu(self.hidden(x))))


class Context(nn.Module):
    def __init__(self, depth=11):
        super().__init__()
        self.pos = nn.Embedding(512, D)
        self.region = nn.Embedding(2, D)
        self.initial = nn.LayerNorm(D, eps=1e-12)
        self.body = nn.ModuleList(Block() for _ in range(depth))
        self.ends = nn.Linear(D, 2)

    def forward(self, vectors, segment, available=None):
        mask = None if available is None else available[:, None, None, :]
        dtype = self.pos.weight.dtype
        x = self.initial(
            vectors.to(dtype)
            + self.region(segment)
            + self.pos.weight[None, : vectors.size(1)]
        )
        for layer in self.body:
            x = layer(x, mask)
        return x, self.ends(x).float()


class Reader(nn.Module):
    """Frozen visual anchors plus the contextual model. No word decoder."""

    def __init__(self, n, depth=11):
        super().__init__()
        self.register_buffer("directions", torch.zeros(n, D))
        self.register_buffer("marker", torch.zeros(4, D))
        self.reader = Context(depth)

    def passage(self, x, question):
        from .interval import choose, windows

        q = question[:128]
        starts = []
        for i, j in windows(len(x), len(q)):
            vecs = torch.cat(
                (self.marker[1:2], q, self.marker[2:3], x[i:j], self.marker[2:3])
            )
            first = len(q) + 2
            segment = torch.arange(len(vecs), device=vecs.device) >= first
            _, answers = self.reader(vecs[None], segment.long()[None])
            logits = answers[0, first:-1].detach().cpu().numpy()
            starts.append((i, logits[:, 0], logits[:, 1]))
        return choose(starts)
