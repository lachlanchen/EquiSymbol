"""Twelve stages of visual reading on a reduced budget."""

from __future__ import annotations

from torch import nn
from torch.nn import functional as F

from .phrase_reader import D, Reader as PhraseReader

DEPTH = 12
HEADS = 8
WIDTH = 32
CHANNELS = HEADS * WIDTH
INNER = 704


class Block(nn.Module):
    """Reduce the sizes of both updates, keeping the entire residual stream."""

    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(D, 3 * CHANNELS)
        self.out = nn.Linear(CHANNELS, D)
        self.norm = nn.LayerNorm(D, eps=1e-12)
        self.up = nn.Linear(D, INNER)
        self.down = nn.Linear(INNER, D)
        self.norm2 = nn.LayerNorm(D, eps=1e-12)
        self.drop = nn.Dropout(0.1)

    def forward(self, x, visible):
        b, p, _ = x.shape
        q, k, v = self.qkv(x).view(b, p, 3, HEADS, WIDTH).permute(2, 0, 3, 1, 4).unbind()
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=visible)
        residual = self.out(y.transpose(1, 2).reshape(b, p, CHANNELS))
        z = self.norm(x + self.drop(residual))
        return self.norm2(z + self.drop(self.down(F.gelu(self.up(z)))))


class Reader(PhraseReader):
    def __init__(self, count):
        super().__init__(count)
        self.layers = nn.ModuleList(Block() for _ in range(DEPTH))
