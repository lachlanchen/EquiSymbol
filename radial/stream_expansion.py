"""Visual entrance to the native language stream.

The encoder sees only physical camera features and the padding mask. Each
cell owns zero to four ordered language slots. There is no character bank
or OCR step. The original stream remains the external record of the ink.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .stream_reading_layer import Layer, FEATURES, HIDDEN
from .stream_codec import LIMIT

MODES = ("ordinary", "projected", "tied")
P = 131
DEPTH = 3
WIDTH = 256
GROUP = 4
SHARED = 640
SCALE = 48.0


def address(ids):
    """Four projections of each address. A pair determines both coordinates."""
    a, b = ids // P, ids % P
    return torch.stack([a, b, (a + b) % P, (a + 2 * b) % P], -1)


class Rows(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError("Unrecognized visual readout")
        self.mode = mode
        if mode == "tied":
            self.align = nn.Linear(WIDTH, SHARED, bias=False)
        else:
            n = LIMIT if mode == "ordinary" else P * 4
            self.weight = nn.Parameter(torch.empty(n, WIDTH))
            self.bias = nn.Parameter(torch.zeros(n))
            nn.init.normal_(self.weight, std=0.012)
            if mode == "projected":
                idx = address(torch.arange(LIMIT)) + P * torch.arange(4)
                self.register_buffer("index", idx, persistent=False)

    def linear(self, x, directions=None):
        if self.mode == "tied":
            if directions is None or directions.shape != (LIMIT, SHARED) or directions.requires_grad:
                raise ValueError("The frozen decoder directions are required")
            # Keep the tie on a zero vector and bound the slope even in an empty slot.
            q = F.normalize(self.align(x).float(), dim=-1, eps=1.0) * SCALE
            return q, directions, None
        if directions is not None:
            raise ValueError("Only the tied mode takes a dictionary")
        if self.mode == "ordinary":
            return x, self.weight, self.bias
        return x, F.embedding(self.index, self.weight).sum(1) * 0.5, self.bias[self.index].sum(1) * 0.5

    def forward(self, x, directions=None):
        return F.linear(*self.linear(x, directions))


def directions(table):
    if table.ndim != 2 or table.size(1) != SHARED or table.size(0) < LIMIT:
        raise ValueError("Expected native language embeddings")
    words = table.detach()[:LIMIT].float()
    if not torch.isfinite(words).all() or (words.norm(dim=1) < 1e-10).any():
        raise ValueError("Invalid language directions")
    return F.normalize(words)


class Join(nn.Module):
    """A local view of possible word starts and broad two-sided context."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.near = nn.Sequential(nn.Linear(6 * WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
        self.global_norm = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
        self.mix = nn.Linear(WIDTH, WIDTH, bias=False)

    def forward(self, x, keep):
        b, t, d = x.shape
        v = self.norm(x).masked_fill(~keep[..., None], 0)
        span = F.pad(v, (0, 0, 1, 4)).unfold(1, 6, 1).transpose(-1, -2).flatten(2)
        x = x + self.near(span)
        q, k, val = (
            self.qkv(self.global_norm(x)).view(b, t, 3, 4, d // 4).permute(2, 0, 3, 1, 4).unbind(0)
        )
        act = F.scaled_dot_product_attention(q, k, val, attn_mask=keep[:, None, None, :])
        return x + self.mix(act.transpose(1, 2).reshape(b, t, d))


class Expansion(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.context = Layer(1, "dense")
        del self.context.head
        self.initial = nn.Linear(HIDDEN + FEATURES, WIDTH)
        self.composers = nn.ModuleList(Join() for _ in range(DEPTH))
        self.norm = nn.LayerNorm(WIDTH)
        self.count = nn.Linear(WIDTH, GROUP + 1)
        self.spread = nn.Linear(WIDTH, GROUP * WIDTH)
        self.slot = nn.LayerNorm(WIDTH)
        self.rows = Rows(mode)

    def geometry(self, features, keep):
        """Predict counts and precompute slot states for the whole piece."""
        if keep.shape != features.shape[:2] or keep.dtype != torch.bool:
            raise ValueError("A Boolean presence mask is required for each strip")
        state = self.context.contextual(features, keep)
        x = self.initial(torch.cat([state, features], dim=-1))
        for block in self.composers:
            x = block(x, keep)
        x = self.norm(x)
        n = self.count(x)
        return n, self.spread(x).unflatten(-1, (GROUP, WIDTH))

    def active(self, hidden, which):
        return self.slot(hidden.flatten(0, 2).index_select(0, which))

    def forward(self, features, keep, dictionary=None):
        """Each slot is returned with its cell address [batch, position, slot]."""
        logits, states = self.geometry(features, keep)
        count = logits.argmax(-1).masked_fill(~keep, 0)
        ok = torch.arange(GROUP, device=count.device) < count[..., None]
        which = ok.flatten().nonzero().flatten()
        h = self.active(states, which)
        return count, ok.nonzero(), self.rows(h, dictionary)

    def parameters_by_part(self):
        def size(x):
            return sum(p.numel() for p in x.parameters())

        return dict(
            total=size(self),
            trunk=size(self.context),
            readout=size(self.rows),
            added=size(self) - size(self.context) - size(self.rows),
        )
