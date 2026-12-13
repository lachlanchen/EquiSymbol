"""Visual interval likelihood. No learned word or glyph inventory on the output side."""

from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .stream_language import rotate, frequencies
from .stream_selection_input import INTERVAL, CELLS

ARMS = ("joint", "lexical", "optical")
DIM = 192
HEADS = 6
KEY = 64
WIDTH = 640
DEPTH = 6


@dataclass
class Batch:
    words: torch.Tensor
    view: torch.Tensor
    sizes: torch.Tensor
    qpad: int
    gold: torch.Tensor | None = None

    def to(self, device):
        return Batch(
            self.words.to(device),
            self.view.to(device),
            self.sizes.to(device),
            self.qpad,
            None if self.gold is None else self.gold.to(device),
        )


def multiple(n):
    return ((n + 15) // 16) * 16


def pack(examples, targets=None):
    """Build a small batch for evaluation, serving or the CPU control."""
    b = len(examples)
    if not b:
        raise ValueError("Empty batch")
    n = max(len(r.visual) for r in examples)
    m = max(len(r.words) for r in examples)
    qpad = max((r.question for r in examples if r.question < len(r.visual)), default=0)
    words = np.zeros((b, multiple(m)), dtype="i4")
    view = np.zeros((b, multiple(n), 3), dtype="i4")
    sizes = np.empty((b, 2), dtype="i4")
    for i, x in enumerate(examples):
        sizes[i] = (x.question, len(x.visual))
        words[i, : len(x.words)] = x.words
        view[i, : len(x.visual)] = x.visual
    labels = None
    if targets is not None:
        if len(targets) != b or any(len(y) == 0 for y in targets):
            raise ValueError("Missing supervision")
        labels = torch.full((b, max(map(len, targets))), -1, dtype=torch.long)
        for i, ys in enumerate(targets):
            labels[i, : len(ys)] = torch.as_tensor(ys, dtype=torch.long)
    return Batch(torch.from_numpy(words), torch.from_numpy(view), torch.from_numpy(sizes), qpad, labels)


def cross(shape, q, n, right):
    """Indicators for each end of common runs of length 1,2,4 and 8.

    Compare by local identity only. The zero shape never matches another zero.
    Neither numeric magnitude nor cross-document palette identities enter.
    """
    b, t = shape.shape
    if not right:
        return shape.new_zeros((b, t, 8), dtype=torch.float32)
    pos = torch.arange(t, device=shape.device)
    left = torch.where((pos >= q) & (pos < n), shape, 0)
    ask = torch.where(pos[:right] < q, shape[:, :right], 0)
    same = (left[:, :, None] == ask[:, None, :]) & (left[:, :, None] != 0)
    cols = []
    for k in (1, 2, 4, 8):
        if right < k:
            cols.extend([torch.zeros_like(left, dtype=torch.bool)] * 2)
            continue
        if k > 1:
            d = k // 2
            same = same[:, d:, d:] & same[:, :-d, :-d]
        shared = same.any(2) | F.pad(same.any(1), (0, t - right))
        cols.extend((F.pad(shared, (0, k - 1)), F.pad(shared, (k - 1, 0))))
    return torch.stack(cols, dim=2).float()


@torch.no_grad()
def backbone_features(backbone, table, batch):
    """Frozen embedding, middle and final language states at each last covering piece."""
    ids = batch.words
    active = backbone.route
    if backbone.training or len(active) != 16 or table.shape[1] != WIDTH:
        raise ValueError("Use the frozen native reader")
    x = F.embedding(ids, table)
    cs = backbone.cs[:, : x.size(1)]
    features = [F.layer_norm(x, (WIDTH,)).to(table.dtype)]
    for i, num in enumerate(active, 1):
        x = backbone.layers[num](x, cs)
        if i == 8:
            features.append(F.layer_norm(x, (WIDTH,)).to(table.dtype))
    features.append(backbone.out_norm(x).to(table.dtype))
    return torch.cat(features, dim=-1)


class Block(nn.Module):
    def __init__(self, hop):
        super().__init__()
        self.hop = hop
        self.local = nn.LayerNorm(DIM)
        self.combine = nn.Linear(DIM, DIM)
        self.norm = nn.LayerNorm(DIM)
        self.qkv = nn.Linear(DIM, DIM * 3, bias=False)
        self.attend = nn.Linear(DIM, DIM, bias=False)
        self.pre = nn.LayerNorm(DIM)
        self.up = nn.Linear(DIM, DIM * 4)
        self.down = nn.Linear(DIM * 2, DIM)
        self.drop = nn.Dropout(0.06)

    def forward(self, x, valid, cs):
        b, t, _ = x.shape
        d = self.hop
        a, m, z = (self.local(x) * valid[..., None]).chunk(3, dim=-1)
        patch = torch.cat((F.pad(a[:, :-d], (0, 0, d, 0)), m, F.pad(z[:, d:], (0, 0, 0, d))), dim=-1)
        x = x + self.drop(self.combine(patch))
        q, k, v = self.qkv(self.norm(x)).view(b, t, 3, HEADS, DIM // HEADS).unbind(2)
        cs = cs.to(q.dtype)
        out = F.scaled_dot_product_attention(
            rotate(q, cs).transpose(1, 2),
            rotate(k, cs).transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=valid[:, None, None, :],
        )
        x = x + self.drop(self.attend(out.transpose(1, 2).reshape(b, t, DIM)))
        gate, value = self.up(self.pre(x)).chunk(2, dim=-1)
        return x + self.drop(self.down(F.silu(gate) * value))


def intervals(unary_start, unary_end, pairs, length, left, n):
    """One logit per start and length. Invalid slots cannot win, even at maximum length."""
    b, t = unary_start.shape
    starts = torch.arange(t, device=pairs.device)
    ends = starts[:, None] + torch.arange(INTERVAL, device=pairs.device)
    ix = ends.clamp_max(t - 1)[None].expand(b, -1, -1)
    score = pairs.gather(2, ix).float()
    finish = unary_end[:, None, :].expand(-1, t, -1).gather(2, ix)
    score = score + unary_start.float().unsqueeze(-1) + finish.float() + length.float()
    ok = (starts[None, :, None] >= left[:, :, None]) & (ends[None, :, :] < n[:, :, None])
    return score.masked_fill(~ok, -torch.inf).flatten(1)


class Selector(nn.Module):
    """Physical-only, language-only and combined readers share a noncausal core."""

    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unknown feature set")
        self.arm = arm
        self.layout = nn.Linear(16, DIM)
        self.layers = nn.ModuleList(Block(h) for h in (1, 2, 4, 1, 2, 1))
        self.scores = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, 2 * KEY + 2))
        self.length = nn.Parameter(-torch.arange(1, INTERVAL + 1).float().log())
        self.register_buffer("cs", frequencies(DIM // HEADS, CELLS, 1000), persistent=False)
        # Initialize common blocks first so that modalities cannot shift the seed.
        if arm != "optical":
            self.pieces = nn.Sequential(nn.Linear(WIDTH * 3, DIM, bias=False), nn.LayerNorm(DIM))
            self.within = nn.Linear(5, DIM)
        if arm != "lexical":
            self.ink = nn.Sequential(
                nn.Linear(256, DIM), nn.LayerNorm(DIM), nn.GELU(), nn.Linear(DIM, DIM), nn.LayerNorm(DIM)
            )

    def forward(self, batch, raster, features=None, *, suppress=False, ink_indices=None):
        if suppress and self.arm != "joint":
            raise ValueError("Remove raster evidence only from a joint reader")
        pixels = self.arm != "lexical" and not suppress
        language = self.arm != "optical"
        view = batch.view
        b, t, _ = view.shape
        indices = view[:, :, 0].long()
        q, n = batch.sizes.long().split(1, 1)
        title = q == n
        left = torch.where(title, 0, q)
        pos = torch.arange(t, device=view.device)
        valid = pos < n
        before = pos < q
        lo = torch.where(before, 0, q)
        hi = torch.where(before, q, n)
        a = (pos - lo).clamp_min(0).float()
        z = (hi - pos - 1).clamp_min(0).float()
        local = torch.stack(
            (
                before & ~title,
                ~before,
                title.expand(b, t),
                a == 0,
                z == 0,
                (a + 1).reciprocal(),
                (z + 1).reciprocal(),
                a / (a + z + 1),
            ),
            dim=-1,
        ).float()
        # Do not load nominal flags in the optical arm, or ink in the lexical arm.
        if language:
            recognized = raster[:, 0][indices].bool()
        tags = indices if pixels else indices.masked_fill(~recognized, 0)
        same = cross(tags, q, n, batch.qpad)
        x = self.layout(torch.cat((local, same), 2))
        if language:
            if features is None:
                raise ValueError("Frozen language features required")
            offsets = view[:, :, 2]
            i = (offsets % 256).float()
            j = (offsets // 256).float()
            code = torch.stack(
                (i == 0, j == 0, (i + 1).reciprocal(), (j + 1).reciprocal(), recognized), dim=-1
            ).float()
            align = view[:, :, 1].long()
            projected = self.pieces(features)
            x = x + projected.gather(1, align[:, :, None].expand(-1, -1, DIM)) + self.within(code)
        if ink_indices is not None and (
            not pixels or not language or self.training or ink_indices.shape != indices.shape
        ):
            raise ValueError("A second set of cuts is allowed only for aligned joint inference")
        if pixels:
            # A provisional camera spelling may supply an identity while the original
            # rectangle continues to supply the optical features at this same place.
            physical = indices if ink_indices is None else ink_indices.long()
            x = x + self.ink(raster[:, 1:][physical].float() / 1020.0)
        for layer in self.layers:
            x = layer(x, valid, self.cs[:, :t])
        output = self.scores(x)
        first, last, query, key = output.split((1, 1, KEY, KEY), 2)
        pairs = torch.bmm(query, key.transpose(1, 2)) / math.sqrt(KEY)
        return intervals(first.squeeze(-1), last.squeeze(-1), pairs, self.length, left, n)


def objective(logits, targets):
    """Per-record NLL in nats. Pointers to every duplicate receive credit."""
    eligible = targets >= 0
    terms = logits.gather(1, targets.clamp_min(0)).masked_fill(~eligible, -torch.inf)
    return logits.logsumexp(-1) - terms.logsumexp(-1)
