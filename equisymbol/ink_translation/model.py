"""A bilingual transducer with a physical next-mark alphabet and tied feedback.

The post-normalized attention blocks accept the released Marian parameters.
The original lexical control uses the same attention kernels with its own table.
"""

from __future__ import annotations
from math import sqrt
import torch
from torch import nn
import torch.nn.functional as F


def as_heads(x, n):
    b, t, w = x.shape
    return x.view(b, t, n, w // n).transpose(1, 2)


def attend(q, k, v, mask=None, causal=False):
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
    b, h, t, w = out.shape
    return out.transpose(1, 2).reshape(b, t, h * w)


class PageLayer(nn.Module):
    def __init__(self, d, h, cross=False):
        super().__init__()
        self.h = h
        self.qkv = nn.Linear(d, 3 * d)
        self.combine = nn.Linear(d, d)
        self.after = nn.LayerNorm(d)
        self.cross = cross
        if cross:
            self.to_query = nn.Linear(d, d)
            self.to_kv = nn.Linear(d, 2 * d)
            self.out = nn.Linear(d, d)
            self.middle = nn.LayerNorm(d)
        self.expand = nn.Linear(d, 4 * d)
        self.reduce = nn.Linear(4 * d, d)
        self.final = nn.LayerNorm(d)
        self.feature_drop = nn.Dropout(0.1)

    def project(self, source):
        return tuple(as_heads(z, self.h) for z in self.to_kv(source).chunk(2, dim=-1))

    def forward(self, x, mask, page=None, cache=None):
        q, k, v = (as_heads(z, self.h) for z in self.qkv(x).chunk(3, dim=-1))
        if cache is not None:
            if "self" in cache:
                earlier, content = cache["self"]
                k = torch.cat((earlier, k), dim=2)
                v = torch.cat((content, v), dim=2)
            cache["self"] = (k, v)
        local = attend(
            q,
            k,
            v,
            mask=None if self.cross else mask,
            causal=self.cross and cache is None,
        )
        x = self.after(x + self.feature_drop(self.combine(local)))
        if self.cross:
            if cache is None:
                keys = self.project(page)
            else:
                if "page" not in cache:
                    cache["page"] = self.project(page)
                keys = cache["page"]
            z = attend(as_heads(self.to_query(x), self.h), *keys, mask)
            x = self.middle(x + self.feature_drop(self.out(z)))
        return self.final(x + self.feature_drop(self.reduce(F.silu(self.expand(x)))))


class Pages(nn.Module):
    def __init__(self, n, d=512, h=8, depth=6, decoder=False, context=512):
        super().__init__()
        self.scale = sqrt(d)
        self.embed = nn.Embedding(n, d)
        self.register_buffer("position", torch.zeros(context, d))
        self.layers = nn.ModuleList(
            PageLayer(d, h, cross=decoder) for _ in range(depth)
        )
        self.drop = nn.Dropout(0.1)

    def forward(self, ids, mask, page=None, caches=None, offset=0):
        v = self.embed(ids)
        x = self.drop(v * self.scale + self.position[offset : offset + ids.size(1)])
        for i, block in enumerate(self.layers):
            x = block(x, mask, page, None if caches is None else caches[i])
        return x


class Writer(nn.Module):
    """Only IDs obtained by addressing actual glyphs are valid feedback."""

    def __init__(self, source, target, *, legacy=False, **options):
        super().__init__()
        self.encoder = Pages(source, **options)
        self.decoder = Pages(target, decoder=True, **options)
        self.bias = nn.Parameter(torch.zeros(target))
        self.legacy = legacy
        if legacy:
            if source != target:
                raise ValueError("A shared lexical control expects one table")
            self.encoder.embed = self.decoder.embed

    def logits(self, x):
        return F.linear(x, self.decoder.embed.weight, self.bias)

    def encode(self, source):
        pad = self.bias.numel() - 1 if self.legacy else 0
        mask = source.ne(pad)[:, None, None, :]
        return self.encoder(source, mask), mask

    def forward(self, source, prefix):
        observation, mask = self.encode(source)
        return self.logits(self.decoder(prefix, mask, observation)), observation

    @torch.no_grad()
    def free(self, source, observe, limit=128):
        """Commit a visible mark, then use its readback. Never force a stop.

        The observer is called once per step. It must return one coordinate
        per item, including unchanged stop coordinates for finished items.
        """
        if self.training:
            raise ValueError("Free writing requires evaluation mode")
        if not 0 < limit <= 128:
            raise ValueError("Use one to 128 decisions")
        page, mask = self.encode(source)
        start, stop = (self.bias.numel() - 1, 0) if self.legacy else (0, 1)
        cache = [{} for _ in self.decoder.layers]
        current = source.new_full((source.size(0), 1), start)
        ended = torch.zeros_like(current, dtype=torch.bool)
        frames = []
        for index in range(limit):
            x = self.decoder(current, mask, page, cache, index)
            logits = self.logits(x)
            logits[:, :, start] = -torch.inf
            winner = logits.argmax(-1)
            winner = torch.where(ended, stop, winner)
            recovered = observe(winner)
            if recovered.shape != current.shape:
                raise ValueError("Expected one readback per request")
            current = recovered
            frames.append(current)
            ended = ended | (current == stop)
            if ended.all():
                break
        return torch.cat(frames, dim=1)


def masked_mean(states, left, right):
    j = torch.arange(states.size(1), device=states.device)[None, :]
    include = (left[:, None] <= j) & (j < right[:, None])
    return (states.float() * include.unsqueeze(-1)).sum(1) / (right - left).clamp_min(
        1
    ).unsqueeze(-1)


def repair_loss(current, teacher, intervals):
    """Pool runs by overlap, even when the alternative glyph path is longer."""
    a, b, c, d = intervals.long().unbind(1)
    target = masked_mean(teacher.detach(), a, b)
    query = masked_mean(current, c, d)
    return 1 - F.cosine_similarity(query, target, dim=-1).mean()
