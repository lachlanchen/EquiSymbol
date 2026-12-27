"""Causal writing from a fixed visual reader.

The only source identities here are local handles to physical tiles. Position zero
in each source field is a boundary. No label, text tokenizer, or answer vocabulary
is consulted at serving time.
"""

import math
from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F

from . import filter as filt


D = 384
HEADS = 6
RANK = 4
LIMIT = 96


class Fold(nn.Module):
    """Orthogonal product addresses with a four-term query, masking unused cells."""

    def __init__(self, n):
        super().__init__()
        self.size = n
        self.side = math.isqrt(n - 1) + 1
        self.sides = nn.Linear(D, 2 * self.side * RANK)
        nn.init.normal_(self.sides.weight, std=0.03)
        self.bias = nn.Parameter(torch.zeros(n))

    def forward(self, h):
        a, b = self.sides(h).reshape(-1, 2, self.side, RANK).unbind(1)
        pair = torch.bmm(a, b.transpose(1, 2))
        scores = (pair.flatten(1)[:, : self.size] / math.sqrt(RANK)).view(
            *h.shape[:-1], self.size
        )
        return scores.float() + self.bias


def split(x):
    return x.view(x.size(0), x.size(1), HEADS, D // HEADS).transpose(1, 2)


def mix(q, k, v, valid=None, causal=False):
    z = F.scaled_dot_product_attention(q, k, v, attn_mask=valid, is_causal=causal)
    return z.transpose(1, 2).reshape(q.size(0), q.size(2), D)


class Block(nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.qkv = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 3 * D))
        self.out = nn.Linear(D, D)
        self.decoder = decoder
        if decoder:
            self.query = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D))
            self.kv = nn.Linear(D, 2 * D)
            self.project = nn.Linear(D, D)
        self.ff = nn.Sequential(
            nn.LayerNorm(D), nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D)
        )
        self.drop = nn.Dropout(0.08)

    def context(self, h):
        return tuple(split(x) for x in self.kv(h).chunk(2, -1))

    def forward(self, x, mask, context=None, cache=None):
        q, k, v = (split(y) for y in self.qkv(x).chunk(3, -1))
        if cache is not None:
            if cache:
                k = torch.cat((cache[0], k), dim=-2)
                v = torch.cat((cache[1], v), dim=-2)
            cache[:] = [k, v]
        x = x + self.drop(
            self.out(
                mix(
                    q,
                    k,
                    v,
                    None if self.decoder else mask,
                    self.decoder and cache is None,
                )
            )
        )
        if self.decoder:
            view = mix(split(self.query(x)), *context, mask)
            x = x + self.drop(self.project(view))
        return x + self.drop(self.ff(x))


class Memory(NamedTuple):
    mask: torch.Tensor
    positions: torch.Tensor
    layers: tuple
    evidence: torch.Tensor
    first: torch.Tensor


@torch.no_grad()
def features(reader, basis, x, lengths, questions):
    """[start] question [gap] page [end]. No successor crosses a gap."""
    net = reader.reader
    u = torch.arange(x.shape[1], device=x.device)[None]
    segment = (u >= questions[:, None] + 2).long()
    mask = (u < lengths[:, None])[:, None, None, :]
    base = F.embedding(x, basis)
    v = torch.where((x == 0)[..., None], reader.marker[2], base)
    v[:, 0] = reader.marker[1]
    h = net.initial(v + net.region(segment) + net.pos.weight[None, : x.shape[1]])
    initial = h
    middle = None
    for i, block in enumerate(net.body):
        h = block(h, mask)
        if i == len(net.body) // 2 - 1:
            middle = h
    logits = net.ends(h).float()
    return initial, middle, h, logits, mask


class Writer(nn.Module):
    def __init__(self, n, arm="follow"):
        super().__init__()
        if arm not in ("jump", "follow", "fold"):
            raise ValueError(arm)
        self.enabled = arm != "jump"
        self.size = n
        self.capture = nn.Linear(3 * 768, D)
        self.ends = nn.Linear(2, D)
        self.augment = nn.ModuleList([Block(False) for _ in range(2)])
        self.norm = nn.LayerNorm(D)
        self.position = nn.Embedding(LIMIT + 1, D)
        self.start = nn.Parameter(torch.empty(D))
        nn.init.normal_(self.start, std=0.5)
        self.readback = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, D))
        self.decode = nn.ModuleList([Block(True) for _ in range(3)])
        self.final = nn.LayerNorm(D)
        self.gates = nn.Linear(D, 2)
        self.reflect = nn.Linear(D, D)
        self.pointer = nn.Linear(D, D)
        self.question_focus = nn.Linear(D, 2)
        nn.init.zeros_(self.gates.weight)
        nn.init.constant_(self.gates.bias, 0.35)
        self.draw = Fold(n) if arm == "fold" else nn.Linear(D, n)
        if arm != "fold":
            nn.init.normal_(self.draw.weight, std=0.02)

    def prepare(self, encoded):
        h0, h1, h2, ends, mask = encoded
        loc = (ends / 5).tanh()
        h = self.capture(torch.cat((h0, h1, h2), -1)) + self.ends(loc)
        for layer in self.augment:
            h = layer(h, mask)
        h = self.norm(h)
        return Memory(
            mask,
            self.reflect(h),
            tuple(layer.context(h) for layer in self.decode),
            loc.transpose(1, 2),
            h[:, :1],
        )

    def scores(self, basis, prior, x, mem, offset=0, cache=None):
        last = self.readback(F.embedding(prior, basis))
        if offset == 0:
            last = torch.cat(
                (self.start.view(1, 1, -1) + mem.first, last[:, 1:]), dim=1
            )
        h = last + self.position.weight[offset : offset + last.size(1)]
        for i, layer in enumerate(self.decode):
            h = layer(h, mem.mask, mem.layers[i], None if cache is None else cache[i])
        h = self.final(h)
        pointer = self.pointer(h) @ mem.positions.transpose(1, 2) / math.sqrt(D)
        pointer = pointer + self.question_focus(h) @ mem.evidence
        pointer = pointer.masked_fill((x == 0)[:, None, :], -torch.inf)
        return self.readout(h, pointer)

    def readout(self, h, pointer):
        return self.draw(h).float(), pointer.float(), self.gates(h).float()

    def forward(self, basis, x, y, encoded, accelerated=True):
        """Log likelihood of the visible answer, including its real stop."""
        prior = F.pad(y[:, :-1], (1, 0))
        g, j, z = self.scores(basis, prior, x, self.prepare(encoded))
        switch = z[..., 0]
        target = -F.cross_entropy(
            g.flatten(0, 1), y.flatten(), reduction="none"
        ).view_as(y)
        draw = (1 - filt.SMOOTH) * torch.sigmoid(
            -switch
        ) * target.exp() + filt.SMOOTH / self.size
        point = (1 - filt.SMOOTH) * switch.sigmoid()[..., None] * j.softmax(-1)
        gate = (
            (1 - filt.RETURN) * z[..., 1].sigmoid()
            if self.enabled
            else torch.zeros_like(switch)
        )
        return filt.likelihood(x, y, point, draw, gate, accelerated)

    @torch.inference_mode()
    def generate(self, basis, x, encoded, limit=LIMIT, cache=True):
        if self.training:
            raise ValueError("Call eval() before writing")
        if not 1 <= limit <= LIMIT or x.shape[1] > 512 or (x <= 0).all(1).any():
            raise ValueError("Supply a visible question and passage")
        ctx = self.prepare(encoded)
        prev = torch.zeros(x.shape, device=x.device, dtype=torch.float32)
        state = [[] for _ in self.decode] if cache else None
        last = torch.zeros((len(x), 1), device=x.device, dtype=torch.long)
        history = []
        live = torch.ones_like(last[:, 0], dtype=torch.bool)
        for i in range(limit + 1):
            site = i if cache else 0
            logits = self.scores(basis, last, x, ctx, site, state)
            gen, points, gate = filt.proposal(*(v[:, -1] for v in logits), self.enabled)
            y, prev, route, which, total, part, drawn, law = filt.write(
                prev, x, gen, points, gate, len(basis)
            )
            whole = law.sum(-1)
            history.append(
                torch.stack([y, route, which, total, part, drawn, whole, gate], -1)
            )
            last = y[:, None] if cache else torch.cat((last, y[:, None]), dim=1)
            live = live & (y > 0)
            if (i + 1) % 4 == 0 and not live.any():
                break
        return torch.stack(history, 1)
