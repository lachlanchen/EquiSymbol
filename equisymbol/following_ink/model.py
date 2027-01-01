"""A causal glyph writer with a distribution over positions in the input.

Only ordinary ink addresses, a compact source inventory and the stop remain.
Attention over possible copying locations is distinct from causal attention.
"""

from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from .runs import ALPHABET, MAX_OFFSET


@dataclass(frozen=True)
class Shape:
    rows: int
    width: int = 1024
    hidden: int = 3072
    layers: int = 28
    heads: int = 16
    kv: int = 8
    head: int = 128
    pointer: int = 128
    choices: int = ALPHABET
    max_steps: int = 512
    theta: float = 1000000.0


def norm(h, scale):
    return F.rms_norm(h, (h.size(-1),), scale.to(h.dtype), 1.0e-6)


def rotate(h, c, s):
    a, b = h.chunk(2, -1)
    return torch.cat((a * c - b * s, b * c + a * s), dim=-1)


class Layer(nn.Module):
    def __init__(self, shape):
        super().__init__()
        d, m, n, r = shape.width, shape.hidden, shape.head, shape.heads + 2 * shape.kv
        self.shape = shape
        self.start = nn.Parameter(torch.ones(d))
        self.query = nn.Parameter(torch.ones(n))
        self.key = nn.Parameter(torch.ones(n))
        self.qkv = nn.Linear(d, n * r, bias=False)
        self.mix = nn.Linear(n * shape.heads, d, bias=False)
        self.center = nn.Parameter(torch.ones(d))
        self.expand = nn.Linear(d, 2 * m, bias=False)
        self.reduce = nn.Linear(m, d, bias=False)

    def forward(self, h, rotations, cache=None, visible=None):
        b, width, d = h.shape
        cfg = self.shape
        q, k, v = (
            self.qkv(norm(h, self.start))
            .reshape(b, width, -1, cfg.head)
            .transpose(1, 2)
            .split((cfg.heads, cfg.kv, cfg.kv), 1)
        )
        q = rotate(norm(q, self.query), *rotations)
        k = rotate(norm(k, self.key), *rotations)
        if cache is not None:
            k = torch.cat((cache[0], k), 2)
            v = torch.cat((cache[1], v), 2)
        value = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=visible,
            is_causal=cache is None,
            enable_gqa=cfg.kv != cfg.heads,
        )
        h = h + self.mix(value.transpose(1, 2).reshape(b, width, -1))
        gate, up = self.expand(norm(h, self.center)).chunk(2, -1)
        return h + self.reduce(F.silu(gate) * up), (k, v)


@dataclass(frozen=True)
class Source:
    addresses: torch.Tensor
    keys: torch.Tensor
    allowed: torch.Tensor
    present: torch.Tensor


@dataclass(frozen=True)
class Decisions:
    logits: torch.Tensor
    mix: torch.Tensor
    positions: torch.Tensor
    source: Source

    def masses(self):
        """Action 1 is stop. Addresses start at 2. No copy directly to stop."""
        g = self.logits.float().softmax(-1)
        prob = self.mix.float().sigmoid() * self.source.present[:, None]
        q = self.positions.float().softmax(-1)
        index = (self.source.addresses - 1).clamp_min(0)[:, None, :].expand_as(q)
        if q.shape[1] == 1:
            assigned = (
                torch.zeros_like(g, dtype=torch.float64)
                .scatter_add_(2, index, q.double())
                .float()
            )
        else:
            assigned = torch.zeros_like(g).scatter_add_(2, index, q)
        return g, (1 - prob.unsqueeze(-1)) * g + prob.unsqueeze(-1) * assigned

    def nll(self, labels):
        """Exact two-channel marginalization without a dense position by glyph map."""
        k = (labels.long() - 1).clamp_min(0)
        log_g = (
            F.log_softmax(self.logits.float(), dim=-1)
            .gather(-1, k[..., None])
            .squeeze(-1)
        )
        same = self.source.addresses[:, None, :] == labels[:, :, None]
        copy = (self.positions.float().softmax(-1) * same).sum(-1)
        gate = self.mix.float()
        y = F.logsigmoid(-gate) + log_g
        z = F.logsigmoid(gate) + copy.clamp_min(torch.finfo(torch.float32).tiny).log()
        logp = torch.where(copy > 0, torch.logaddexp(y, z), y)
        logp = torch.where(self.source.present[:, None], logp, log_g)
        on = labels.ne(0)
        count = on.sum().clamp_min(1)
        return -(logp * on).sum() / count, -(log_g * on).sum() / count


class Writer(nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.shape = shape
        d, m = shape.width, shape.pointer
        self.embedding = nn.Embedding(shape.rows, d)
        self.layers = nn.ModuleList(Layer(shape) for _ in range(shape.layers))
        self.output = nn.Parameter(torch.ones(d))
        self.select = nn.Linear(d, m, bias=False)
        self.locate = nn.Linear(d, m, bias=False)
        self.class_ink = nn.Embedding(97, m)
        self.offset = nn.Embedding(MAX_OFFSET + 1, m)
        self.weight = nn.Linear(d, 1)
        nn.init.normal_(self.class_ink.weight, std=0.1)
        nn.init.normal_(self.offset.weight, std=0.1)
        nn.init.constant_(self.weight.bias, -2.0)
        self.geometry()

    def geometry(self):
        device = self.output.device
        cfg = self.shape
        freq = cfg.theta ** (
            -torch.arange(0, cfg.head, 2, dtype=torch.float32, device=device) / cfg.head
        )
        p = torch.outer(torch.arange(cfg.max_steps, device=device), freq)
        self.register_buffer("cosine", p.cos()[None, None], persistent=False)
        self.register_buffer("sine", p.sin()[None, None], persistent=False)

    def hidden(self, ids, *, positions=None, cache=None, visible=None, save=False):
        h = self.embedding(ids)
        if torch.is_autocast_enabled(h.device.type):
            h = h.to(torch.get_autocast_dtype(h.device.type))
        if positions is None:
            rotations = [
                v[:, :, : ids.shape[1]].to(h.dtype) for v in (self.cosine, self.sine)
            ]
        else:
            rotations = [
                v[0, 0].index_select(0, positions).to(h.dtype)[:, None, None]
                for v in (self.cosine, self.sine)
            ]
        saved = []
        for i, layer in enumerate(self.layers):
            h, kv = layer(
                h, rotations, cache[i] if cache is not None else None, visible
            )
            if save:
                saved.append(kv)
        return norm(h, self.output), saved

    def source(self, h, letters):
        loc = letters.long() >> 12
        address = letters.long() & 127
        offset = (letters.long() >> 7) & 31
        key = self.locate(h)
        at = key.gather(1, loc[..., None].expand(-1, -1, key.shape[-1]))
        at = at + (self.class_ink(address) + self.offset(offset)).to(at.dtype)
        mask = address.ne(0)
        return Source(address, at, mask, mask.any(-1))

    def decisions(self, h, source):
        score = self.select(h) @ source.keys.transpose(1, 2)
        score = score.float() * (1 / math.sqrt(self.shape.pointer))
        # An entirely unidentified field has a finite normalized placeholder.
        # Its copy branch has zero mass regardless of the learned gate.
        score = score.masked_fill(
            ~source.allowed[:, None, :], torch.finfo(score.dtype).min
        )
        logits = F.linear(h, self.embedding.weight[1 : self.shape.choices])
        return Decisions(logits, self.weight(h).squeeze(-1), score, source)

    def forward(self, ids, letters, steps):
        h, _ = self.hidden(ids)
        source = self.source(h, letters)
        chosen = h.gather(1, steps.long()[..., None].expand(-1, -1, h.shape[-1]))
        return self.decisions(chosen, source)
