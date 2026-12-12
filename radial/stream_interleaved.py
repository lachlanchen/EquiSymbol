"""Low-rank visual-word adaptation for a frozen Equisymbol causal language model.

The integer of a local image is an array index only. No learned value depends
on the index. The image branch measures source occurrences once, pools exact
aliases and feeds back the emitted stroke descriptor at the next step.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .stream_codec import V, END
from .stream_language import rotate
from .stream_local_words import PICTURES


def delta(width, rank, out):
    a = nn.Linear(width, rank, bias=False)
    b = nn.Linear(rank, out, bias=False)
    nn.init.zeros_(b.weight)
    return nn.Sequential(a, b)


class Update(nn.Module):
    def __init__(self, c, rank=8):
        super().__init__()
        self.qkv = delta(c.width, rank, c.width + 2 * c.kv * (c.width // c.heads))
        self.out = delta(c.width, rank, c.width)


@dataclass
class Occurrences:
    index: torch.Tensor  # [B,M] absolute positions in the input. Padding points to START.
    present: torch.Tensor
    objects: torch.Tensor  # [B,M] local object of each occurrence
    features: torch.Tensor  # [B,N,D], padded across examples, without labels

    def hide(self):
        return Occurrences(
            self.index, self.present, self.objects, self.features.new_zeros(self.features.shape)
        )

    def gather(self, array):
        return array.gather(1, self.index[:, :, None].expand(-1, -1, array.size(-1)))

    def cues(self):
        """At i read a *previous* match and its local, also previous, neighborhood.

        Weights are shared over absolute positions. The five taps have
        independent learned coefficients. There is no fixed direction or row
        delimiter. The null key competes with weak matches. Absent inputs
        produce no residual at all.
        """
        m = self.index.size(1)
        shapes = self.features.gather(1, self.objects[:, :, None].expand(-1, -1, self.features.size(-1)))
        z = F.normalize(shapes, dim=-1)
        with torch.autocast(z.device.type, enabled=False):
            s = z @ z.transpose(-2, -1)
            known = self.present & shapes.ne(0).any(-1)
            previous = self.index.unsqueeze(1) < self.index.unsqueeze(2)
            mask = known.unsqueeze(1) & known.unsqueeze(2) & previous
            weight = F.pad((28 * (s - 0.38)).masked_fill(~mask, -torch.inf), (0, 1)).softmax(-1)[
                :, :, :m
            ]
            # For any tap, discard physical neighbors not yet available at i.
            shifted = F.pad(weight, (2, 2)).unfold(-1, m, 1)
            valid = self.present.unsqueeze(1) & previous
            return (shifted * valid[:, :, None]).reshape(len(z), m * 5, m)


class ImageMemory(nn.Module):
    def __init__(self, width, d, where):
        super().__init__()
        self.shape = nn.Sequential(nn.Linear(d, 128, bias=False), nn.Linear(128, width, bias=False))
        self.mark = nn.Parameter(torch.empty(width))
        nn.init.normal_(self.mark, std=0.018)
        self.transfers = nn.ModuleDict({str(j): delta(5 * width, 48, width) for j in where})
        self.gate = nn.Linear(width, 1)
        self.query = nn.Linear(width, 96, bias=False)
        self.key = nn.Linear(width, 96, bias=False)

    def embed(self, vectors):
        x = self.shape(vectors)
        return self.mark + 0.018 * F.layer_norm(x, (x.size(-1),))

    def transfer(self, x, occ, affinity, i):
        w = x.size(-1)
        values = F.layer_norm(occ.gather(x), (w,))
        retrieved = (affinity @ values).reshape(len(x), -1, 5 * w)
        residual = self.transfers[str(i)](retrieved).to(x.dtype)
        # All valid positions are distinct. Invalid padding only adds zeros.
        residual = residual.masked_fill(~occ.present[:, :, None], 0)
        return torch.scatter_add(x, 1, occ.index[:, :, None].expand_as(residual), residual)


def walsh_basis(n, like):
    """Give each occurrence a different balanced sign vector. Omit the DC row."""
    if not 1 <= n <= PICTURES:
        raise ValueError("Too many visual positions")
    length = 1 << n.bit_length()
    basis = like.new_tensor([[1.0]])
    while basis.size(-1) < length:
        pos = torch.cat((basis, basis), 1)
        neg = torch.cat((basis, -basis), 1)
        basis = torch.cat((pos, neg), 0)
    return basis[1 : 1 + n] / math.sqrt(length)


@dataclass
class Keys:
    values: torch.Tensor
    occurrences: Occurrences
    basis: torch.Tensor | None = None
    projected: torch.Tensor | None = None


@dataclass
class Scores:
    words: torch.Tensor  # [T, END+1]
    gate: torch.Tensor | None = None
    slots: torch.Tensor | None = None
    ids: torch.Tensor | None = None
    field: torch.Tensor | None = None

    def loss(self, target):
        """Exact conditional negative log likelihood for each text or pooled image target."""
        visual = target >= V
        ordinary = F.cross_entropy(self.words, target.clamp_max(END), reduction="none")
        if self.gate is None:
            return ordinary.masked_fill(visual, torch.inf)
        mask = self.ids == (target - V)[:, None]
        # No masked logsumexp(-infinity) on the unselected side of torch.where.
        selected = self.slots.masked_fill((~mask) & visual[:, None], -torch.inf)
        image = self.slots.logsumexp(-1) - selected.logsumexp(-1)
        return torch.where(visual, image + F.softplus(-self.gate), ordinary + F.softplus(self.gate))

    def best(self):
        """Return the mode after adding probabilities for duplicate image positions.

        Integers 0..END precede local image ids. Exact ties use increasing id.
        """
        val, choice = self.words.max(dim=1)
        prob = val - self.words.logsumexp(-1)
        if self.gate is None:
            return choice, prob
        logp = self.slots.log_softmax(-1)
        # Subtract the max before exponentiation. The leading probability
        # is at least 1/n. Only the maximum is required.
        pooled = logp.new_zeros(logp.shape)
        pooled.scatter_add_(1, self.ids, torch.exp(logp))
        v, j = pooled.max(-1)
        best = v.log() + F.logsigmoid(self.gate)
        static = prob + F.logsigmoid(-self.gate)
        return torch.where(best > static, V + j, choice), torch.maximum(best, static)


def attend(layer, update, x, cs, cache, i, visible):
    """Same RoPE and grouped causal attention as the parent. Only two maps change."""
    batch, length, width = x.shape
    h = layer.attention_norm(x)
    z = layer.qkv(h) + update.qkv(h)
    q, k, v = z.view(batch, length, -1, layer.dim).split([layer.heads, layer.kv, layer.kv], 2)
    angle = cs.to(z.dtype)
    q = rotate(q, angle).transpose(1, 2)
    k = rotate(k, angle).transpose(1, 2)
    v = v.transpose(1, 2)
    full = True
    if cache is not None:
        if i in cache:
            if length != 1:
                raise ValueError("A cache consumes one new symbol")
            a, b = cache[i]
            k = torch.cat((a, k), dim=2)
            v = torch.cat((b, v), dim=2)
            full = False
        cache[i] = (k, v)
    a = F.scaled_dot_product_attention(
        q, k, v, is_causal=full, attn_mask=visible, enable_gqa=layer.kv != layer.heads
    )
    a = a.transpose(1, 2).reshape(batch, length, width)
    x = x + (layer.output(a) + update.out(a))
    gate, value = layer.gate_and_value(layer.ff_norm(x)).chunk(2, -1)
    return x + layer.down(F.silu(gate) * value)


class Adapter(nn.Module):
    """Only the new parameters. Reuse any unmodified StreamLM reference."""

    def __init__(self, config, drawing_dim=0):
        super().__init__()
        if config.vocabulary != V:
            raise ValueError("Wrong linguistic alphabet")
        self.updates = nn.ModuleList([Update(config) for _ in range(config.depth - config.repeat)])
        self.drawing_dim = drawing_dim
        where = sorted({(u * config.depth) // 4 for u in (1, 2, 3)})
        self.eyes = ImageMemory(config.width, drawing_dim, where) if drawing_dim else None

    @property
    def learned(self):
        return sum(p.numel() for p in self.parameters())

    def states(
        self, language, table, tokens, occ=None, *, cache=None, steps=None, visible=None, images=None
    ):
        """Right padded prefill or single cached append at each true position.

        Image transfer uses the prompt only. Ordinary causal self-attention
        conditions every subsequent choice on text and image feedback.
        """
        if (self.eyes is None) != (occ is None):
            raise ValueError("Supply exactly one drawing bank to a visual adapter")
        if tokens.ndim != 2 or not 1 <= tokens.size(1) <= language.cfg.context:
            raise ValueError("Unsupported sequence")
        if (steps is not None) != (cache is not None and bool(cache)):
            raise ValueError("Cached decoding needs per-request positions")
        x = F.embedding(tokens.clamp_max(V - 1), table)
        affinity = None
        if self.eyes is not None:
            if images is None:
                images = self.eyes.embed(occ.features)
            active = (tokens - V).clamp_min(0)
            projected = images.gather(1, active[:, :, None].expand(-1, -1, images.size(-1)))
            x = torch.where((tokens >= V)[:, :, None], projected, x)
            if steps is None:
                affinity = occ.cues()
        if steps is None:
            cs = language.cs[:, : tokens.size(1)]
        else:
            if tokens.size(1) != 1:
                raise ValueError("Append one action")
            cs = language.cs[:, steps].unsqueeze(2)
        for i, j in enumerate(language.route):
            x = attend(language.layers[j], self.updates[j], x, cs, cache, i, visible)
            if affinity is not None and str(i) in self.eyes.transfers:
                x = self.eyes.transfer(x, occ, affinity, i)
        return language.out_norm(x)

    def keys(self, states, occ=None, *, use_field=False):
        if self.eyes is None:
            return None
        z = self.eyes.key(occ.gather(states))
        z = z.float() if z.dtype in (torch.float16, torch.bfloat16) else z
        if not use_field:
            return Keys(z, occ)
        with torch.autocast(z.device.type, enabled=False):
            basis = walsh_basis(z.size(1), z)
            projected = z.masked_fill(~occ.present[:, :, None], 0).transpose(-2, -1) @ basis
        return Keys(z, occ, basis, projected)

    def score(self, table, h, keys=None, owner=None, edit=None):
        """In the field path compute qᵀ(KᵀH) first. No occurrence scores precede this field."""
        raw = F.linear(h, table[: END + 1])
        if raw.dtype in (torch.bfloat16, torch.float16):
            raw = raw.float()
        if keys is None:
            if self.eyes is not None:
                raise ValueError("Missing prompt keys")
            return Scores(raw)
        gate = self.eyes.gate(h).squeeze(-1).to(raw.dtype)
        occ = keys.occurrences
        q = self.eyes.query(h).to(raw.dtype) / math.sqrt(keys.values.size(-1))
        with torch.autocast(h.device.type, enabled=False):
            z = keys.values if keys.projected is None else keys.projected
            r = occ.present
            obj = occ.objects
            if owner is not None:
                z, r, obj = z[owner], r[owner], obj[owner]
            if keys.projected is None:
                if edit is not None:
                    raise ValueError("Edits require a visual field")
                field = None
                scores = (q.unsqueeze(1) @ z.transpose(-2, -1)).squeeze(1)
            else:
                field = (q.unsqueeze(1) @ z).squeeze(1)
                if edit is not None:
                    field = edit(field.clone())
                    if (
                        field.shape != (len(h), keys.basis.size(-1))
                        or field.dtype != raw.dtype
                        or not torch.isfinite(field).all()
                    ):
                        raise ValueError(
                            "Expected a finite replacement field of identical shape and type"
                        )
                scores = field @ keys.basis.T
        return Scores(raw, gate, scores.masked_fill(~r, -torch.inf), obj, field)
