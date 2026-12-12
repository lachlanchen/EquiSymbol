"""Trainable, request-local extension of the frozen language partner.

Parameters in this module are independent of token inventory and the number
of different drawings in the corpus. An occurrence is a causal attention
position. Its return value is the corresponding image in the caller's bank.
"""

from __future__ import annotations
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .stream_foreign_words import FIRST, CONTEXT
from .stream_interleaved import Occurrences, Keys, delta, walsh_basis
from .stream_local_words import PICTURES
from .stream_partner import CLOSE, OPEN


@dataclass
class Probabilities:
    logits: torch.Tensor
    gate: torch.Tensor | None = None
    slots: torch.Tensor | None = None
    objects: torch.Tensor | None = None
    field: torch.Tensor | None = None

    def loss(self, targets):
        """Per-step NLL, including probability of choosing the correct channel."""
        image = targets >= FIRST
        normal = F.cross_entropy(self.logits, targets.masked_fill(image, 0), reduction="none")
        if self.gate is None:
            return normal.masked_fill(image, torch.inf)
        right = (self.objects == (targets - FIRST)[:, None]) | ~image[:, None]
        # The unselected image term must remain differentiable for text targets.
        pooled = torch.logsumexp(self.slots.masked_fill(~right, -torch.inf), dim=-1)
        picture = torch.logsumexp(self.slots, dim=-1) - pooled
        return torch.where(image, picture + F.softplus(-self.gate), normal + F.softplus(self.gate))

    def best(self):
        a, text = self.logits.max(-1)
        val = a - self.logits.logsumexp(-1)
        if self.gate is None:
            return text, val
        # Accumulate duplicate values before the argmax. Local IDs are contiguous
        # in order of first occurrence, starting at zero. Text wins exact ties.
        local = self.slots.softmax(-1)
        merged = torch.zeros_like(local).scatter_add_(1, self.objects, local)
        p, i = merged.max(-1)
        image = p.log() + F.logsigmoid(self.gate)
        ordinary = val + F.logsigmoid(-self.gate)
        return torch.where(image > ordinary, FIRST + i, text), torch.maximum(image, ordinary)


class Update(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.hidden_size
        self.q = delta(d, 4, config.num_attention_heads * config.head_dim)
        self.v = delta(d, 4, config.num_key_value_heads * config.head_dim)


def attention(layer, update, x, rotary, cache, i, visible):
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb

    b, length, _ = x.shape
    y = layer.input_layernorm(x)
    a = layer.self_attn
    q = a.q_proj(y)
    v = a.v_proj(y)
    if update is not None:
        q = q + 2 * update.q(y)
        v = v + 2 * update.v(y)
    form = (b, length, -1, a.head_dim)
    q = a.q_norm(q.view(form)).transpose(1, 2)
    k = a.k_norm(a.k_proj(y).view(form)).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *rotary)
    v = v.view(form).transpose(1, 2)
    initial = True
    if cache is not None:
        if i in cache:
            initial = False
            prev_k, prev_v = cache[i]
            k = torch.cat((prev_k, k), 2)
            v = torch.cat((prev_v, v), 2)
        cache[i] = k, v
    # Mask padding only when appending beyond the right-padded prompts.
    # At prefill all live inputs precede the first pad in their row.
    out = F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=visible,
        is_causal=initial,
        scale=a.scaling,
        enable_gqa=a.num_key_value_groups != 1,
    )
    x = x + a.o_proj(out.transpose(1, 2).reshape(b, length, -1))
    return x + layer.mlp(layer.post_attention_layernorm(x))


class Reader(nn.Module):
    """Only trainable parts. Do not register the shared frozen model as a child."""

    def __init__(self, config, features, *, handles=False):
        super().__init__()
        d = config.hidden_size
        n = config.num_hidden_layers
        if d % 256 != 0 or features <= d or n < 3 or config.attention_dropout != 0:
            raise ValueError("need vision followed by a handwriting representation")
        self.width = d
        self.dim = features
        self.handles = handles
        self.updates = nn.ModuleList(Update(config) for _ in range(n))
        self.project = nn.Sequential(nn.Linear(features, 96, bias=False), nn.Linear(96, d, bias=False))
        self.sign = nn.Parameter(torch.empty(d))
        nn.init.normal_(self.sign, std=0.012)
        self.transfers = nn.ModuleDict({str(j): delta(d * 5, 24, d) for j in (n // 3, 2 * n // 3)})
        # Rows of the nonconstant part of the Walsh basis. Unit RMS like
        # the other components before the embedding scale is applied.
        labels = walsh_basis(PICTURES, torch.zeros(1)).repeat(1, d // 256) * 16.0
        self.register_buffer("labels", labels, persistent=False)
        if not handles:
            self.gate = nn.Linear(d, 1)
            self.key = nn.Linear(d, 96, bias=False)
            self.query = nn.Linear(d, 96, bias=False)

    @property
    def learned(self):
        return sum(x.numel() for x in self.parameters())

    def embed(self, vectors, *, noid=False):
        if vectors.ndim != 3 or vectors.size(-1) != self.dim or not 1 <= vectors.size(1) <= PICTURES:
            raise ValueError("wrong temporary alphabet")
        combined = self.project(vectors).float()
        normalized = F.layer_norm(combined, (self.width,), eps=1e-8)
        fixed = vectors[..., : self.width] * math.sqrt(self.width)
        glyph = self.sign + 0.018 * normalized + 0.012 * fixed
        if not noid:
            glyph = glyph + 0.018 * self.labels[: vectors.size(1)]
        return glyph

    def transfer(self, x, occ, scores, i):
        z = F.layer_norm(occ.gather(x).float(), (self.width,)).to(x.dtype)
        local = (scores.to(x.dtype) @ z).reshape(len(x), -1, 5 * self.width)
        residual = self.transfers[str(i)](local).to(x.dtype)
        residual = residual.masked_fill(~occ.present[..., None], 0)
        return torch.scatter_add(x, 1, occ.index[..., None].expand_as(residual), residual)

    def states(
        self,
        language,
        ids,
        occ=None,
        *,
        cache=None,
        steps=None,
        visible=None,
        images=None,
        noid=False,
        disabled=False,
    ):
        """Process a prompt, a teacher-forced response, or one cached continuation.

        Passing disabled=True with ordinary text runs just the frozen text
        layers. One-dimensional position ids on all three rotary axes apply
        to every symbol including each one-position local picture.
        """
        if (occ is None) != disabled or (steps is not None) != (cache is not None and bool(cache)):
            raise ValueError("bad visual context or incomplete cache")
        if ids.ndim != 2 or not 1 <= ids.size(1) <= CONTEXT:
            raise ValueError("invalid prompt length")
        if (steps is not None and ids.size(1) != 1) or (steps is None and visible is not None):
            raise ValueError("supply visibility only for cached single-query steps")
        x = language.embed_tokens(ids if disabled else ids.masked_fill(ids >= FIRST, 0))
        affinity = None
        if not disabled:
            if images is None:
                images = self.embed(occ.features, noid=noid)
            slots = (ids - FIRST).clamp_min(0)
            projected = images.gather(1, slots[..., None].expand(-1, -1, self.width))
            x = torch.where((ids >= FIRST)[..., None], projected.to(x.dtype), x)
            if steps is None:
                # Only the independent stroke component determines similarity.
                raw = Occurrences(occ.index, occ.present, occ.objects, occ.features[..., self.width :])
                affinity = raw.cues()
        if steps is None:
            pos = torch.arange(ids.size(1), device=ids.device).expand_as(ids)
        else:
            pos = steps[:, None]
        rotations = language.rotary_emb(x, pos[None].expand(3, -1, -1))
        for i, layer in enumerate(language.layers):
            x = attention(layer, None if disabled else self.updates[i], x, rotations, cache, i, visible)
            if affinity is not None and str(i) in self.transfers:
                x = self.transfer(x, occ, affinity, i)
        return language.norm(x)

    def keys(self, states, occ, *, use_field=True):
        if self.handles:
            return None
        values = self.key(occ.gather(states)).float()
        if not use_field:
            return Keys(values, occ)
        with torch.autocast(values.device.type, enabled=False):
            basis = walsh_basis(values.size(1), values)
            projected = values.masked_fill(~occ.present[..., None], 0).transpose(1, 2) @ basis
        return Keys(values, occ, basis, projected)

    def score(self, language, h, keys=None, *, owner=None, edit=None):
        """Tied lexical weight. The local channel may be edited in field space."""
        if (keys is None) != self.handles:
            raise ValueError("missing or spurious outputs")
        words = F.linear(h, language.embed_tokens.weight[: CLOSE + 1]).float()
        words[:, OPEN] = -torch.inf
        if keys is None:
            if edit is not None:
                raise ValueError("no local output in the written reference control")
            return Probabilities(words)
        gate = self.gate(h).squeeze(-1).float()
        query = self.query(h).float() / math.sqrt(keys.values.size(-1))
        with torch.autocast(h.device.type, enabled=False):
            matrix = keys.values.transpose(1, 2) if keys.projected is None else keys.projected
            occ = keys.occurrences
            present, objects = occ.present, occ.objects
            if owner is not None:
                matrix, present, objects = matrix[owner], present[owner], objects[owner]
            field = (query[:, None] @ matrix).squeeze(1)
            if keys.projected is None:
                if edit is not None:
                    raise ValueError("require field before intervention")
                slots, field = field, None
            else:
                if edit is not None:
                    updated = edit(field.clone())
                    if (
                        updated.shape != field.shape
                        or updated.dtype != field.dtype
                        or not torch.isfinite(updated).all()
                    ):
                        raise ValueError("bad picture intervention")
                    field = updated
                slots = field @ keys.basis.T
        return Probabilities(words, gate, slots.masked_fill(~present, -torch.inf), objects, field)
