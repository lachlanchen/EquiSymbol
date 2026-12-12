"""Reading a name and composing text with any number of in-line pictures.

The image gate remains exterior to the two ways of spelling an ordinary
piece. All instances of the same piece add their mass before decoding.
A response is never included in the set of addressable text positions.
"""

from __future__ import annotations
from dataclasses import dataclass, replace
import math
import torch
from torch import nn
from torch.nn import functional as F
from .stream_codec import END, LIMIT, V
from .stream_interleaved import Adapter, Scores
from .stream_mix_decode import Decoder


class Reference(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.key = nn.Linear(width, 96, bias=False)
        self.query = nn.Linear(width, 96, bias=False)
        self.gate = nn.Linear(width, 1)
        nn.init.constant_(self.gate.bias, -1.0)

    def prepare(self, token, lengths, hidden):
        ok = (torch.arange(token.size(1), device=token.device) < lengths[:, None]) & (token < LIMIT)
        return TextKeys(token.masked_fill(~ok, 0), ok, self.key(hidden))

    def distribution(self, x, keys, packing=None):
        # The rectangular query block avoids duplicating a page once per reply word.
        g = self.gate(x).flatten().float()
        q = self.query(x)
        if packing is not None:
            owner, offset, n = packing
            rectangular = q.new_zeros((len(keys.keys), n, q.size(-1)))
            rectangular[owner, offset] = q
        else:
            rectangular = q[:, None]
        scores = (rectangular @ keys.keys.transpose(-1, -2)).float() / math.sqrt(q.size(-1))
        if packing is not None:
            scores = scores[owner, offset]
            ok = keys.valid[owner]
            ids = keys.ids[owner]
        else:
            scores = scores[:, 0]
            ok = keys.valid
            ids = keys.ids
        return Copy(g, scores, ids, ok)


@dataclass
class TextKeys:
    ids: torch.Tensor
    valid: torch.Tensor
    keys: torch.Tensor


@dataclass
class Copy:
    gate: torch.Tensor
    logits: torch.Tensor
    ids: torch.Tensor
    valid: torch.Tensor

    def weights(self):
        supported = self.valid.any(-1)
        # A safe dummy reduction when the page contains only pictures.
        allowed = self.logits.masked_fill(~self.valid, -torch.inf)
        allowed = torch.where(supported[:, None], allowed, torch.zeros_like(allowed))
        log_gate = F.logsigmoid(self.gate).masked_fill(~supported, -torch.inf)
        log_gen = F.logsigmoid(-self.gate).masked_fill(~supported, 0)
        return log_gate, log_gen, allowed

    def combine(self, original: Scores):
        """Dense top-one path. Sum by *output* piece including repeated input positions."""
        g, d, s = self.weights()
        mass = s.softmax(-1).masked_fill(~self.valid, 0)
        pooled = original.words.new_zeros(original.words.shape).scatter_add(1, self.ids, mass)
        words = torch.logaddexp(original.words.log_softmax(-1) + d[:, None], g[:, None] + pooled.log())
        return replace(original, words=words)

    def loss(self, original: Scores, y):
        """Exact training path, without materializing the extra vocabulary-sized table."""
        g, d, s = self.weights()
        match = self.valid & (self.ids == y[:, None])
        present = match.any(-1)
        selected = s.masked_fill(~match & present[:, None], -torch.inf)
        log_match = selected.logsumexp(-1) - s.logsumexp(-1)
        via_source = (g + log_match).masked_fill(~present, -torch.inf)
        regular = F.cross_entropy(original.words, y.clamp_max(END), reduction="none")
        text = -torch.logaddexp(d - regular, via_source)
        if original.gate is None:
            return text.masked_fill(y >= V, torch.inf)
        visual = y >= V
        image_mask = original.ids == (y - V)[:, None]
        sel = original.slots.masked_fill(~image_mask & visual[:, None], -torch.inf)
        picture = original.slots.logsumexp(-1) - sel.logsumexp(-1)
        return torch.where(
            visual, picture + F.softplus(-original.gate), text + F.softplus(original.gate)
        )


@dataclass
class PageKeys:
    art: object
    words: TextKeys | None

    @property
    def basis(self):
        return self.art.basis

    @property
    def occurrences(self):
        return self.art.occurrences


class Session:
    """Per-request state. The same updates act before and after consulting a page."""

    def __init__(self, edition, tokens, lengths, drawing):
        self.base = edition.art if drawing else edition.plain
        self.training = edition.training
        self.eyes = self.base.eyes
        self.source = edition.source
        self.tokens = tokens
        self.lengths = lengths
        self.states = self.base.states
        self.copy = None

    def keys(self, h, occ, *, use_field=False):
        return PageKeys(
            self.base.keys(h, occ, use_field=use_field),
            None if self.source is None else self.source.prepare(self.tokens, self.lengths, h),
        )

    def score(self, table, value, keys, edit=None):
        raw = self.base.score(table, value, keys.art, edit=edit)
        if keys.words is None:
            return raw
        self.copy = self.source.distribution(value, keys.words)
        return self.copy.combine(raw)


class Edition(nn.Module):
    def __init__(self, config, art, *, copy):
        super().__init__()
        if not isinstance(art, Adapter) or art.eyes is None:
            raise ValueError("Expected the trained picture module")
        self.art = art
        self.source = Reference(config.width) if copy else None
        plain = Adapter(config)
        plain.updates = art.updates
        # This object is a view of the very same weights. Register them once.
        object.__setattr__(self, "plain", plain)

    @property
    def learned(self):
        return sum(p.numel() for p in self.parameters())

    def loss(self, network, table, batch, lengths, offset, n):
        b = batch
        a = Session(self, b.ids, lengths, b.occ is not None)
        h = a.states(network, table, b.ids, b.occ)
        v = h[b.owner, b.slot]
        keys = a.keys(h, b.occ)
        unpooled = a.base.score(table, v, keys.art, b.owner)
        if keys.words is not None:
            weights = self.source.distribution(v, keys.words, (b.owner, offset, n))
            loss = weights.loss(unpooled, b.target)
        else:
            loss = unpooled.loss(b.target)
        # The units are deliberately separate. Each title and each complete
        # illustrated answer receive a single vote, independent of their lengths.
        return loss.new_zeros(len(b.ids)).scatter_add_(0, b.owner, loss) / b.size

    def decoder(self, network, table, prompt):
        return Decoder(
            network, Session(self, prompt.tokens, prompt.lengths, prompt.occurrences is not None), table
        )
