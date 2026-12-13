"""Learnable mixed alphabet for the frozen text network.

The reference states are the states of earlier physical occurrences. The
reply channel can address a symbol repeatedly without inventing a codepoint.
"""

from __future__ import annotations

import math
from torch import nn
from torch.nn import functional as F
import torch

from .stream_foreign import Reader, attention
from .stream_foreign_words import FIRST, CONTEXT
from .stream_local_words import PICTURES
from .stream_match_router import Routed, Router
from .stream_visual_match import CHANNELS, OLD, STYLE

VARIANTS = ("direct", "handles", "small")


class Dialogue(Reader):
    def __init__(self, config, variant):
        if variant not in VARIANTS:
            raise ValueError("Unknown visual interface")
        # Register common trainable blocks in identical RNG order.
        compare = Router()
        super().__init__(config, config.hidden_size + CHANNELS, handles=variant == "handles")
        self.variant = variant
        self.compare = compare
        if variant == "small":
            # Same native columns up to the change in fan-in.
            first = nn.Linear(CHANNELS, self.project[0].out_features, bias=False)
            with torch.no_grad():
                first.weight.copy_(
                    self.project[0].weight[:, -CHANNELS:] * math.sqrt(self.dim / CHANNELS)
                )
            self.project[0] = first
            self.dim = CHANNELS

    def embed(self, vectors, *, noid=False):
        if vectors.ndim != 3 or vectors.size(-1) != self.dim or not 1 <= vectors.size(1) <= PICTURES:
            raise ValueError("Wrong optical representation")
        # Separate style probabilities from bounded stroke descriptors.
        style = vectors[..., -STYLE:].float()
        style = style.softmax(-1).masked_fill(~style.ne(0).any(-1, keepdim=True), 0.0)
        features = torch.cat((vectors[..., :-STYLE], style), -1)
        latent = F.layer_norm(self.project(features).float(), (self.width,), eps=1e-8)
        glyph = self.sign + 0.018 * latent
        if self.variant != "small":
            glyph = glyph + 0.012 * math.sqrt(self.width) * vectors[..., : self.width]
        if not noid:
            glyph = glyph + 0.018 * self.labels[: vectors.size(1)]
        return glyph

    def memory(self, occ):
        sensors = occ.features[..., -CHANNELS:]
        return Routed(
            occ.index, occ.present, occ.objects, sensors[..., :OLD], sensors[..., OLD:], self.compare
        )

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
                affinity = self.memory(occ).cues()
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
