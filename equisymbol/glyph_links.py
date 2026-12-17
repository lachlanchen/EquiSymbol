"""Page-local messages between groups of identical pictures before visual downsampling.

The four scales compare raw rectangles. No visual identity is a learned
embedding address. The writer receives endpoint locations alone.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load

from .glyph_composition import Composer, D, Field, GROUP, KEY, WINDOW, fourier, rotary
from .strip_writer import Writer, checked, optical, palette


SCALES = (1, 2, 4, 8)
EDGES = 2 * len(SCALES)
ARMS = ("present", "linked")


def ends(symbols):
    """Exact endpoint links. Adjacent and overlapping runs count.

    Symbols are local equivalence class indices, never optical model codes.
    Doubling pairs of ranks gives an exact class for each concatenation.
    Positive and negative ids and nonconsecutive labels are all valid.
    """
    x = np.asarray(symbols)
    if x.ndim != 1 or x.dtype.kind not in "iu" or len(x) > WINDOW:
        raise ValueError("Expected up to 4096 equivalence class indices")
    n = len(x)
    links = np.full((n, EDGES), -1, dtype="<i2")
    for col, k in enumerate(SCALES):
        if len(x) <= 1:
            break
        # Stable sort gives the earliest and latest endpoint for every class.
        order = x.argsort(kind="stable")
        key = x[order]
        start = np.r_[0, 1 + np.flatnonzero(key[1:] != key[:-1])]
        codes = np.cumsum(np.r_[0, (key[1:] != key[:-1]).astype(np.int32)], dtype=np.int32)
        relative = np.empty(len(x), dtype=np.int32)
        relative[order] = codes
        lo = order[start[relative]]
        hi = order[(np.r_[start[1:], len(x)] - 1)[relative]]
        i = np.arange(len(x))
        links[k - 1 :, 2 * col] = np.where(lo < i, lo + k - 1, -1)
        links[k - 1 :, 2 * col + 1] = np.where(hi > i, hi + k - 1, -1)
        if 2 * k > n:
            break
        # At most 4096**2 pairs of ranks. No collision or integer overflow.
        x = relative[:-k] * WINDOW + relative[k:]
    return links


def links_of(cells):
    """Assign indices by rectangle alone, even if two glyphs have different labels."""
    alphabet = {}
    symbols = [alphabet.setdefault((c.width, c.height, c.rgba), len(alphabet)) for c in cells]
    return ends(np.asarray(symbols, dtype=np.int32))


def location(positions, lengths):
    """Eight smooth real coordinates with high resolution near either end."""
    p = positions.float()
    n = (lengths.float() - 1).clamp(min=1).unsqueeze(1)

    def features(z):
        return [z / n, z / (z + 8), z / (z + 32), z / (z + 128)]

    return torch.stack(features(p) + features((n - p).clamp_min(0)), -1)


class Exchange(nn.Module):
    def __init__(self, arm, width=D):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unknown link rule")
        self.arm = arm
        self.offer = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 16, bias=False))
        self.receive = nn.Linear(EDGES * (16 + 8 + 1), width, bias=False)
        self.update = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.update.weight)

    def forward(self, local, links, lengths):
        b, n, _ = local.shape
        if links.shape != (b, n, EDGES) or lengths.shape != (b,):
            raise ValueError("Inconsistent page dimensions")
        index = torch.arange(n, device=local.device)[None].expand(b, n)
        valid = (index < lengths[:, None])[:, :, None]
        on = (links >= 0) & (links < lengths[:, None, None]) & valid
        m = self.offer(local)
        coords = location(index, lengths)
        msg = torch.cat((m, coords.to(m.dtype), torch.ones_like(m[:, :, :1])), dim=-1)
        if self.arm == "linked":
            i = links.long().masked_fill(~on, 0)
            batch = torch.arange(b, device=local.device)
            take = msg[batch[:, None, None], i]
        else:
            take = msg[:, :, None, :].expand(-1, -1, EDGES, -1)
        signals = take.masked_fill(~on[..., None], 0).flatten(2)
        return local + self.update(F.silu(self.receive(signals))).to(local.dtype)


class Linked(Composer):
    """The one additional residual precedes physical groups of four."""

    def __init__(self, arm):
        super().__init__()
        self.exchange = Exchange(arm)

    @classmethod
    def extend(cls, base, arm):
        net = cls(arm)
        mismatch = net.load_state_dict(base.state_dict(), strict=False)
        assert set(mismatch.missing_keys) == {"exchange." + k for k in net.exchange.state_dict()}
        assert not mismatch.unexpected_keys
        return net.to(next(base.parameters()).device)

    def encode(self, observations, lengths, links):
        b, n, c = observations.shape
        if n % GROUP or n > WINDOW or c != 384 or n < GROUP:
            raise ValueError("Expected full blocks of optical observations")
        x = self.visual(observations.float())
        p = torch.arange(n, device=x.device)[None].expand(b, n)
        r = (lengths[:, None] - 1) - p
        mask = r >= 0
        features = self.location(torch.cat((fourier(p), fourier(r)), -1))
        local = self.left(x + features, mask[..., None])
        local = self.exchange(local, links, lengths)
        g = self.down((local * mask[..., None]).reshape(b, n // GROUP, -1))
        active = mask[:, None, None, ::GROUP]
        phase = rotary(g)
        for block in self.enc:
            g = block(g, phase, active)
        field = self.clean(self.right(local + self.up(g).view(b, n, D), mask[..., None]))
        ptr = self.keys(field).view(b, n, 3, KEY).transpose(1, 2)
        return Field(field, mask, ptr)

    def forward(self, obs, lengths, samples, widths, links):
        return self.decode(self.encode(obs, lengths, links), self.visible(samples, widths))


class LinkedWriter(Writer):
    @classmethod
    def load(cls, *, weights, literals, eye, arm, device="cpu"):
        net = Linked(arm)
        state = load(checked(*weights))
        target = net.state_dict()
        if set(state) != set(target) or any(
            x.dtype != target[k].dtype or x.shape != target[k].shape or not torch.isfinite(x).all()
            for k, x in state.items()
        ):
            raise ValueError("Invalid linked writer")
        net.load_state_dict(state, strict=True)
        return cls(net.requires_grad_(False).eval().to(device), eye, palette(checked(*literals)))

    def observe(self, inputs, n):
        labels = {}
        ids = np.zeros((len(inputs), n), dtype=np.int32)
        links = np.full((len(inputs), n, EDGES), -1, dtype=np.int16)
        for j, x in enumerate(inputs):
            ids[j, : len(x)] = [labels.setdefault(c, len(labels)) for c in x.cells]
            links[j, : len(x)] = links_of(x.cells)
        literals = [labels.setdefault(c, len(labels)) for c in self.literals]
        seen = optical(self.eye, list(labels))
        whole = seen[torch.as_tensor(ids, dtype=torch.long)]
        lengths = torch.tensor([len(x) for x in inputs], device=self.device)
        field = self.net.encode(
            whole.to(self.device), lengths, torch.as_tensor(links, device=self.device)
        )
        return field, whole, seen[literals]
