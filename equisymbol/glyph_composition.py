"""An autoregressive writer over original visual intervals and a tiny ink palette.

Input, output and feedback refer to whole rectangles. No location chosen for
an earlier action is fed to the next one. Emitting exactly the same marks by
different routes therefore gives the same history, even for an unseen shape.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn
import torch.nn.functional as F

D = 128
GROUP = 4
NHEAD = 4
KEY = 96
LITERALS = 3
WINDOW = 4096
STEPS = 64
SAMPLES = 4
SCALE = 12.0


def offsets(width):
    """Four regularly spaced samples, incl. both ends of nonempty spans."""
    n = (width - 1).clamp_min(0)
    slots = torch.arange(SAMPLES, device=n.device)
    return (n[..., None] * slots) // (SAMPLES - 1)


def bounded(a):
    return SCALE * torch.tanh(a.float() / SCALE)


class Field(NamedTuple):
    values: torch.Tensor  # contextual address, per mark
    valid: torch.Tensor
    keys: torch.Tensor  # [b,3,n,key]


class Scores(NamedTuple):
    gate: torch.Tensor  # [b,t, stop / single / multi / each literal]
    pointer: torch.Tensor  # [b,t, point / start / finish,n]


def fourier(place):
    # No table indexed by a symbol, a book or a task.
    k = torch.arange(8, device=place.device, dtype=torch.float)
    phase = place.float()[..., None] * torch.exp2(-1.5 * k)
    return torch.cat((phase.sin(), phase.cos()), dim=-1)


def braid(x):
    """Rotate a quarter of the features toward each neighbour without wrap."""
    a, b, c = x.split([D // 4, D // 4, D // 2], -1)
    return torch.cat((F.pad(a[:, :-1], (0, 0, 1, 0)), F.pad(b[:, 1:], (0, 0, 0, 1)), c), -1)


class Neighbours(nn.Module):
    def __init__(self):
        super().__init__()
        self.open = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 2 * D))
        self.mix = nn.Linear(D, D, bias=False)

    def forward(self, x, active):
        a, b = self.open(x).chunk(2, -1)
        return x + self.mix(F.silu(a) * braid(b * active))


def heads(x):
    return x.unflatten(-1, (NHEAD, -1)).transpose(1, 2)


def rotate(z, phase):
    c, s = phase
    x, y = z.chunk(2, -1)
    return torch.cat((x * c - y * s, x * s + y * c), -1)


def rotary(x):
    f = torch.arange(D // NHEAD // 2, device=x.device, dtype=torch.float)
    p = torch.arange(x.size(1), device=x.device, dtype=torch.float)
    phase = p[:, None] * torch.exp2(-0.75 * f)
    return phase.cos().to(x.dtype), phase.sin().to(x.dtype)


def attention(q, k, v, mask=None, causal=False):
    a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
    return a.transpose(1, 2).flatten(-2)


class Block(nn.Module):
    def __init__(self, write=False):
        super().__init__()
        self.self_qkv = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 3 * D, bias=False))
        self.out = nn.Linear(D, D, bias=False)
        if write:
            self.query = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D, bias=False))
            self.context = nn.Linear(D, 2 * D, bias=False)
            self.join = nn.Linear(D, D, bias=False)
        self.ff = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 320), nn.GELU(), nn.Linear(320, D))

    def forward(self, x, phase, mask, source=None):
        q, k, v = map(heads, self.self_qkv(x).chunk(3, -1))
        read = source is None
        att = attention(rotate(q, phase), rotate(k, phase), v, mask if read else None, not read)
        x = x + self.out(att)
        if not read:
            q = heads(self.query(x))
            k, v = map(heads, self.context(source).chunk(2, -1))
            x = x + self.join(attention(q, k, v, mask))
        return x + self.ff(x)


class Composer(nn.Module):
    """Read any supplied ordered visual stream, then emit a sequence of strips."""

    def __init__(self):
        super().__init__()
        self.visual = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, D), nn.LayerNorm(D))
        self.location = nn.Linear(32, D, bias=False)
        self.left = Neighbours()
        self.down = nn.Linear(D * GROUP, D)
        self.enc = nn.ModuleList(Block() for _ in range(3))
        self.up = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D * GROUP))
        self.right = Neighbours()
        self.clean = nn.LayerNorm(D)
        self.keys = nn.Linear(D, 3 * KEY, bias=False)
        self.feedback = nn.Sequential(nn.Linear(SAMPLES * D + 16, D), nn.LayerNorm(D))
        self.start = nn.Parameter(torch.randn(D))
        self.dec = nn.ModuleList(Block(True) for _ in range(3))
        self.ready = nn.LayerNorm(D)
        self.queries = nn.Linear(D, 3 * KEY)
        self.gate = nn.Linear(D, 3 + LITERALS)

    def encode(self, observations, lengths):
        """Pad source to a multiple of GROUP. Ignore all marks past lengths."""
        b, n, c = observations.shape
        if n % GROUP or n > WINDOW or c != 384 or n < GROUP:
            raise ValueError("Expected complete visual blocks")
        x = self.visual(observations.float())
        p = torch.arange(n, device=x.device)[None].expand(b, n)
        r = (lengths[:, None] - 1) - p
        mask = r >= 0
        features = self.location(torch.cat((fourier(p), fourier(r)), -1))
        local = self.left(x + features, mask[..., None])
        g = self.down((local * mask[..., None]).reshape(b, n // GROUP, -1))
        active = mask[:, None, None, ::GROUP]
        phase = rotary(g)
        for block in self.enc:
            g = block(g, phase, active)
        field = self.clean(self.right(local + self.up(g).view(b, n, D), mask[..., None]))
        ptr = self.keys(field).view(b, n, 3, KEY).transpose(1, 2)
        return Field(field, mask, ptr)

    def visible(self, samples, widths):
        """The caller provides only marks inside the previous emissions."""
        h = self.visual(samples.float()).flatten(-2)
        x = self.feedback(torch.cat((h, fourier(widths).to(h.dtype)), dim=-1))
        return torch.cat((self.start.to(x.dtype).expand(x.shape[0], 1, -1), x), 1)

    def decode(self, field, visible, last=False):
        x = visible
        phase = rotary(x)
        for block in self.dec:
            x = block(x, phase, field.valid[:, None, None, :], field.values)
        y = self.ready(x[:, -1:] if last else x)
        q = self.queries(y).view(y.shape[0], y.shape[1], 3, KEY).transpose(1, 2)
        z = (q @ field.keys.transpose(-2, -1)).transpose(1, 2)
        return Scores(bounded(self.gate(y)), bounded(z * (KEY**-0.5)))

    def forward(self, obs, lengths, samples, widths):
        return self.decode(self.encode(obs, lengths), self.visible(samples, widths))


def mark_law(scores, valid):
    """Return normalized location factors. Compute Z by summing strict suffixes."""
    valid = valid[:, None, :]
    p, u, v = scores.pointer.float().unbind(-2)
    left = u.exp() * valid
    right = v.exp() * valid
    suffix = right.flip(-1).cumsum(-1).flip(-1)
    multi = (left[..., :-1] * suffix[..., 1:]).sum(-1)
    # Masking singleton requests is useful for taking direct pen input.
    g = scores.gate.float()
    legal = valid.sum(-1) > 1
    gate = torch.cat(
        (g[..., :2], g[..., 2:3].masked_fill(~legal[..., None], -torch.inf), g[..., 3:]), -1
    )
    point = F.log_softmax(p.masked_fill(~valid, -torch.inf), -1)
    return F.log_softmax(gate, -1), point, u, v, multi.clamp_min(1.0e-20).log()


def log_mass(scores, valid, width, starts, amount, literal, *, combine=True):
    """Log probability of each teacher emission under its specified segmentation.

    starts holds every matching position, including overlapping occurrences.
    An unobserved literal is -1. First is scored at its first physical source
    position when one exists, even when a matching literal is also available.
    """
    g, point, u, v, z = mark_law(scores, valid)
    j = torch.arange(starts.shape[-1], device=starts.device)
    keep = j < amount[..., None] if combine else (j == 0) & (amount[..., None] > 0)
    i = starts.long().masked_fill(~keep, 0)
    end = i + (width.long() - 1).clamp_min(0)[..., None]
    lcopy = point.gather(-1, i) + g[..., 1, None]
    lspan = u.gather(-1, i) + v.gather(-1, end) + (g[..., 2] - z)[..., None]
    addresses = torch.where(width[..., None] == 1, lcopy, lspan)
    marked = literal >= 0 if combine else (literal >= 0) & (amount == 0)
    lit = g[..., 3:].gather(-1, literal.long().clamp_min(0)[..., None]).squeeze(-1)
    residual = torch.where(width == 0, g[..., 0], lit.masked_fill(~marked, -torch.inf))
    mass = torch.cat((residual[..., None], addresses.masked_fill(~keep, -torch.inf)), -1)
    return torch.logsumexp(mass, -1)
