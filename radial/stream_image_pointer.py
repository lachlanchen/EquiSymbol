"""Allocate probability to intervals in the original images of a document.

The selector receives visual measurements and, optionally, the last causal
attention rows. It never reads answer spellings or a closed list of choices.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .stream_language import rotate, frequencies
from .stream_selection_input import INTERVAL, CELLS
from .stream_pointer_vision import AUX, LOCAL
from .stream_pointer_attention import WIDTHS, MAX_WIDTH, DEPTH

DIM = 128
HEADS = 4
INTERACTION = 32
DROPOUT = 0.1


class Page(NamedTuple):
    source: torch.Tensor  # B,T batch-local physical keys
    layout: torch.Tensor  # B,T,48 structural observations, bytes
    attention: torch.Tensor | None  # B,T,H negative log2 mass, in sixths of a bit
    sizes: torch.Tensor  # B,2 question and article length

    def to(self, device):
        return Page(*(x.to(device, non_blocking=True) if x is not None else None for x in self))


class Context(nn.Module):
    """A shifted pointwise convolution, rotary attention and gated expansion."""

    def __init__(self, step):
        super().__init__()
        self.d = step
        self.normalize = nn.LayerNorm(DIM)
        self.nearby = nn.Linear(DIM, DIM * 2)
        self.mix = nn.Linear(DIM, DIM)
        self.qkv = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, DIM * 3, bias=False))
        self.projection = nn.Linear(DIM, DIM, bias=False)
        self.expand = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, DIM * 4))
        self.project = nn.Linear(DIM * 2, DIM)
        self.reg = nn.Dropout(DROPOUT)

    def forward(self, x, valid, cs):
        b, t, _ = x.shape
        step = min(self.d, t - 1)
        update, gate = self.nearby(self.normalize(x)).chunk(2, dim=-1)
        before, middle, after = (update * valid[..., None]).split([40, 48, 40], dim=-1)
        patch = torch.cat(
            (
                F.pad(before[:, : t - step], (0, 0, step, 0)),
                middle,
                F.pad(after[:, step:], (0, 0, 0, step)),
            ),
            dim=-1,
        )
        x = x + self.reg(self.mix(patch * F.silu(gate)))
        q, k, v = self.qkv(x).view(b, t, 3, HEADS, DIM // HEADS).unbind(2)
        cs = cs.to(q.dtype)
        y = F.scaled_dot_product_attention(
            rotate(q, cs).transpose(1, 2),
            rotate(k, cs).transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=valid[:, None, None, :],
        )
        x = x + self.reg(self.projection(y.transpose(1, 2).reshape(b, t, DIM)))
        u, z = self.expand(x).chunk(2, dim=-1)
        return x + self.reg(self.project(F.silu(u) * z))


def joint(first, last, q, k, prior, lo, total):
    """Evaluate the diagonal band without a full quadratic matrix.

    For every W consecutive starts, all legal endpoints fit into the same
    group or its successor. Offset j in row i selects column i+j there.
    Memory is O(TW) for both values and gradients.
    """
    b, t, h = q.shape
    w = prior.numel()
    pad = (-t) % w
    count = (t + pad) // w
    a = F.pad(q, (0, 0, 0, pad)).reshape(b, count, w, h)
    z = F.pad(k, (0, 0, 0, pad + w)).unfold(1, w * 2, w).transpose(2, 3)
    matrix = a @ z.transpose(-1, -2)
    diagonal = torch.arange(w, device=q.device)
    band = diagonal[:, None] + diagonal[None, :]
    dots = matrix.gather(3, band[None, None].expand(b, count, -1, -1)).reshape(b, count * w, w)[:, :t]
    right = F.pad(last, (0, w - 1)).unfold(1, w, 1)
    score = dots.float() * (h**-0.5) + first[..., None].float() + right.float() + prior.float()
    start = torch.arange(t, device=q.device)
    can_start = start[None, :] >= lo[:, None]
    can_end = start[None, :, None] + diagonal < total[:, None, None]
    return score.masked_fill(~(can_start[:, :, None] & can_end), -torch.inf).flatten(1)


def marginal(logits, locations):
    """Negative log mass of all exact intervals. A -1 only pads the label list."""
    if locations.ndim != 2 or not locations.shape[1] or locations.size(0) != logits.size(0):
        raise ValueError("Provide a set of locations per question")
    chosen = logits.gather(1, locations.clamp_min(0)).masked_fill(locations < 0, -torch.inf)
    return logits.logsumexp(-1) - chosen.logsumexp(-1)


class Pointer(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.width = WIDTHS[arm]
        self.ink = nn.Sequential(nn.Linear(LOCAL, DIM, bias=False), nn.LayerNorm(DIM))
        self.form = nn.Linear(AUX, DIM)
        self.mass = nn.Linear(MAX_WIDTH, DIM, bias=False)
        self.context = nn.ModuleList([Context(d) for d in (1, 2, 4, 1)])
        self.edges = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, 2 * INTERACTION + 2))
        self.length = nn.Parameter(-torch.arange(1, INTERVAL + 1).float().log())
        self.register_buffer("rope", frequencies(DIM // HEADS, CELLS, 10000.0), persistent=False)
        self.register_buffer("scale", torch.tensor([8.0] * 128 + [1.0] * 256), persistent=False)
        if not self.width:
            self.mass.requires_grad_(False)

    def dimensions(self):
        total = sum(p.numel() for p in self.parameters())
        inactive = (MAX_WIDTH - self.width) * DIM
        return dict(stored=total, effective=total - inactive, inactive=inactive, observations=self.width)

    def forward(self, page, bank, *, suppress=False):
        keys, aux, attention, sizes = page
        b, t = keys.shape
        if not 2 <= t <= CELLS or aux.shape != (b, t, AUX) or sizes.shape != (b, 2):
            raise ValueError("Question and page require two through 960 cells")
        lo = sizes[:, 0]
        n = sizes.sum(-1)
        valid = torch.arange(t, device=keys.device)[None, :] < n[:, None]
        shapes = self.ink(bank[keys].float() * self.scale)
        x = shapes + self.form(aux.float() / 255.0)
        if self.width and not suppress:
            if attention is None or attention.shape != (b, t, self.width):
                raise ValueError("Missing last-query observations")
            log = n.float().log2()[:, None, None] - attention.float() / DEPTH
            log = log.clamp(-12, 10) / 4
            x = x + self.mass(F.pad(log, (0, MAX_WIDTH - self.width)))
        for block in self.context:
            x = block(x, valid, self.rope[:, :t])
        first, last, q, k = self.edges(x).split([1, 1, INTERACTION, INTERACTION], -1)
        return joint(first.squeeze(-1), last.squeeze(-1), q, k, self.length, lo, n)
