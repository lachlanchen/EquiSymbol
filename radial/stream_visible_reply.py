"""Visible conditional generation.

Source inputs are observations and structural markers. The recurrent interface
is a row of visible ink summaries and structural events. There is no text
embedding or name classifier in this module.
"""

from __future__ import annotations
from dataclasses import dataclass
from math import sqrt
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .stream_visual_encoder import (
    Configuration as Page,
    Context,
    Paint,
    angles,
    rotate,
    AREA,
    EYE,
    GLYPH,
    PAD,
    TURN,
)

# Actions in the training ledger. Controls are events, never inferred from text.
DRAW, LIFT, HALT, FIND, BREAK, IGNORE = range(6)
# The decoder can distinguish a new message, not the cause of a physical mark.
INK, BEGIN, CLOSED, LOOKUP, FIELD, VOID = range(6)
# Input roles. Positive values identify structural events exclusively.
CELL = 0
SOURCE_PAD = 16


@dataclass(frozen=True)
class Configuration:
    page: Page = Page()
    depth: int = 8
    width: int = 384
    heads: int = 6
    hidden: int = 1024
    pointer: int = 128
    groups: int = 2048
    distance: int = 64

    def __post_init__(self):
        if min(
            self.width, self.heads, self.depth, self.hidden, self.pointer, self.groups, self.distance
        ) < 1 or self.width % (2 * self.heads):
            raise ValueError("Use positive dimensions and complete rotary pairs")


class Canvas(NamedTuple):
    # At a picture event, every part of the state is determined by ink and width.
    ink: torch.Tensor  # B,T,3,256. First, average and last, float [0,1].
    event: torch.Tensor  # B,T. INK for both a lift and a drawing.
    width: torch.Tensor  # B,T. Zero for a control.

    def shift(self):
        return Canvas(
            F.pad(self.ink[:, :-1], (0, 0, 0, 0, 1, 0)),
            F.pad(self.event[:, :-1], (1, 0), value=BEGIN),
            F.pad(self.width[:, :-1], (1, 0)),
        )

    def at(self, i):
        return Canvas(*(q[:, i : i + 1] for q in self))


def gather(x, where):
    return x.gather(1, where.long().unsqueeze(-1).expand(-1, -1, x.shape[-1]))


def summarize(stamps, start, stop):
    """Exact integer-valued sums in FP32 for inclusive intervals of up to 4096 cells."""
    if (
        stamps.dtype != torch.uint8
        or stamps.ndim != 3
        or stamps.shape[-1] != AREA
        or not 0 < stamps.size(1) <= 4096
    ):
        raise ValueError("Supply one row of ink byte stamps per item")
    u = start.long()
    v = stop.long()
    sizes = v - u + 1
    # Up to 1,044,480. A subtraction outside a span cannot leave a rounding residual.
    partial = F.pad(torch.cumsum(stamps, 1, dtype=torch.float32), (0, 0, 1, 0))
    average = (gather(partial, v + 1) - gather(partial, u)) / sizes[..., None]
    return torch.stack((gather(stamps, u).float(), average, gather(stamps, v).float()), 2) / 255.0


def display(stamps, drawn, actions, starts, ends):
    """From observed bytes to a feedback canvas. No answer names or source positions survive."""
    if (
        drawn.dtype != torch.uint8
        or drawn.shape != (*actions.shape, AREA)
        or starts.shape != actions.shape
        or ends.shape != actions.shape
    ):
        raise ValueError("Need one drawing, event and interval per step")
    lift = actions == LIFT
    zero = (actions != DRAW) & ~lift
    selected = summarize(stamps, starts.masked_fill(~lift, 0), ends.masked_fill(~lift, 0))
    single = drawn[:, :, None, :].float() / 255.0
    view = torch.where(lift[..., None, None], selected, single).masked_fill(zero[..., None, None], 0)
    width = torch.where(lift, ends - starts + 1, (~zero).long())
    event = actions.masked_fill(~zero, INK)
    return Canvas(view, event, width)


def chains(roles):
    """Find the inclusive last legal copy endpoint for each possible start."""
    if roles.ndim != 2 or roles.shape[-1] > 4096:
        raise ValueError("Use a sheet with up to 4,096 cells")
    n = roles.size(1)
    seq = torch.arange(n, device=roles.device)
    boundary = torch.where(roles != CELL, seq, n)
    return torch.cummin(boundary.flip(1), 1).values.flip(1) - 1


class Memory(NamedTuple):
    visible: torch.Tensor
    valid: torch.Tensor
    cells: torch.Tensor
    last: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    start: torch.Tensor
    end: torch.Tensor


class Layer(nn.Module):
    def __init__(self, cfg, with_page):
        super().__init__()
        d = cfg.width
        self.heads = cfg.heads
        self.norm = nn.LayerNorm(d, bias=False)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.mix = nn.Linear(d, d, bias=False)
        self.with_page = with_page
        output = [self.mix]
        if with_page:
            self.listen = nn.LayerNorm(d, bias=False)
            self.query = nn.Linear(d, d, bias=False)
            self.combine = nn.Linear(d, d, bias=False)
            output.append(self.combine)
        self.norm2 = nn.LayerNorm(d, bias=False)
        self.gate = nn.Linear(d, 2 * cfg.hidden, bias=False)
        self.finish = nn.Linear(cfg.hidden, d, bias=False)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(
                    m.weight, std=0.02 / (sqrt(2.5 * cfg.depth) if m in (*output, self.finish) else 1)
                )

    def forward(self, x, cs, memory, prior=None, cache=False):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b, t, 3, self.heads, -1).unbind(2)
        q, k = rotate(q, cs.to(q.dtype)).transpose(1, 2), rotate(k, cs.to(k.dtype)).transpose(1, 2)
        v = v.transpose(1, 2)
        if prior is not None:
            if t != 1:
                raise ValueError("Append one item to a cached history")
            k = torch.cat((prior[0], k), 2)
            v = torch.cat((prior[1], v), 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=t != 1)
        x = x + self.mix(y.transpose(1, 2).reshape(b, t, d))
        if self.with_page:
            z = self.query(self.listen(x)).view(b, t, self.heads, -1).transpose(1, 2)
            u = F.scaled_dot_product_attention(
                z, memory.key, memory.value, attn_mask=memory.valid[:, None, None, :]
            )
            x = x + self.combine(u.transpose(1, 2).reshape(b, t, d))
        g, u = self.gate(self.norm2(x)).chunk(2, -1)
        return x + self.finish(F.silu(g) * u), ((k, v) if cache else None)


# A finite masking value avoids all-negative-infinity rows in supervised padding.
# The sampler restricts to legal positions explicitly before normalization.
MASK = -1.0e6


class Writer(nn.Module):
    """Image encoder, causal stroke decoder, and a conditional pair of physical addresses."""

    def __init__(self, cfg=Configuration(), context=None, canvas=None):
        super().__init__()
        self.cfg = cfg
        self.page = context if context is not None else Context(cfg.page)
        self.paint = canvas if canvas is not None else Paint(cfg.page)
        d = cfg.width
        r = cfg.page.restore
        ch = cfg.page.channels
        self.marker = nn.Embedding(17, ch, padding_idx=CELL)
        self.format = nn.Embedding(17, ch, padding_idx=CELL)
        nn.init.normal_(self.marker.weight, std=0.14)
        nn.init.normal_(self.format.weight, std=0.015)
        with torch.no_grad():
            self.marker.weight[CELL].zero_()
            self.format.weight[CELL].zero_()
        self.kv = nn.Linear(r, 2 * d, bias=False)
        self.slots = nn.Linear(r, 2 * cfg.pointer, bias=False)
        self.register_buffer("angle", angles(cfg), persistent=False)
        self.event = nn.Embedding(6, d, padding_idx=VOID)
        self.report = nn.Sequential(
            nn.LayerNorm(AREA * 3, eps=1e-4),
            nn.Linear(AREA * 3, d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        self.count = nn.Linear(1, d, bias=False)
        self.layers = nn.ModuleList([Layer(cfg, i % 2 == 0) for i in range(cfg.depth)])
        self.norm = nn.LayerNorm(d)
        self.stroke = nn.Sequential(nn.Linear(d, r, bias=False), nn.LayerNorm(r))
        self.choose = nn.Linear(d, 5)
        self.start = nn.Linear(d, cfg.pointer, bias=False)
        self.end = nn.Sequential(
            nn.Linear(d + r, 2 * cfg.pointer), nn.GELU(), nn.Linear(2 * cfg.pointer, cfg.pointer)
        )
        self.length = nn.Linear(d, cfg.distance + 1)

    def sizes(self):
        components = {
            k: sum(t.numel() for t in module.parameters()) for k, module in self.named_children()
        }
        return {**components, "total": sum(components.values())}

    def encode(self, observations, roles):
        """No character IDs. Roles are 0, 16 or a structural event in [1, 15]."""
        if (
            roles.ndim != 2
            or observations.shape != (*roles.shape, EYE)
            or roles.dtype not in (torch.int64, torch.int32)
        ):
            raise ValueError("Expected one observation and role per position")
        b, s = roles.shape
        use = roles == CELL
        valid = roles != SOURCE_PAD
        shadow = torch.arange(s, device=roles.device)[None, :].masked_fill(use, 0)
        field = roles.gather(1, torch.cummax(shadow, dim=1).values)
        tags = torch.where(use, GLYPH, torch.where(valid, TURN, PAD))
        aux = self.marker(roles) + self.format(field)
        aux = aux.masked_fill(~valid[..., None], 0.0)
        src = self.page(observations, tags, features=aux, attend=valid)
        key, val = self.kv(src).view(b, s, 2, self.cfg.heads, -1).unbind(2)
        start, end = self.slots(src).chunk(2, dim=-1)
        return Memory(
            src, valid, use, chains(roles), key.transpose(1, 2), val.transpose(1, 2), start, end
        )

    def feedback(self, history: Canvas):
        picture = self.report(history.ink.flatten(-2).float())
        size = self.count(history.width.float().clamp_min(1).log2().unsqueeze(-1) / 4)
        return torch.where(
            (history.event == INK)[..., None],
            picture + size,
            self.event(history.event).to(picture.dtype),
        )

    def decode(self, memory, history, *, past=None, cache=False):
        step = 0
        if past is not None:
            if len(past) != len(self.layers) or not cache:
                raise ValueError("Require the complete cache")
            step = past[0][0].size(2)
        stop = step + history.width.size(1)
        if not step < stop <= self.cfg.groups:
            raise ValueError("Outside the decoder context")
        x = self.feedback(history)
        cs = self.angle[:, :, step:stop]
        recorded = []
        for j, block in enumerate(self.layers):
            x, entry = block(x, cs, memory, None if past is None else past[j], cache=cache)
            if cache:
                recorded.append(entry)
        return self.norm(x), tuple(recorded)

    def verbs(self, memory, h):
        logits = self.choose(h).float()
        # A prompt with no picture is still a valid source for drawing.
        lift = memory.cells.any(-1).view(-1, 1)
        fill = logits[:, :, LIFT].masked_fill(~lift, MASK)
        return torch.cat((logits[:, :, :LIFT], fill[..., None], logits[:, :, LIFT + 1 :]), dim=-1)

    def starts(self, memory, h):
        score = (self.start(h) @ memory.start.transpose(1, 2)).float() / sqrt(self.cfg.pointer)
        return score.masked_fill(~memory.cells[:, None, :], MASK)

    def stops(self, memory, h, first):
        # The conditional scores depend on the selected visual start. There
        # is no start coordinate in the recurrent input to the next step.
        p = first.long()
        cue = torch.cat((h, gather(memory.visible, p)), dim=-1)
        score = (self.end(cue) @ memory.end.transpose(1, 2)).float() / sqrt(self.cfg.pointer)
        positions = torch.arange(score.size(2), device=h.device)
        right = memory.last.gather(1, p)
        difference = positions - p.unsqueeze(-1)
        offsets = self.length(h).gather(2, difference.clamp(0, self.cfg.distance))
        return (score + offsets.float()).masked_fill(
            (difference < 0) | (positions > right[..., None]), MASK
        )

    def forward(self, observations, roles, history: Canvas, first):
        memory = self.encode(observations, roles)
        h, _ = self.decode(memory, history)
        return (
            self.verbs(memory, h),
            self.paint(self.stroke(h)),
            self.starts(memory, h),
            self.stops(memory, h, first),
        )
