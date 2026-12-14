"""Whole-page attention with four pictures per position and moving boundaries.

The only visual input is a plane of 256 ink values. All passes refer to
the same set of original cells. Cells never wrap across a page edge.
"""

from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F

from .stream_attention_transfer import SIDE
from .stream_image_pointer import CELLS, INTERVAL, joint
from .stream_visual_encoder import Block, Configuration, GLYPH, PAD, angles, pick
from .stream_visual_quotation import frame

AREA = 256
STRIDE = 4
RANK = 32
ARMS = ("shift", "fixed", "wide", "fresh")
PRETRAIN = ARMS[:3]


@dataclass(frozen=True)
class Shape:
    arm: str

    def __post_init__(self):
        if self.arm not in ARMS:
            raise ValueError("Unknown page reader")

    @property
    def channels(self):
        return 64 if self.arm == "wide" else 32

    @property
    def output(self):
        return 2 * self.channels

    @property
    def shifts(self):
        return (0, 0, 0) if self.arm == "fixed" else (0, 2, 0)

    @property
    def configuration(self):
        c = self.channels
        return Configuration(
            channels=c,
            stride=STRIDE,
            restore=self.output,
            hidden=7 * c,
            heads=c // 8,
            depth=6,
            groups=256,
        )


def pack(cells, live, offset):
    b, t, c = cells.shape
    if offset not in (0, 2) or c % 2 or live.shape != (b, t) or t % STRIDE:
        raise ValueError("Expected a complete row of groups at one of two offsets")
    if offset:
        cells = F.pad(cells, (0, 0, offset, STRIDE - offset))
        live = F.pad(live, (offset, STRIDE - offset), value=False)
    return cells.reshape(b, -1, STRIDE * c), live.reshape(b, -1, STRIDE).any(-1)


def ungroup(groups, offset, t):
    b, n, d = groups.shape
    if offset not in (0, 2) or n * STRIDE != t + (STRIDE if offset else 0) or d % STRIDE:
        raise ValueError("Incompatible group shape")
    return groups.reshape(b, -1, d // STRIDE)[:, offset : offset + t]


class Field(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.shape = Shape(arm)
        cfg = self.shape.configuration
        c = cfg.channels
        self.eye = nn.Sequential(
            nn.Linear(AREA, 3 * c, bias=True), nn.GELU(), nn.Linear(3 * c, c, bias=True), nn.LayerNorm(c)
        )
        self.special = nn.Embedding(4, c, padding_idx=PAD)
        self.blocks = nn.ModuleList([Block(cfg), Block(cfg)])
        self.phase = nn.Parameter(torch.empty(3, STRIDE * c))
        nn.init.normal_(self.phase, std=0.02)
        self.register_buffer("cs", angles(cfg), persistent=False)
        # Group readout and a three-cell skip, both aligned to the unshifted page.
        self.norm = nn.LayerNorm(cfg.width)
        self.split = nn.Linear(cfg.width, STRIDE * cfg.restore, bias=False)
        self.detail = nn.Linear(3 * c, cfg.restore, bias=False)
        self.output = nn.LayerNorm(cfg.restore)
        for layer in [self.eye[0], self.eye[2], self.split, self.detail]:
            nn.init.normal_(layer.weight, std=0.035)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, pictures, roles, extra=None, live=None):
        if (
            pictures.ndim != 3
            or roles.shape != pictures.shape[:2]
            or roles.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Need aligned picture and structural role planes")
        b, t, d = pictures.shape
        if not 0 < t <= CELLS + STRIDE or t % STRIDE or d != AREA:
            raise ValueError("Expected normalized 16 by 16 images and complete groups")
        if live is None:
            live = roles != PAD
        if live.shape != roles.shape or live.dtype != torch.bool:
            raise ValueError("Incorrect mask")
        torch._assert_async(live.any(-1).all(), "Cannot read an empty page")
        seen = self.eye(pictures)
        start = torch.where((roles == GLYPH)[..., None], seen, self.special(roles).to(seen.dtype))
        if extra is not None:
            if extra.shape != start.shape:
                raise ValueError("Invalid position features")
            start = start + extra.to(start.dtype)
        valid = live[..., None]
        start = start.masked_fill(~valid, 0)
        cells = start
        for i, offset in enumerate(self.shape.shifts):
            x, mask = pack(cells, live, offset)
            x = x + self.phase[i].to(x.dtype)
            for layer in self.blocks:
                x = layer(x, self.cs[:, :, : x.size(1)], mask[:, None, None, :])
            # Drop padding after *every* pass. Otherwise it can become the
            # content of a live group when the next boundary is shifted.
            cells = ungroup(x, offset, t).masked_fill(~valid, 0)
        field = self.norm(cells.reshape(b, t // STRIDE, -1))
        whole = self.split(field).reshape(b, t, -1)
        bordered = F.pad(start, (0, 0, 1, 1))
        neighborhood = bordered.unfold(1, 3, 1).transpose(2, 3).reshape(b, t, -1)
        return self.output(whole + self.detail(neighborhood)).masked_fill(~valid, 0)


class Selector(nn.Module):
    def __init__(self, arm, field=None):
        super().__init__()
        self.arm = arm
        self.field = field if field is not None else Field(arm)
        if self.field.shape != Shape(arm):
            raise ValueError("Changed encoder geometry or shifting schedule")
        c = self.field.shape.channels
        d = self.field.shape.output
        self.early = nn.Linear(SIDE, c, bias=False)
        self.late = nn.Linear(SIDE, d, bias=False)
        self.ends = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Dropout(0.1), nn.Linear(d, 2 + 2 * RANK)
        )
        self.length = nn.Parameter(-torch.arange(1, INTERVAL + 1).float().log())
        for layer in [self.early, self.late, self.ends[1], self.ends[-1]]:
            nn.init.normal_(layer.weight, std=0.04)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def dimensions(self):
        def count(net):
            return sum(p.numel() for p in net.parameters())

        size = count(self)
        return dict(
            total=size,
            eye=count(self.field.eye),
            field=count(self.field),
            question=size - count(self.field),
            passes=3,
            blocks=2,
            shifts=list(self.field.shape.shifts),
        )

    def states(self, page, bank):
        keys, layout, attention, sizes = page
        b, t = keys.shape
        if (
            not 1 <= b <= 32
            or attention is not None
            or sizes.shape != (b, 2)
            or layout.shape != (b, t, SIDE)
            or bank.ndim != 2
            or bank.size(1) != AREA
            or keys.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Expected anonymous glyph observations")
        src, role, live, dst, valid = frame(sizes, t, STRIDE)
        torch._assert_async(((keys >= 0) & (keys < len(bank))).all(), "Invalid picture address")
        pictures = bank[keys].float().masked_fill((keys == 0)[..., None], 0)
        locations = layout.float() / 255
        margins = pick(locations, src).masked_fill((role != GLYPH)[..., None], 0)
        # Special roles have their own visual embeddings.
        sequence = self.field(pick(pictures, src), role, self.early(margins), live)
        return (pick(sequence, dst) + self.late(locations)).masked_fill(~valid[..., None], 0)

    def forward(self, page, bank):
        h = self.states(page, bank)
        first, last, a, z = self.ends(h).split((1, 1, RANK, RANK), -1)
        return joint(
            first[..., 0], last[..., 0], a, z, self.length, page.sizes[:, 0], page.sizes.sum(-1)
        )
