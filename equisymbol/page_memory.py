"""A reader that can exchange evidence across distant parts of the same image.

One memory per question, never one per batch. Runs are addresses in a sequence
of photographed marks. The original pixel coordinates and probabilistic length
correction survive the two excursions to the lower-resolution language model.
"""

from __future__ import annotations
from typing import NamedTuple
from hashlib import sha256
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .phrase_reader import D, HEADS, LOCAL, Field
from .evidence_reader import EvidenceReader
from .scan_intervals import INTERVAL

SLOTS = 32
CHANNELS = 128
LAYOUT = 21
RANK = 48
ARMS = ("page", "local")


def dictionary(glyphs, hashes):
    """Map exactly matching pixels to shape addresses. Zero is unseen."""
    ranks = {key: i + 1 for i, key in enumerate(hashes)}
    if len(ranks) != len(hashes) or len(ranks) >= 65536:
        raise ValueError("Invalid visual vocabulary")

    def identify(x):
        if x is None or (x.width, x.height) != (32, 32):
            return 0
        return ranks.get(sha256(x.rgba).hexdigest(), 0)

    return np.asarray([0] + [identify(x) for x in glyphs], dtype="<u2")


class Scan(NamedTuple):
    field: Field
    geometry: torch.Tensor
    coverage: torch.Tensor
    requests: torch.Tensor
    count: int


def base_weight(sizes, width, adjustment):
    """Only actual document marks deposit evidence. Each total share is one.

    adjustment holds the log number of covering windows for each length
    starting at each mark. Use the one-mark entry, not the final answer length.
    """
    if adjustment.shape != (len(sizes), width * INTERVAL):
        raise ValueError("Missing coverage at a visual address")
    k = torch.arange(width, device=sizes.device)
    live = (k >= sizes[:, :1]) & (k < sizes.sum(1, keepdim=True))
    return torch.exp(-adjustment[:, ::INTERVAL].float()).masked_fill(~live, 0)


def reduce_runs(h, owner, n):
    if h.ndim != 3 or h.shape[:2] != owner.shape:
        raise ValueError("One run ID per cell is required")
    return h.new_zeros((len(h), n, h.size(2))).scatter_add_(1, owner[..., None].expand_as(h), h)


def geometry(x, omega):
    phases = x[..., :2, None] * omega
    return torch.cat((x, phases.sin().flatten(-2), phases.cos().flatten(-2)), -1)


def summarize(write, values, mass, requests, count):
    """Address-weighted softmax per slot, grouped over ragged fields.

    Reduce each window to stable local sufficient statistics, then merge
    windows sharing the same request address. Never construct a quadratic
    page x page attention matrix. Positive mass is required in every window.
    """
    if (
        write.ndim != 3
        or values.shape[:2] != write.shape[:2]
        or mass.shape != write.shape[:2]
        or requests.shape != (len(write),)
        or count < 1
        or requests.dtype != torch.int64
    ):
        raise ValueError("Incomplete grouped memory")
    with torch.autocast(write.device.type, enabled=False):
        kind = torch.float64 if write.dtype == torch.float64 else torch.float32
        w = write.to(kind).masked_fill(mass[..., None] <= 0, -torch.inf)
        maxima = w.detach().amax(1)
        which = requests[:, None].expand_as(maxima)
        shift = w.new_full((count, w.shape[-1]), -torch.inf).scatter_reduce_(
            0, which, maxima, reduce="amax"
        )
        w = (w - shift[requests, None, :]).exp() * mass.to(kind)[..., None]
        local = torch.bmm(w.transpose(1, 2), values.to(kind))
        den = w.new_zeros((count, w.size(-1))).scatter_add_(0, which, w.sum(1))
        num = w.new_zeros((count, w.size(-1), values.size(-1))).scatter_add_(
            0, which[..., None].expand_as(local), local
        )
        return num / den[..., None]


class Memory(nn.Module):
    def __init__(self):
        super().__init__()
        self.keys = nn.Linear(D + LAYOUT, SLOTS * 2 + CHANNELS)
        self.project = nn.Linear(CHANNELS, D, bias=False)
        self.regularize = nn.Dropout(0.1)
        nn.init.zeros_(self.project.weight)

    def forward(self, x, xy, mass, requests, count):
        key = self.keys(torch.cat((x, xy), -1))
        write, read, values = key.split((SLOTS, SLOTS, CHANNELS), -1)
        summary = summarize(write, values, mass, requests, count)
        view = torch.bmm(read.float().softmax(-1), summary[requests])
        return x + self.project(self.regularize(view))


class Delta(nn.Module):
    def __init__(self, source, target):
        super().__init__()
        self.down = nn.Linear(source, RANK, bias=False)
        self.up = nn.Linear(RANK, target, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.up(self.down(x))


class Adapt(nn.Module):
    """Low-rank projection changes used only for irregular pages."""

    def __init__(self):
        super().__init__()
        self.query = Delta(D, D * 3)
        self.output = Delta(D, D)
        self.expand = Delta(D, 4 * D)
        self.restore = Delta(4 * D, D)
        self.position = nn.Linear(LAYOUT, D, bias=False)
        self.dropout = nn.Dropout(0.08)
        nn.init.zeros_(self.position.weight)

    def forward(self, block, x, xy, keep):
        b, p, d = x.shape
        x = x + self.position(xy)
        combined = block.qkv(x) + self.query(x)
        q, k, v = combined.view(b, p, 3, HEADS, d // HEADS).permute(2, 0, 3, 1, 4).unbind()
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=keep)
        y = y.transpose(1, 2).reshape(b, p, d)
        z = block.norm(x + block.out(y) + self.dropout(self.output(y)))
        active = F.gelu(block.up(z) + self.expand(z))
        return block.norm2(z + block.down(active) + self.dropout(self.restore(active)))


class PageReader(nn.Module):
    """Adapt the same frozen reader. Grouping is the only condition switch."""

    def __init__(self, base, arm):
        super().__init__()
        if (
            not isinstance(base, EvidenceReader)
            or arm not in ARMS
            or len(base.layers) != 4
            or len(base.extra)
            or base.training
            or any(p.requires_grad for p in base.parameters())
        ):
            raise ValueError("A frozen four-block visual reader is required")
        self.base = base
        self.arm = arm
        self.register_buffer("omega", math.pi * torch.tensor([1.0, 2.0, 4.0, 8.0]), persistent=False)
        self.ink = nn.Linear(LAYOUT, LOCAL, bias=False)
        self.steps = nn.ModuleList(Adapt() for _ in range(4))
        self.memory = nn.ModuleList(Memory() for _ in range(2))
        self.final = nn.Sequential(nn.Linear(D + LAYOUT, 192), nn.GELU(), nn.Linear(192, D))
        for layer in (self.ink, self.final[-1]):
            nn.init.zeros_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def added(self):
        return {k: v for k, v in self.named_parameters() if not k.startswith("base.")}

    @torch.no_grad()
    def restore(self, state):
        parts = self.added()
        if state.keys() != parts.keys():
            raise ValueError("Need precisely the document correction")
        for k, p in parts.items():
            v = state[k]
            if p.shape != v.shape or p.dtype != v.dtype or not torch.isfinite(v).all():
                raise ValueError(k)
        for k, p in parts.items():
            p.copy_(state[k])
        return self.eval().requires_grad_(False)

    def forward(self, scan):
        f, coords, base_weight, requests, count = scan
        w = f.words.long()
        b, p = w.shape
        if (
            coords.shape != (*f.marks.shape, 5)
            or base_weight.shape != f.marks.shape
            or b != len(coords)
            or not 1 <= count <= b
            or requests.shape != (b,)
        ):
            raise ValueError("Inconsistent windows")
        net = self.base
        owner, valid, cells = net.features(f)
        xy = geometry(coords.float(), self.omega).masked_fill(~valid[..., None], 0)
        cells = cells + self.ink(xy).to(cells.dtype)
        total = reduce_runs(cells.float(), owner, p)
        sums = reduce_runs(
            torch.cat((xy, valid.float()[..., None], base_weight[..., None]), -1), owner, p
        )
        places = sums[..., :LAYOUT] / sums[..., LAYOUT : LAYOUT + 1].clamp_min(1.0)
        mass = sums[..., -1]
        torch._assert_async((mass.sum(1) > 0).all(), "Empty field")
        time = torch.arange(p, device=w.device).clamp_max(511)
        x = net.start(net.book(w) + net.sequence[time] + net.fuse(total))
        keep = (w != 1)[:, None, None, :]
        if self.arm == "local":
            requests = torch.arange(b, device=w.device)
            count = b
        for i, (block, adapt) in enumerate(zip(net.layers, self.steps, strict=True)):
            x = adapt(block, x, places, keep)
            if i in (1, 3):
                x = self.memory[i // 2](x, places, mass, requests, count)
        x = x + self.final(torch.cat((x, places), -1))
        return net.pick(f, x, cells, owner, valid)
