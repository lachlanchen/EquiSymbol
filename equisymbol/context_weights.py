"""Parameter displacement on an unchanged topology, with one local scale per block.

The embedding and classifier predict a reading convention from anonymous
sequences of mark classes. They never receive the answer or the page ID.
"""

from __future__ import annotations
from dataclasses import dataclass

import torch
from torch import nn

CLASSES = 11190
PAD = CLASSES + 1
BLOCK = 64
SCALE = 7


def compressed(t):
    return t.ndim >= 2 and t.numel() >= BLOCK and t.dtype == torch.float32


def pack(base, value):
    """Pack one FP32 difference. Codes 0 to 14 represent -7 to +7."""
    if (
        base.dtype != value.dtype
        or base.shape != value.shape
        or not compressed(value)
        or base.device.type != "cpu"
        or value.device.type != "cpu"
    ):
        raise ValueError("The two trained matrices need the same dimensions and type")
    flat = (value.double() - base.double()).flatten()
    if not torch.isfinite(flat).all():
        raise ValueError("Invalid weights")
    blocks = nn.functional.pad(flat, (0, -flat.numel() % BLOCK)).view(-1, BLOCK)
    peak = blocks.abs().amax(1)
    unit = peak / SCALE
    signed = torch.round(blocks / unit.masked_fill(peak == 0, 1.0)[:, None])
    if not (signed.abs() <= SCALE).all():
        raise ArithmeticError("Invalid code")
    values = (signed + SCALE).to(torch.uint8)
    return (values[:, ::2] | (values[:, 1::2] << 4)), unit


def restore(base, code, unit):
    """Reconstruct once. Loaded endpoint parameters remain full size in memory."""
    n = (base.numel() + BLOCK - 1) // BLOCK
    if (
        not compressed(base)
        or base.device.type != "cpu"
        or code.dtype != torch.uint8
        or unit.dtype != torch.float64
        or code.shape != (n, BLOCK // 2)
        or unit.shape != (n,)
        or not torch.isfinite(unit).all()
        or (unit < 0).any()
    ):
        raise ValueError("Corrupt block scale or dimensions")
    lo = code & 15
    hi = code >> 4
    vals = torch.stack((lo, hi), dim=-1).reshape(n, BLOCK)
    if (vals > 2 * SCALE).any():
        raise ValueError("Reserved four-bit code")
    mask = unit == 0
    if (vals[mask] != SCALE).any() or (vals.flatten()[base.numel() :] != SCALE).any():
        raise ValueError("Noncanonical empty or padded data")
    delta = (vals.to(torch.float64) - SCALE) * unit[:, None]
    decoded = (base.double() + delta.flatten()[: base.numel()].reshape_as(base)).float()
    if not torch.isfinite(decoded).all():
        raise ValueError("Nonfinite reconstruction")
    return decoded


def decode(parent, blocks, expected):
    out = {}
    used = set()
    for k, shape in expected.items():
        if k in parent and compressed(parent[k]):
            names = ("packed." + k, "unit." + k)
            v = restore(parent[k], *(blocks[key] for key in names))
        else:
            names = ("whole." + k,)
            v = blocks[names[0]]
        if (
            v.shape != shape.shape
            or v.dtype != shape.dtype
            or not torch.isfinite(v).all()
        ):
            raise ValueError("Unexpected reconstruction")
        out[k] = v
        used.update(names)
    if set(blocks) != used or not parent.keys() <= out.keys():
        raise ValueError("Unexplained parameters")
    return out


class Local(nn.Module):
    def __init__(self, width, stride):
        super().__init__()
        self.conv = nn.Conv1d(width, 64, 5, padding=2 * stride, dilation=stride)
        self.norm = nn.LayerNorm(64)

    def forward(self, x, valid):
        z = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return nn.functional.gelu(self.norm(z)).masked_fill(~valid, 0)


class Condition(nn.Module):
    def __init__(self):
        super().__init__()
        self.classes = nn.Embedding(PAD + 1, 32, padding_idx=PAD)
        self.layers = nn.ModuleList(
            Local(32 if i == 0 else 64, 1 << i) for i in range(4)
        )
        self.summary = nn.Sequential(
            nn.Linear(512, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(0.15)
        )
        self.select = nn.Sequential(
            nn.Linear(386, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 1),
        )

    def embed(self, run):
        valid = (run != PAD).unsqueeze(-1)
        sizes = valid.sum(1).float().clamp_min(1)
        if self.training:
            run = run.masked_fill(
                (torch.rand(run.shape, device=run.device) < 0.01) & valid[:, :, 0], 0
            )
        x = self.classes(run)
        views = []
        for block in self.layers:
            x = block(x, valid)
            views.append(x.sum(1, dtype=torch.float32) / sizes)
            views.append(x.masked_fill(~valid, -torch.inf).amax(1).float())
        return self.summary(torch.cat(views, 1)).float(), sizes.log()

    def forward(self, page, query):
        a, lp = self.embed(page)
        b, lq = self.embed(query)
        features = torch.cat((a, b, a * b, (a - b).abs(), lp, lq), 1)
        return self.select(features).squeeze(1).float()


@dataclass(frozen=True)
class Choice:
    total: float = 0.0
    seen: int = 0

    def next(self, evidence):
        import math

        if not math.isfinite(evidence) or not math.isfinite(self.total + evidence):
            raise ArithmeticError("Non-finite activation")
        return Choice(self.total + float(evidence), self.seen + 1)

    @property
    def motion(self):
        return self.total > 0
