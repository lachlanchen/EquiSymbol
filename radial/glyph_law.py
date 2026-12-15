"""Image-valued output laws for the visual writer.

Only training knows which picture a particular teacher action asks for.
Inference maximizes over distinct physical pictures and returns the pixels.
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

WIDTH = 256
DIRECT = 256
FAN = 256
RANK = 112
TOTAL = 37729
CHUNK = 2048


class _SummedCE(torch.autograd.Function):
    """Linear + summed CE with one tile of logits and an explicit scalar VJP.

    Gradients for unit upstream loss are accumulated in forward. This costs
    one extra weight-shaped buffer but no saved batch by vocabulary tensor.
    """

    @staticmethod
    def forward(ctx, hidden, weight, target, chunk):
        low = torch.is_autocast_enabled(hidden.device.type)
        kind = torch.get_autocast_dtype(hidden.device.type) if low else hidden.dtype
        accum = torch.float64 if kind == torch.float64 else torch.float32
        x = hidden.to(kind).contiguous()
        w = weight.to(kind)
        loss = x.new_zeros((), dtype=accum)
        dx = torch.empty_like(x)
        dw = torch.zeros_like(weight, dtype=accum)
        for i in range(0, len(hidden), chunk):
            a = x[i : i + chunk]
            index = target[i : i + chunk, None]
            logp = F.log_softmax(a @ w.T, dim=-1, dtype=accum)
            loss -= logp.gather(1, index).sum()
            # Each row has exactly one addressed target.
            v = logp.exp_()
            v.scatter_(1, index, v.gather(1, index) - 1)
            grad = v.to(kind)
            dx[i : i + chunk] = grad @ w
            dw.add_(grad.T @ a)
            del logp, v, grad
        ctx.save_for_backward(dx, dw)
        return loss

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, scale):
        dx, dw = ctx.saved_tensors
        return dx * scale, dw * scale, None, None


class Surfaces(nn.Module):
    def __init__(self, pictures):
        super().__init__()
        if (
            pictures.ndim != 2
            or pictures.shape[-1] != 256
            or len(pictures) <= DIRECT
            or pictures.dtype != torch.uint8
        ):
            raise ValueError("Expected a bank of 16 by 16 byte images")
        self.register_buffer("bank", pictures, persistent=False)
        self.total = len(pictures)

    def forward(self, h):
        index = self.choose(h.reshape(-1, WIDTH))
        return (self.bank.index_select(0, index).float() / 255).view(*h.shape[:-1], 256)


class Dense(Surfaces):
    def __init__(self, pictures):
        super().__init__(pictures)
        self.rows = nn.Linear(WIDTH, self.total, bias=False)

    def study(self, h, target, chunk=CHUNK):
        if target.shape != (len(h),) or h.ndim != 2 or chunk < 1:
            raise ValueError("Need flat features, labels and a positive chunk")
        return _SummedCE.apply(h, self.rows.weight, target, chunk)

    def log_distribution(self, h):
        return self.rows(h).float().log_softmax(-1)

    def choose(self, h):
        return self.rows(h).argmax(-1)


class Shared(Surfaces):
    """Hierarchical softmax over a partition of the entire physical bank."""

    def __init__(self, pictures):
        super().__init__(pictures)
        self.groups = (self.total - DIRECT + FAN - 1) // FAN
        self.root = nn.Linear(WIDTH, DIRECT + self.groups, bias=False)
        self.project = nn.Linear(WIDTH, RANK, bias=False)
        self.gain = nn.Parameter(torch.randn(self.groups, RANK) * 0.15)
        self.offset = nn.Parameter(torch.randn(self.groups, RANK) * 0.15)
        self.members = nn.Linear(RANK, FAN, bias=False)
        size = (self.total - DIRECT - torch.arange(self.groups) * FAN).clamp(max=FAN)
        self.register_buffer("log_size", size.float().log(), persistent=False)
        self.register_buffer("valid", torch.arange(FAN)[None, :] < size[:, None], persistent=False)
        self.register_buffer("bias", F.pad(self.log_size, (DIRECT, 0)), persistent=False)

    def inside(self, projected, group):
        value = projected * (1.0 + self.gain[group]) + self.offset[group]
        return self.members(F.silu(value)).float().masked_fill(~self.valid[group], -torch.inf)

    def study(self, h, target):
        if target.shape != (len(h),) or h.ndim != 2:
            raise ValueError("Need one class per row")
        tail = target >= DIRECT
        location = (target - DIRECT).clamp_min(0)
        group = location // FAN
        choice = torch.where(tail, group + DIRECT, target)
        root = self.root(h).float() + self.bias
        local = self.inside(self.project(h), group)
        return F.cross_entropy(root, choice, reduction="sum") + F.cross_entropy(
            local, (location % FAN).masked_fill(~tail, -100), reduction="sum"
        )

    def log_distribution(self, h):
        # Reference implementation for small batches.
        root = (self.root(h).float() + self.bias).log_softmax(-1)
        parts = self.inside(self.project(h)[:, None, :], torch.arange(self.groups, device=h.device))
        leaves = parts.log_softmax(-1) + root[:, DIRECT:, None]
        return torch.cat((root[:, :DIRECT], leaves.flatten(1)[:, : self.total - DIRECT]), -1)

    def choose(self, h):
        # The total group probability bounds every leaf. Keep equalities.
        root = self.root(h).float() + self.bias
        high, idx = root[:, :DIRECT].max(-1)
        coarse = root[:, DIRECT:]
        row, group = torch.where(coarse >= high[:, None])
        if not row.numel():
            return idx
        parts = self.inside(self.project(h)[row], group).log_softmax(-1)
        conditional, place = parts.max(-1)
        value = coarse[row, group] + conditional
        high.scatter_reduce_(0, row, value, reduce="amax")
        best = torch.where(root.gather(1, idx[:, None])[:, 0] == high, idx, self.total)
        address = DIRECT + group * FAN + place
        best.scatter_reduce_(0, row, torch.where(value == high[row], address, self.total), reduce="amin")
        return best
