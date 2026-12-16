"""Train a causal visual reader to predict a future change of representation.

The learner sees the page and visible history up to this decision. A frozen
encoder sees a longer, intact history during training. No IDs or pictures
are required by this head. Remove it at serving time.
"""

from __future__ import annotations
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


class Estimate(NamedTuple):
    distance: torch.Tensor
    count: torch.Tensor
    moved: torch.Tensor


def future_change(teacher, valid, *, horizon, displace=False):
    """Return differences, eligible positions and the actual time indices.

    Each row is one contiguous prefix of real decisions followed by padding.
    An index is relative to the beginning of the row. Invalid positions
    have index -1. Displacement is a permutation within each answer.
    """
    if (
        not isinstance(horizon, int)
        or isinstance(horizon, bool)
        or horizon < 1
        or not isinstance(displace, bool)
    ):
        raise ValueError("Use a positive integer horizon and a Boolean displacement switch")
    if (
        teacher.ndim != 3
        or not teacher.is_floating_point()
        or valid.dtype != torch.bool
        or teacher.shape[:2] != valid.shape
        or not teacher.shape[-1]
        or teacher.device != valid.device
    ):
        raise ValueError("Expected floating states and a Boolean mask for [batch,time]")
    torch._assert_async((~valid[:, 1:] | valid[:, :-1]).all(), "Decisions must form a contiguous prefix")
    h = teacher.detach().float()
    delta = h[:, horizon:] - h[:, :-horizon]
    mask = valid[:, horizon:]
    n = mask.size(1)
    i = torch.arange(n, device=h.device).expand(mask.shape)
    if displace:
        length = mask.sum(1, keepdim=True)
        i = (i + length // 2) % length.clamp_min(1)
        delta = delta.gather(1, i[..., None].expand_as(delta))
    return delta.masked_fill(~mask[..., None], 0.0), mask, i.masked_fill(~mask, -1)


class Horizon(nn.Module):
    """A training-only joint embedding predictor.

    Inputs have shape [batch, decisions, channels]. Position t is the
    representation *before* action t. The teacher is always stop-gradient.
    Distance is a sum over eligible decisions. Divide with the main loss by
    the same non-padding count when accumulating unequal microbatches.
    """

    modes = ("detached", "displaced", "ahead")

    def __init__(self, channels=384, *, horizon=8):
        super().__init__()
        if any(not isinstance(x, int) or isinstance(x, bool) or x <= 0 for x in (channels, horizon)):
            raise ValueError("Use positive integer channel and horizon counts")
        self.channels = channels
        self.horizon = horizon
        self.predictor = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Linear(channels, channels),
            nn.SiLU(),
            nn.Linear(channels, channels, bias=False),
        )

    def forward(self, online, teacher, valid, *, mode="ahead"):
        if mode not in self.modes:
            raise ValueError("Choose ahead, displaced or detached")
        if (
            online.ndim != 3
            or online.shape != teacher.shape
            or online.size(2) != self.channels
            or not online.is_floating_point()
            or online.device != teacher.device
        ):
            raise ValueError("Predict from matching states on the same device")
        target, mask, index = future_change(
            teacher, valid, horizon=self.horizon, displace=mode == "displaced"
        )
        context = online[:, : -self.horizon]
        if mode == "detached":
            context = context.detach()
        context = context.masked_fill(~mask[..., None], 0.0)
        output = self.predictor(context)
        # Do not use bfloat16 for short differences or direction normalizers.
        with torch.autocast(online.device.type, enabled=False):
            actual = F.normalize(target, dim=-1, eps=1e-6)
            predicted = F.normalize(output.float(), dim=-1, eps=1e-6)
            losses = 1 - (actual * predicted).sum(-1)
        changed = mask & (index != torch.arange(mask.size(1), device=index.device))
        return Estimate(losses.masked_fill(~mask, 0.0).sum(), mask.sum(), changed.sum())
