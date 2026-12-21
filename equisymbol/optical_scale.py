"""Rescale only the CPU optical numerator. No change to global numeric modes.

Use install(model) once on a frozen geometry reader. It returns the original
contraction, which can be put back at any time. See OpticalScale.lean for
the range statement. Do not assume bitwise equivalence on arbitrary inputs.
"""

from __future__ import annotations

import torch
from .alphabet_attention import sequential

LIFT = 2.0**64
RESTORE = 2.0**-64


def numerator(mass, values):
    return ((mass * LIFT) @ values).mul_(RESTORE)


def _scaled(x, keys, values, scale, slots, gaps, query, keep, threshold, block=1024):
    """Keep the reference sequential order, changing the internal units of one GEMM."""
    if (
        not len(keys)
        or not len(x)
        or block < 1
        or len(keys) != len(values)
        or len(keys) != len(slots)
    ):
        raise ValueError("Require one nonempty visual alphabet")
    high, winner, total, weighted = None, None, None, None
    for first in range(0, len(keys), block):
        score = (x @ keys[first : first + block].T).float() * scale
        peak, candidate = score.max(-1)
        candidate += first
        current = peak if high is None else torch.maximum(high, peak)
        mass = (score - current[:, None]).exp()
        new = numerator(mass, values[first : first + block].float())
        norm = mass.sum(-1)
        if high is None:
            winner, weighted, total = candidate, new, norm
        else:
            correction = (high - current).exp()
            weighted = weighted * correction[:, None] + new
            total = total * correction + norm
            winner = torch.where(peak > high, candidate, winner)
        high = current
    mean = torch.where(gaps[:, None], values[0].float(), weighted / total[:, None])
    which = torch.where(gaps, 0, winner)
    confidence = torch.where(gaps, 1, total.reciprocal())
    member = slots.index_select(0, which)
    display = torch.where(gaps | ((confidence >= threshold) & (member > 0)), member, -1)
    logits = (x @ keys.index_select(0, query).T).float() * scale
    same = torch.exp((logits - high[:, None]).clamp_max_(0)) / total[:, None]
    same = torch.where(gaps[:, None], (query == 0).float(), same)
    same.masked_fill_(~keep[None, :], 0)
    head = torch.stack((which.float(), display.float(), confidence))
    return torch.cat([head, same.T], dim=0), which, mean


class Scaled:
    """Bind to one checked immutable table. The caller owns serial access."""

    def __init__(self, values):
        if (
            not torch.is_tensor(values)
            or values.device.type != "cpu"
            or values.dtype != torch.float32
            or values.ndim != 2
            or values.numel() == 0
            or values.requires_grad
            or not torch.isfinite(values).all()
            or values.abs().max() > 1
            or not torch.equal(values, values.half().float())
        ):
            raise ValueError(
                "Expected a frozen table on the half-precision grid within [-1,1]"
            )
        tiny = torch.tensor([2.0**-149], dtype=torch.float32)
        if (tiny * LIFT).item() != 2.0**-85:
            raise ValueError("This thread does not preserve subnormal inputs")
        self.values = values

    def __call__(
        self, x, keys, values, scale, slots, gaps, query, keep, threshold, block=1024
    ):
        if (
            values is not self.values
            or x.dtype != torch.float32
            or keys.dtype != torch.float32
            or not 1 <= block <= 1024
            or torch.is_autocast_enabled("cpu")
            or torch.get_float32_matmul_precision() != "highest"
        ):
            raise ValueError(
                "A changed table, block or precision needs a new range check"
            )
        return _scaled(
            x, keys, values, scale, slots, gaps, query, keep, threshold, block=block
        )


def install(model):
    """Opt in to the checked CPU contraction for this reader alone."""
    previous = model.contraction
    if previous is not sequential or model.device.type != "cpu":
        raise ValueError("Use the original CPU reader as the starting point")
    model.contraction = Scaled(model.values)
    return previous
