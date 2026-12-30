"""A question-level check from the visual reader's own last block.

Only the original reader can issue an answer. This branch estimates when
someone needs to check a quotation. A large contribution from a particular
phrase does not establish that it is the reason a question is unanswerable.
"""

from __future__ import annotations
from dataclasses import dataclass
from math import exp, fsum, isfinite, log, log1p
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from . import turn_reader as base
from .turn_attention import D, INTERVAL

MODES = ("average", "local")
LIMIT = 0.75


class View(NamedTuple):
    groups: torch.Tensor
    width: torch.Tensor
    first: torch.Tensor
    proposal: torch.Tensor


def derive(x, owner, sizes, span):
    """Count physical sites without repeating a state once per mark."""
    indices = torch.arange(owner.size(1), device=x.device)
    visible = (indices[None, :] < sizes[:, :1]).float()
    count = torch.zeros(x.shape[:2], device=x.device)
    count.scatter_add_(1, owner, visible)
    best = span.flatten(1).argmax(1, keepdim=True) // INTERVAL
    k = owner.gather(1, best)
    best_state = x.gather(1, k[..., None].expand(-1, -1, D)).squeeze(1)
    return View(x.float(), count, x[:, 0].float(), best_state.float())


def observe(net, field, bounds):
    """Take one tap and release it immediately, also after an exception.

    The underlying model must be private to this reader and have its
    usual conversation lock. CUDA graph users capture the resulting
    tensor expressions at setup time.
    """
    seen = []

    def take(module, inputs):
        f, x, _, owner, _ = inputs
        seen.append((x, owner, f.sizes))

    with net.base.pick.register_forward_pre_hook(take):
        result = net(field, bounds)
    (args,) = seen
    return result, derive(*args, result.span)


def pool(risk, width, mode):
    """Integrate over the question's physical sites, excluding padding."""
    if mode not in MODES or risk.ndim != 2 or risk.shape != width.shape:
        raise ValueError("Expected scores and widths per phrase")
    width = width.float()
    risk = risk.float() if risk.dtype != torch.float64 else risk
    if mode == "average":
        return (risk * width).sum(1) / width.sum(1)
    return (risk + width.to(risk.dtype).log()).logsumexp(1) - width.to(risk.dtype).sum(
        1
    ).log()


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 96), nn.GELU())
        self.measure = nn.Sequential(
            nn.Linear(3 * 96, 128), nn.GELU(), nn.Dropout(0.15), nn.Linear(128, 1)
        )

    def forward(self, v: View):
        x = self.project(v.groups)
        context = self.project(torch.stack((v.first, v.proposal), 1)).flatten(1)
        h = torch.cat((x, context[:, None].expand(-1, x.size(1), -1)), dim=2)
        return self.measure(h).squeeze(-1)


def features(peak, n, q, r):
    if not 0 <= peak <= 1 or not 1 <= r <= n or q < 1:
        raise ValueError("Use a complete quotation")
    p = min(max(float(peak), 1.0e-6), 1.0 - 1.0e-6)
    return log(p) - log1p(-p), log(n), log(q), log(r)


@dataclass(frozen=True, slots=True)
class Credibility:
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    weight: tuple[float, ...]
    intercept: float

    @classmethod
    def restore(cls, settings):
        m = cls(
            *(tuple(map(float, settings[k])) for k in ("mean", "scale", "weight")),
            float(settings["intercept"]),
        )
        if (
            len(m.weight) not in (4, 5)
            or len(m.mean) != len(m.weight)
            or len(m.scale) != len(m.weight)
            or min(m.scale) <= 0
            or not all(map(isfinite, (*m.weight, *m.scale, *m.mean, m.intercept)))
        ):
            raise ValueError("Invalid calibration terms")
        return m

    def __call__(self, x):
        if len(x) != len(self.weight) or not all(map(isfinite, x)):
            raise ValueError("Wrong number of scores")
        z = self.intercept + fsum(
            w * ((v - u) / s)
            for w, v, u, s in zip(self.weight, x, self.mean, self.scale, strict=True)
        )
        p = exp(-abs(z))
        return 1.0 / (1.0 + p) if z >= 0 else p / (1.0 + p)


def assess(scales, risk, peak, n, q, r):
    inputs = features(peak, n, q, r)
    pred = {
        "strength": scales["strength"](inputs),
        "peak": float(peak),
        "quotes": 1.0,
        "review": 0.0,
    }
    for mode in MODES:
        pred[mode] = scales[mode]((*inputs, risk[mode]))
    return pred


class Run(base.Run):
    """One read per field. The answer graph and the reviewer share the tap."""

    def __init__(self, net, lexicon, models, capture):
        if not models or not set(models) <= set(MODES):
            raise ValueError("Unknown detector")
        if any(
            m.training or any(p.requires_grad for p in m.parameters())
            for m in models.values()
        ):
            raise ValueError("Freeze detector weights before capture")
        self.models = models
        self.readings = []
        self.slots = {}
        super().__init__(net, lexicon, capture)

    def _record(self, t, p, lane):
        replay = super()._record(t, p, lane)
        self.slots[t, p] = self.stored
        return replay

    def _read(self, field):
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            result, v = observe(self.scorer, field, self.bounds)
        self.current = base.law.summary(result).flatten()
        flat = result.span.flatten(1)
        score, index = flat.max(1)
        self.stored = torch.stack(
            (v.width, *[m(v) for m in self.models.values()]), 1
        ).squeeze(0)
        return torch.stack((index.float(), (score - flat.logsumexp(1)).exp())).flatten()

    @torch.inference_mode()
    def read(self, part, *args):
        output = super().read(part, *args)
        table = (
            self.slots[base.layout(*self.last_layout)] if self.buffers else self.stored
        )
        data = table.cpu().numpy()
        pos = np.flatnonzero(data[0] > 0)
        if (
            not len(pos)
            or not np.isfinite(data).all()
            or data[0, pos].sum() != args[-1]
        ):
            raise ArithmeticError("Incomplete question evidence")
        counts = data[0, pos].astype(np.int32)
        if not np.array_equal(counts, data[0, pos]):
            raise ArithmeticError("Fractional ownership")
        self.readings.append(
            dict(
                start=part.first,
                end=part.stop,
                width=counts.tolist(),
                scores={
                    name: data[k, pos].tolist() for k, name in enumerate(self.models, 1)
                },
            )
        )
        return output

    def take(self):
        readings = self.readings
        self.readings = []
        return readings


def combine(segment):
    """Log of the average odds for Local. Equal marks have equal weight."""
    width = segment["width"]
    total = sum(width)
    if not all(isinstance(k, int) and k > 0 for k in width) or not 1 <= total <= 256:
        raise ValueError("Invalid visual group")
    out = {}
    for mode, scores in segment["scores"].items():
        if (
            len(scores) != len(width)
            or mode not in MODES
            or not all(map(isfinite, scores))
        ):
            raise ValueError("Missing evidence")
        if mode == "average":
            out[mode] = fsum(k * t for k, t in zip(width, scores, strict=True)) / total
        else:
            top = max(scores)
            out[mode] = top + log(
                fsum(k * exp(t - top) for k, t in zip(width, scores, strict=True))
                / total
            )
    return out
