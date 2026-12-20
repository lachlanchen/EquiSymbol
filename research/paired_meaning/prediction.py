"""Prediction of two contextual half-sums from the question alone.

The contrast is an operation on states, after contextual encoding. Nothing
here is called by the production writer. All negatives are other references
or order alternatives in the same half of a training batch.
"""

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

MODES = ("practice", "mean", "order")
WIDTH = 256
EPS = 1.0e-6
MINIMUM = 4
WEIGHT = 0.04


def moments(visible: torch.Tensor, cells: torch.Tensor) -> torch.Tensor:
    """Return B x 2 x D. Count real marks only, ignoring roles and padding."""
    if (
        visible.ndim != 3
        or cells.shape != visible.shape[:2]
        or cells.dtype != torch.bool
        or not visible.is_floating_point()
    ):
        raise ValueError("Expected states and a physical cell mask")
    rank = cells.cumsum(1, dtype=torch.int32)
    n = rank[:, -1:]
    torch._assert_async((n > 0).all(), "Each view needs a visible mark")
    # rank starts at one. A central mark of an odd length has sign zero.
    sign = (n - 2 * rank + 1).clamp(-1, 1)
    weights = torch.stack((cells, sign * cells), 1).float() / n[:, None].float()
    return torch.bmm(weights, visible.float())


def unit(a: torch.Tensor) -> torch.Tensor:
    return F.normalize(a.float(), dim=-1, eps=EPS)


class Scores(NamedTuple):
    positive: torch.Tensor
    swapped: torch.Tensor

    def loss(self) -> torch.Tensor:
        """Every request is paired with the candidate at the same index."""
        labels = torch.arange(len(self.positive), device=self.positive.device)
        return F.cross_entropy(torch.cat(self, dim=1), labels)

    @torch.no_grad()
    def gains(self) -> torch.Tensor:
        """Log-probability gain from order for the same content scores, summed."""
        a, b = self
        content = (a + b) * 0.5
        merged = torch.logaddexp(a, b)
        penalty = (
            torch.logsumexp(merged, 1) - torch.logsumexp(content, 1) - math.log(2.0)
        )
        # Compare to the same score matrix before revealing the signs.
        identity = (merged.diagonal() - content.diagonal() - math.log(2.0)) - penalty
        joint = (a.diagonal() - content.diagonal()) - penalty
        sign = math.log(2.0) + a.diagonal() - merged.diagonal()
        labels = torch.arange(len(a), device=a.device)
        best_other = merged.masked_fill(
            labels[:, None] == labels[None], -torch.inf
        ).amax(1)
        strict = merged.diagonal() > best_other
        return torch.stack(
            (strict.sum(), penalty.sum(), identity.sum(), sign.sum(), joint.sum())
        )

    @torch.no_grad()
    def counts(self) -> torch.Tensor:
        a, b = self
        n = len(a)
        labels = torch.arange(n, device=a.device)
        true = a.diagonal()
        delta = true - b.diagonal()
        content = (a + b) * 0.5
        other = content.masked_fill(labels[:, None] == labels[None], -torch.inf)
        right = content.diagonal() > other.amax(1)
        all_but = a.masked_fill(labels[:, None] == labels[None], -torch.inf)
        joint = (true > all_but.amax(1)) & (true > b.amax(1))
        return torch.stack(
            (
                right.sum(),
                joint.sum(),
                (delta > 0).sum(),
                (delta == 0).sum(),
                delta.sum(),
            )
        )


def contrast(query: torch.Tensor, target: torch.Tensor, *, ordered: bool) -> Scores:
    """Center only the frozen target, within a real minibatch of one direction."""
    if (
        query.ndim != 3
        or query.shape[1] != 2
        or target.shape != query.shape
        or len(query) < MINIMUM
    ):
        raise ValueError("Need two components per request and at least four real pairs")
    z = target.detach().float()
    g, h = unit(z - z.mean(0, keepdim=True)).unbind(1)
    p, q = unit(query).unbind(1)
    common = (p @ g.T) * 10.0
    shift = (q @ h.T) * (5.0 if ordered else 0.0)
    return Scores(common + shift, common - shift)


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        d = WIDTH * 2
        self.project = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d)
        )

    def forward(self, source, prompt_mask, reference, answer_mask, mode):
        if mode not in MODES:
            raise ValueError("Unknown learning rule")
        if source.shape[-1] != WIDTH or reference.shape[-1] != WIDTH:
            raise ValueError("Unexpected optical state")
        if mode == "practice":
            source = source.detach()
        # Project and compare in single precision even inside a mixed-precision update.
        with torch.autocast(source.device.type, enabled=False):
            context = moments(source, prompt_mask)
            paired = moments(reference.detach(), answer_mask)
            prediction = self.project(context.flatten(1)).reshape_as(context)
            return contrast(prediction, paired, ordered=mode != "mean")
