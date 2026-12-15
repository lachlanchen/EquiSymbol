"""Exact coupling of several visual addresses without enumerating their tuples.

The final column always denotes refusal. External addresses follow Point
(-1 = unobserved, -2 = refused). A grouping is evidence about starts, not
a restriction on the existence, length or order of the answers.
"""

from __future__ import annotations

from typing import NamedTuple
import math
import torch
from torch.nn import functional as F


class Choice(NamedTuple):
    positions: torch.Tensor
    log_weight: torch.Tensor


class Binding:
    """Reweight all-equal groups of a product of arbitrary interval distributions.

    logits: B,Q,R,N*W+1. Set impossible widths to -inf before binding.
    groups: B,N integer group labels 0,...,N-1, -1 for padding.
    factor: finite multiplier >=1, e.g. number of possible groups. A tensor
      of shape B or B,Q can provide a different multiplier per image or question.

    Passing validate=False skips device synchronization if the caller guarantees
    compact group IDs and valid finite laws (for example, in the training loop).
    The reduction promotes half precision inputs to float32.
    """

    def __init__(self, logits, groups, factor=1.0, *, validate=True):
        if (
            logits.ndim != 4
            or groups.ndim != 2
            or logits.shape[0] != groups.shape[0]
            or groups.dtype not in (torch.int32, torch.int64)
            or not torch.is_floating_point(logits)
            or groups.device != logits.device
            or min(logits.shape) < 1
            or not groups.shape[1]
        ):
            raise ValueError("Expected floating B,Q,R,A and integer B,N on the same device")
        b, q, r, a = logits.shape
        n = groups.size(1)
        if a <= 1 or (a - 1) % n:
            raise ValueError("Every start must have the same number of width columns")
        scores = logits if logits.dtype == torch.float64 else logits.float()
        v = torch.as_tensor(factor, dtype=scores.dtype, device=scores.device)
        if v.ndim == 0:
            v = v.expand(b, q)
        elif v.shape == (b,):
            v = v[:, None].expand(b, q)
        elif v.shape != (b, q):
            raise ValueError("Factor must be scalar, B or B,Q")
        if validate and not (
            (groups >= -1).all() and (groups < n).all() and (v >= 1).all() and v.isfinite().all()
        ):
            raise ValueError("Invalid start groups or multiplier")
        self.width = (a - 1) // n
        self.n = n
        self.a = a
        self.factor = v
        self.validate = validate
        self.group = F.pad(groups.long().clamp_min(0), (0, 1), value=n)[:, None, None, :].expand(
            b, q, r, -1
        )
        self.field = (
            scores[..., :-1]
            .unflatten(-1, (n, self.width))
            .masked_fill(groups[:, None, None, :, None] < 0, -torch.inf)
        )
        self.null = scores[..., -1:]
        self.logits = torch.cat((self.field.flatten(-2), self.null), -1)
        if validate and not self.logits.amax(-1).isfinite().all():
            raise ValueError("Every role needs a nonempty finite support")
        self._base = None
        self._groups = None

    def _base_law(self):
        if self._base is None:
            self._base = F.log_softmax(self.logits, -1)
        return self._base

    def _mass(self):
        if self._groups is None:
            weights = self._base_law().exp()
            starts = weights[..., :-1].unflatten(-1, (self.n, self.width)).sum(-1)
            w = torch.cat((starts, weights[..., -1:]), -1)
            self._groups = torch.zeros_like(w).scatter_add(-1, self.group, w)
        return self._groups

    def _correction(self, mass):
        return torch.log1p((self.factor - 1) * mass.prod(-2).sum(-1))

    def log_partition(self):
        """Log sum of unnormalized tuple weights, one value per question."""
        return self.logits.logsumexp(-1).sum(-1) + self._correction(self._mass())

    def marginals(self):
        """Per-role probabilities, including refusal. No division by a group mass."""
        mass = self._mass()
        one = torch.ones_like(mass[..., :1, :])
        prefix = torch.cat((one, mass[..., :-1, :].cumprod(-2)), -2)
        suffix = torch.cat((mass[..., 1:, :].flip(-2).cumprod(-2).flip(-2), one), -2)
        other = (prefix * suffix).gather(-1, self.group)
        modifier = (1 + (self.factor - 1)[..., None, None] * other) / self._correction(mass).exp()[
            ..., None, None
        ]
        cell = self._base_law().exp()
        values = cell[..., :-1].unflatten(-1, (self.n, self.width)) * modifier[..., :-1, None]
        return torch.cat((values.flatten(-2), cell[..., -1:] * modifier[..., -1:]), -1)

    def log_prob(self, positions):
        """Log probability of observing a subset. All unknown gives zero.

        For a fully labelled tuple this is joint log likelihood, not a sum
        of logarithms of the reweighted one-dimensional marginals.
        """
        if (
            positions.shape != self.logits.shape[:-1]
            or positions.device != self.logits.device
            or positions.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Expected one integer address per role")
        if self.validate and not ((positions >= -2) & (positions < self.a - 1)).all():
            raise ValueError("Unrecognized address")
        seen = positions != -1
        j = positions.long().masked_fill(positions < 0, self.a - 1).unsqueeze(-1)
        mass = self._mass()
        hit = self.group.gather(-1, j // self.width)
        cond = torch.zeros_like(mass).scatter_(-1, hit, 1.0)
        conditional = torch.where(seen[..., None], cond, mass)
        terms = self._base_law().gather(-1, j).squeeze(-1)
        return terms.masked_fill(~seen, 0.0).sum(-1) + (
            self._correction(conditional) - self._correction(mass)
        )

    def loss(self, positions):
        """Joint negative log likelihood per labelled role, ignoring missing annotations."""
        return -self.log_prob(positions).sum() / (positions != -1).sum().clamp_min(1)

    @torch.no_grad()
    def best(self):
        """MAP with lexicographic ties by input order, shorter width, refusal last."""
        scores, offset = self.field.max(-1)
        values = torch.cat((scores, self.null), -1)
        starts = torch.arange(self.n, device=values.device)
        addresses = offset + self.width * starts
        index = F.pad(addresses, (0, 1), value=self.a - 1)
        unconstrained, slot = values.max(-1, keepdim=True)
        independent = index.gather(-1, slot).squeeze(-1)
        total = unconstrained.squeeze(-1).sum(-1)
        # A tie between groups can already be settled by the first role,
        # because its address belongs to one and only one group.
        top = values.new_full(values.shape, -math.inf).scatter_reduce_(
            -1, self.group, values, reduce="amax"
        )
        winning = index.masked_fill(values != top.gather(-1, self.group), self.a)
        by_group = torch.full_like(index, self.a).scatter_reduce_(-1, self.group, winning, reduce="amin")
        log_b = self.factor.log()
        base = top.sum(-2)
        common = base.amax(-1, keepdim=True)
        label = by_group[..., 0, :].masked_fill(base != common, self.a).argmin(-1)
        chosen = by_group.gather(-1, label[..., None, None].expand(*by_group.shape[:-1], 1)).squeeze(-1)
        aligned = common.squeeze(-1) + log_b
        use_agreement = aligned > total
        # The independent maximum always contains the least address of
        # each *individual* tie. For a boosted tie its first address may
        # coincide with the linked first address. Compare the entire tuple.
        unequal = (independent != chosen).long().argmax(-1, keepdim=True)
        smaller = chosen.gather(-1, unequal) < independent.gather(-1, unequal)
        take = use_agreement | ((aligned == total) & smaller.squeeze(-1))
        raw = torch.where(take[..., None], chosen, independent)
        return Choice(raw.masked_fill(raw == self.a - 1, -2), torch.maximum(total, aligned))
