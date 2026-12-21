"""A proper score on visible beginnings. Target includes a frozen second view.

score reports a nonnegative divergence by adding the target-only constant.
No target-dependent value is used by the deployed reader.
"""

from __future__ import annotations
from dataclasses import dataclass

import torch

from . import ink_prediction as ink


@dataclass(frozen=True)
class Power:
    hierarchy: ink.Hierarchy


def divergence(q, r):
    u, v = q.sqrt(), r.sqrt()
    return ((u - v).square() * (u + 2 * v)).sum(-1) / 3


def literal(student, teacher, labels, hierarchy):
    """Differentiable formula for checking positive masses by autograd."""
    log = student.log_softmax(-1)
    x = torch.arange(student.shape[0], device=student.device)
    q = log.exp()
    r = teacher.detach().softmax(-1) * (1 - ink.RHO)
    r[x, labels] += ink.RHO
    parts = [divergence(g.pool(q), g.pool(r)) for g in hierarchy.groups]
    parts.append(divergence(q, r))
    return -log[x, labels] + torch.stack(parts, dim=1).mean(1)


@torch.no_grad()
def values_and_gradient(student, teacher, labels, hierarchy):
    """Derivative with respect to all logit rows, prior to example weighting.

    Form q_i / Q_g before multiplying by the marginal (Q_g-R_g)*sqrt(Q_g).
    This avoids dividing by the square root of a possibly tiny mass. An
    underflowed group has no represented child mass and contributes zero.
    """
    if (
        student.ndim != 2
        or teacher.shape != student.shape
        or labels.shape != (len(student),)
    ):
        raise ValueError("Expected paired logits for the same action histories")
    if len(hierarchy.order) != student.size(1) or len(hierarchy.groups) != 3:
        raise ValueError("Expected three prefix tables and a full action")
    log = student.to(torch.float64).log_softmax(-1)
    x = torch.arange(student.shape[0], device=student.device)
    ce = -log[x, labels]
    q = log.exp_()
    r = teacher.to(torch.float64).softmax(-1).mul_(1 - ink.RHO)
    r[x, labels] += ink.RHO
    grad = q.clone()
    grad[x, labels] -= 1
    # If q=softmax(z), pull a mass-weighted derivative h back as h - q sum(h).
    losses = []
    active = (q - r) * q.sqrt()
    for g in hierarchy.groups:
        a, b = g.pool(q), g.pool(r)
        losses.append(divergence(a, b))
        group = (a - b) * a.sqrt()
        safe = a.masked_fill_(a == 0, 1.0)
        share = q / safe.index_select(1, g.key)
        active.addcmul_(share, group.index_select(1, g.key))
        del a, b, group, share, safe
    losses.append(divergence(q, r))
    active.addcmul_(q, active.sum(dim=1, keepdim=True), value=-1.0)
    grad.add_(active, alpha=0.125)
    stats = dict(
        ce=ce,
        correct=q.argmax(-1) == labels,
        teacher_target=r[x, labels],
        levels=torch.stack(losses, dim=1),
    )
    return stats, grad
