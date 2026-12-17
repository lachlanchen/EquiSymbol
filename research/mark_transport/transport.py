"""Predict a distribution and latent boundary pair on another number of marks."""

from __future__ import annotations
import torch
from torch.nn import functional as F
from research.evidence_geometry import geometry as g


def endpoints(mapping, width=g.WIDTH):
    """Flattened destination for [i,i+d]. Invalid interval slots carry no mass."""
    begin = mapping.long()
    ends = F.pad(begin, (0, width - 1)).unfold(1, width, 1)
    return (begin.unsqueeze(-1) * (width - 1) + ends).flatten(1)


def transfer(probability, index):
    return torch.zeros_like(probability).scatter_add_(1, index, probability)


def features(z, mapping, active):
    """Average the teacher's vectors over each new position's full inverse image."""
    ids = mapping.long()
    sum_z = torch.zeros_like(z).scatter_add_(
        1, ids.unsqueeze(-1).expand_as(z), z.masked_fill(~active[:, :, None], 0)
    )
    n = z.new_zeros(ids.shape).scatter_add_(1, ids, active.to(z.dtype))
    return sum_z / n.clamp_min_(1).unsqueeze(-1)


def discrepancy(student, reference, z, width=g.WIDTH):
    diff = student.softmax(-1) - reference
    terms = g.moments(diff.unflatten(-1, (-1, width)), z)
    return sum(t.square().flatten(1).sum(1) for t in terms) / 3


def kl(student, law, temp):
    log_q = (student / temp).log_softmax(-1)
    masked = law <= 0
    return (law * (law.log().masked_fill(masked, 0) - log_q.masked_fill(masked, 0))).sum(-1)


def transport(student, clean, hidden, sizes, mapping, predict):
    """Including predictions with multiple possible old locations. Only the student receives gradients."""
    if mapping is None:
        return g.divergence(student, clean.detach()), student.new_zeros(len(student))
    with torch.no_grad():
        dest = endpoints(mapping)
        soft = transfer((clean / g.TEMPERATURE).softmax(-1), dest)
        torch._assert_async(
            (soft.sum(1) - 1).abs().max() < 3e-5, "Interval probability must survive contraction"
        )
        if predict:
            pos = g.passage(sizes, mapping.shape[1])
            z = features(g.centered(hidden, sizes), mapping, pos)
            exact = transfer(clean.softmax(-1), dest)
    divergence = kl(student, soft, g.TEMPERATURE)
    loss = discrepancy(student, exact, z) if predict else torch.zeros_like(divergence)
    return divergence, loss
