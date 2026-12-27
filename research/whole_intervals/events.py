"""Likelihood on an ordered interval with repeated positive and competing events."""

import torch
from torch.nn import functional as F


def dropout(block, inputs, x):
    return F.dropout(x, p=0.1, training=block.training)


def regularize(model):
    targets = [model.initial] + [t for b in model.body for t in (b.combine, b.down)]
    return [t.register_forward_hook(dropout) for t in targets]


def log_partition(z, cap=128):
    # The trailing window never wraps. Invalid passage coordinates carry -infinity.
    # Sum once over all cells, avoiding logsumexp of a wholly masked sub-window.
    cap = min(cap, z.size(1))
    end = F.pad(z[..., 1], (0, cap - 1), value=-torch.inf).unfold(1, cap, 1)
    return torch.logsumexp((z[..., 0, None] + end).flatten(1), dim=-1)


def event(z, spans, offset):
    # Span coordinates are local to the crop. For an absent rival choose an
    # inert valid site in its empty first slot, then turn off the entire term.
    keep = spans[..., 0] >= 0
    exists = keep.any(1)
    keep = keep.clone()
    keep[:, 0] |= ~exists
    where = offset[:, None, None] + spans.clamp_min(0)
    score = z.gather(1, where).sum(2)
    value = torch.logsumexp(score.masked_fill(~keep, -torch.inf), dim=1)
    return value, exists


def loss(endpoint, g, positive, negative, paired, cap=128):
    z = endpoint.masked_fill(~g["valid"][..., None], -torch.inf)
    left = g["valid"].long().argmax(1)
    # Both costs are recorded in both runs. Only the selected scalar has gradient.
    with torch.set_grad_enabled(not paired and torch.is_grad_enabled()):
        point = F.cross_entropy(
            z.transpose(1, 2).reshape(-1, z.shape[1]), g["labels"].flatten()
        )
    with torch.set_grad_enabled(paired and torch.is_grad_enabled()):
        norm = log_partition(z, cap)
        hit, _ = event(z, positive, left)
        rival, active = event(z, negative, left)
        whole = 0.5 * (norm - hit).mean()
        competition = (active * F.softplus(rival - hit)).mean()
        objective = whole + 0.25 * competition
    with torch.no_grad():
        correct = (z.argmax(1) == g["labels"]).all(1)
        info = torch.stack((point, whole, competition, correct.sum(), active.sum()))
    return (objective if paired else point), info
