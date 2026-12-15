"""Predict canonical neighbourhoods from alternate images of the same marks."""

from __future__ import annotations
import torch
from torch.nn import functional as F
from .mark_encoder import code_scores

ARMS = ("pairs", "native", "moved", "qwen")
INVERSE_T = 12.0
WEIGHT = 0.5


def neighbours(table):
    """Entirely remove the diagonal. Every logit refers to another mark."""
    n = len(table)
    if n < 3 or table.ndim != 2 or not table.is_floating_point():
        raise ValueError("at least three visual vectors needed")
    with torch.autocast(device_type=table.device.type, enabled=False):
        z = table.float()
        angles = z @ z.T
        # Consecutive width-(n+1) blocks start at the diagonal. Collect
        # all entries except those diagonal entries, in original order.
        flat = angles.flatten()[1:].reshape(n - 1, n + 1)[:, :n]
        return flat.reshape(n, n - 1) * INVERSE_T


def relation(q, target, arm):
    if arm not in ARMS or len(q) != len(target):
        raise ValueError("unknown policy or unpaired examples")
    with torch.autocast(device_type=q.device.type, enabled=False):
        label = target.detach()
        if arm == "moved":
            label = label.roll(1, dims=0)
        logp = F.log_softmax(neighbours(label), -1)
        logq = F.log_softmax(neighbours(q), -1)
        return (logp.exp() * (logp - logq)).sum(-1).mean()


def objective(net, query, reference, canonical, arm):
    """Symmetric retrieval plus a distributional prediction in query space."""
    n = len(query)
    if len(reference) != n:
        raise ValueError("unpaired images")
    x, y = net(torch.cat((query, reference))).chunk(2, 0)
    with torch.autocast(device_type=query.device.type, enabled=False):
        pair = code_scores(x, y)
        j = torch.arange(n, device=query.device)
        base = 0.5 * (F.cross_entropy(pair, j) + F.cross_entropy(pair.T, j))
        extra = relation(x, canonical, arm)
        loss = base + (0.0 if arm == "pairs" else WEIGHT) * extra
        with torch.no_grad():
            values = torch.stack(
                (
                    base.detach(),
                    extra.detach(),
                    (pair.argmax(1) == j).float().mean(),
                    (x * y).sum(1).mean(),
                    x.mean(0).square().sum(),
                )
            )
        return loss, values
