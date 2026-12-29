"""Enumerate every legal route independently and compare derivatives."""

import torch
from torch.nn import functional as F
from equisymbol.reading_on import navigation as m


def scalar(values, left, right, bias, features, goal, n, hits, overlap, valid, alpha):
    loss = []
    for b in range(len(values)):
        allowed = valid[b].nonzero().flatten().tolist()
        windows = torch.softmax(torch.stack([values[b, k] for k in allowed]), 0)
        total = []
        keep = []
        for at, k in enumerate(allowed):
            width = SIZES[b][k]
            locations = [
                (i, j)
                for i in range(width)
                for j in range(i, min(i + len(bias), width))
            ]
            logits = torch.stack(
                [left[b, k, i] + right[b, k, j] + bias[j - i] for i, j in locations]
            )
            steps = torch.softmax(logits, 0)
            mass = [
                windows[at] * prob
                for prob, (i, j) in zip(steps, locations)
                if j - i + 1 == n[b] and hits[b, k, i]
            ]
            total.extend(mass)
            if mass:
                keep.append(at)
        if not total:
            high = max(overlap[b, k] for k in allowed)
            keep = [at for at, k in enumerate(allowed) if overlap[b, k] == high]
        penalty = -sum(windows[i] for i in keep).log()
        if total:
            penalty -= sum(total).log()
        mean = sum(features[b, allowed[i]] for i in keep) / len(keep)
        pred = 1 - F.cosine_similarity(mean, goal[b], dim=0)
        loss.append((penalty + alpha * pred) * (1 if total else 0.25))
    return sum(loss) / len(loss)


SIZES = [[5, 3, 4], [4, 2, 4], [5, 3, 2]]


def check(alpha):
    rng = torch.Generator().manual_seed(312029)

    def p(*shape):
        return torch.randn(
            *shape, dtype=torch.float64, generator=rng, requires_grad=True
        )

    args = (p(3, 3), p(3, 3, 5), p(3, 3, 5), p(4), p(3, 3, 7))
    values, start, end, bias, features = args
    valid = torch.tensor([[1, 1, 1], [1, 1, 0], [1, 1, 1]], dtype=torch.bool)
    overlap = torch.tensor([[2, 2, 1], [1, 1, 0], [1, 3, 1]])
    hits = torch.zeros(3, 3, 5, dtype=torch.bool)
    hits[0, 0, 0:3] = True
    hits[0, 1, 1] = True
    hits[2, 1, 0] = True
    goal = p(3, 7).detach()
    n = torch.tensor([2, 3, 3])
    full = scalar(*args, goal, n, hits, overlap, valid, alpha)
    prob = m.energy(start, end, bias, torch.tensor(SIZES))
    fast, _ = m.objective(values, prob, features, goal, n, hits, overlap, valid, alpha)
    exact = torch.autograd.grad(full, args)
    deriv = torch.autograd.grad(fast, args)
    norm = m.pool(values, valid)[..., None, None].exp() * prob.exp()
    err = max((a - b).abs().max().item() for a, b in zip(exact, deriv, strict=True))
    report = dict(
        loss=abs(fast.item() - full.item()),
        gradient=err,
        total=(norm.sum((1, 2, 3)) - 1).abs().max().item(),
    )
    assert all(torch.isfinite(v).all() for v in deriv) and max(report.values()) < 1e-11
    return report
