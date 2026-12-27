"""Temperature projection onto the probabilities of physical endpoints."""

import torch
import torch.nn.functional as F
from research.whole_intervals.events import log_partition


def left_log_mass(z, cap):
    """Sum out the legal right marks for each left mark."""
    cap = min(cap, z.size(1))
    ends = F.pad(z[..., 1], (0, cap - 1), value=-torch.inf).unfold(1, cap, 1)
    return z[..., 0] + torch.logsumexp(ends, dim=2)


@torch.no_grad()
def marginals(teacher, valid, temperature=2.0, cap=128):
    """Any band of legal spans, including gaps in the valid sites.

    The two vectors sum to one each. They are sufficient for transferring
    this distribution to any additive student with the same legal set.
    """
    z = (teacher / temperature).masked_fill(~valid[..., None], -torch.inf)
    a = left_log_mass(z, cap)
    b = left_log_mass(z.flip((1, 2)), cap).flip(1)
    return torch.stack((a.softmax(1), b.softmax(1)), dim=-1)


def crops(logits, target, valid, temperature=2.0, cap=128):
    """Per-image CE. Replace invalid logits *before* the inner product."""
    z = logits / temperature
    norm = log_partition(z.masked_fill(~valid[..., None], -torch.inf), cap)
    mean_score = (target * z.masked_fill(~valid[..., None], 0.0)).sum((1, 2))
    return norm - mean_score


def panels(logits, teacher, temperature=2.0):
    """Specialization to disjoint panels scored at a single control mark."""
    target = (teacher.detach() / temperature).softmax(-1)
    z = logits / temperature
    return torch.logsumexp(z, dim=-1) - (
        target * z.masked_fill(torch.isneginf(teacher), 0.0)
    ).sum(-1)


def block(lengths, rng):
    """Choose a contiguous fifth in the original, unpadded passage."""
    width = (lengths + 4) // 5
    u = torch.rand(
        lengths.shape, generator=rng, device=lengths.device, dtype=torch.float64
    )
    start = (u * (lengths - width + 1)).long()
    return start, start + width


def hide_span(x, valid, rng):
    n = valid.long().cumsum(1)
    a, b = block(n[:, -1:], rng)
    hidden = valid & (n > a) & (n <= b)
    return x.masked_fill(hidden[..., None], 0.0), (b - a).sum()


def hide_options(x, widths, rng):
    """Mask only the passage once in the original bank, before branching."""
    lengths = torch.as_tensor([p[0] for p in widths], device=x.device)
    sizes = torch.as_tensor([sum(p) for p in widths], device=x.device)
    offset = sizes.cumsum(0) - sizes
    a, b = block(lengths, rng)
    i = torch.arange(x.size(0), device=x.device)[:, None] - offset[None, :]
    return x.masked_fill(((i >= a) & (i < b)).any(1, keepdim=True), 0.0), (b - a).sum()


def mixed_order(na, nb):
    """Merge two sorts by fractional time. Use exact cross-products."""
    assert na > 0 and nb > 0
    i = j = 0
    while i < na or j < nb:
        if (i + 1) * nb <= (j + 1) * na:
            yield "span"
            i += 1
        else:
            yield "option"
            j += 1
