"""Likelihood of a physical fixation, marginalized over predicting windows."""

import torch
from torch.nn import functional as F

STRIDE = 8
SIGMA = 4.0


def distribution(points, uv):
    if points.ndim != 3 or points.shape[2] != 3 or uv.shape != (len(points), 2):
        raise ValueError("Expected a batch of per-window estimates and measured points")
    center = (
        torch.arange(points.shape[1], device=points.device, dtype=points.dtype) + 0.5
    ) * STRIDE
    dx = points[..., 1] * STRIDE + center - uv[:, 0, None]
    dy = points[..., 2] * STRIDE + 16.0 - uv[:, 1, None]
    square = dx.square() + dy.square()
    prior = F.log_softmax(points[..., 0], dim=-1)
    return prior, -square / (2 * SIGMA**2)


def score(points, uv):
    log_prior, log_kernel = distribution(points, uv)
    return -torch.logsumexp(log_prior + log_kernel, dim=-1)


@torch.no_grad()
def observe(points, uv, radius=8.0, probes=8):
    """Check the finite certificate for the true point on supervised images.

    The chosen radius measures geometry only. A recognised glyph also needs a
    correct crop and an alphabet which reads that crop unambiguously.
    """
    import math

    prior, k = distribution(points.double(), uv.double())
    p = prior.exp()
    keep = prior.argsort(dim=-1, descending=True, stable=True)[:, :probes]
    select = p.gather(1, keep)
    z = (p * k.exp()).sum(-1)
    cut = -(radius**2) / (2 * SIGMA**2)
    c = math.exp(cut)
    good = (select * (k.gather(1, keep) > cut)).sum(-1)
    ignored = 1.0 - select.sum(-1)
    assert (z <= c + (1.0 - c) * (good + ignored) + 1e-11).all()
    yes = z > c + (1.0 - c) * (0.5 + ignored) + 1e-11
    assert (good[yes] > 0.5).all()
    return dict(
        n=len(points),
        radius=radius,
        probes=probes,
        certified=int(yes.sum()),
        majority=int((good > 0.5).sum()),
        mean_evidence=float(z.mean()),
        mean_discarded=float(ignored.mean()),
    )
