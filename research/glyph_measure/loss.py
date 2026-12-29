"""Point targets, conserved fractional supervision and cumulative risk."""

import torch
from torch.nn import functional as F
from research.ink_span import optics
from research.reading_refocus.focus import probabilities
from . import study as s

STATS = (
    "loss",
    "letter",
    "width",
    "where",
    "cumulative",
    "short",
    "count_mae",
    "whole_count",
    "top1",
    "top1_true_lines",
    "hidden",
    "examples",
    "true",
    "largest",
    "exclusive",
    "mass_error",
)


def truth(batch, kind):
    sites = batch["site"]
    if kind == "point":
        return sites[..., None], torch.ones_like(sites, dtype=torch.float32)[..., None]
    if kind not in ("flow", "density"):
        raise ValueError("Unknown training variant")
    # Pixel centre of the advance, relative to the origin of site zero,
    # in eighths of a lattice spacing. Integer widths may be odd or even.
    start = sites * 4 + batch["shift"] - batch["width"] // 2
    code = 2 * start + batch["width"] - 4
    i = code // 8
    d = (code % 8).float() / 8
    return torch.stack((i, i + 1), 2), torch.stack((1 - d, d), 2)


def risk(mass, actual, width=8):
    r = (mass - actual).cumsum(-1)
    value = r - F.pad(r[:, :-width], (width, 0))
    return (r * r).mean(), value.square().mean()


def gradient(diff, length=8):
    # Closed-form derivative for the cumulative correction alone.
    prefix = diff.cumsum(-1)
    current = prefix - F.pad(prefix[:, :-length], (length, 0))
    derivative = prefix + 4 * (current - F.pad(current[:, length:], (0, length)))
    return derivative.flip(-1).cumsum(-1).flip(-1) / diff.numel()


def objective(learner, batch, kind, amp=True):
    if kind not in s.ARMS:
        raise ValueError(kind)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        pred, vec = learner(batch["gray"])
    logits = pred[..., 0].contiguous()
    index, weight = truth(batch, kind)
    n, count, k = index.shape
    at = index.flatten(1)
    occupy = torch.zeros_like(logits)
    # Distinct sites by construction (minimum eight-column centre separation).
    occupy.scatter_(1, at, weight.flatten(1))
    scores = probabilities(learner, optics.gather(vec, at))
    width = optics.gather(pred, at)

    def labels(values):
        return values[:, :, None].expand(-1, -1, k).flatten()

    clean = labels(batch["label"])
    part = weight.flatten()
    letters = F.cross_entropy(scores.flatten(0, 1), clean, reduction="none")
    sizes = F.cross_entropy(
        width[..., 5:].reshape(-1, 32), labels(batch["width"]) - 1, reduction="none"
    )
    letter = (letters * part).sum() / (n * count)
    span = (sizes * part).sum() / (n * count)
    mass = logits.sigmoid()
    a, b = risk(mass, occupy)
    if kind == "point":
        cross = F.softplus(torch.where(occupy > 0, -logits, logits))
        phase = F.cross_entropy(width[..., 1:5].reshape(-1, 4), labels(batch["shift"]))
        where = (cross * (1 + 3 * occupy)).mean() * 4 + 0.45 * phase
    else:
        where = F.binary_cross_entropy_with_logits(logits, occupy) * 8
    result = letter + 0.35 * span + where
    if kind == "flow":
        result = result + 0.5 * a + 2 * b
    with torch.no_grad():
        hit = (part * (scores.argmax(2).flatten() == clean).float()).view(n, -1).sum(
            1
        ) / count
        true = batch["formation"].float()
        estimated = (logits >= 0).float().sum(1) if kind == "point" else mass.sum(1)
        delta = (estimated - count).abs()
        stats = torch.stack(
            [
                result,
                letter,
                span,
                where,
                a,
                b,
                delta.mean(),
                ((estimated + 0.5).floor() == count).float().mean(),
                hit.mean(),
                (hit * true).sum() / true.sum().clamp_min(1),
                (batch["erased"] > 0).float().mean(),
                hit.new_tensor(n),
                true.sum(),
                batch["last"].max(),
                (at[:, 1:] > at[:, :-1]).float().mean(),
                (occupy.sum(1) - count).abs().max(),
            ]
        )
    return result, stats
