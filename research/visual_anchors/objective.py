"""Predict a target drawing from an unsegmented line, with no fixed classifier.

The current reference set is one clean thumbnail per distinct visible
training identity in this batch. Use those integer addresses only to
assemble positives and prevent duplicate positives becoming negatives.
"""

import torch
from torch.nn import functional as F

from research.line_eye.objective import prepare, mean_among

METRICS = (
    "loss",
    "heat",
    "placement",
    "blank",
    "match",
    "ranking",
    "latent",
    "shown",
    "hidden",
    "gap_hits",
    "positive_hits",
    "links",
    "link_hits",
    "link_nonspace",
)


def joint_loss(logits, keys, anchors, truth, shown):
    """One positive to 32 distinct negatives in expectation. No assumed negative is a true alias."""
    size = logits.shape[1]
    selected = logits.gather(1, truth[:, None]).squeeze(1)
    negatives = F.softplus(logits).scatter(1, truth[:, None], 0.0)
    matched = mean_among(F.softplus(-selected) + 32 * negatives.sum(1) / max(1, size - 1), shown)
    ranking = mean_among(F.cross_entropy(logits, truth, reduction="none"), shown)
    # There is no gradient into the intact target from a covered position.
    latent = mean_among(1 - (keys * anchors[truth].detach()).sum(-1), ~shown)
    return matched, ranking, latent


def criterion(model, batch, rng, templates):
    """Retain the original localization targets while replacing alphabet decisions."""
    raw, labels, points = batch
    b, _, width = raw.shape
    image, center, length, hide = prepare(raw, labels, points, rng)
    logits, spatial = model(image)
    logits = logits.float()
    a, j = torch.nonzero(labels, as_tuple=True)
    x = center[a, j] * 0.5
    t = x.long()
    shown = ~hide[a, j]
    slot = labels[a, j].long() - 1
    real = torch.zeros((b, width // 2), device=raw.device, dtype=logits.dtype)
    real[a, t] = 1.0
    weights = 1 - 0.85 * F.max_pool1d(real[:, None], 3, stride=1, padding=1).squeeze(1)
    weights[a, t] = shown.float()
    ll = logits[..., 0]
    ce = F.binary_cross_entropy_with_logits(ll, real, reduction="none")
    heat = (weights * (real - ll.sigmoid()).square() * ce).sum() / shown.sum().clamp(min=1)
    read = logits[a, t]
    expected = torch.stack((x - t - 0.5, (length[a, j] / 16).log()), -1)
    delta = F.smooth_l1_loss(read[:, 1:3], expected, beta=0.15, reduction="none")
    placement = mean_among(delta[:, 0] + 2 * delta[:, 1], shown)
    is_gap = slot == 0
    blank = mean_among(
        F.binary_cross_entropy_with_logits(read[:, 3], is_gap.float(), reduction="none"), shown
    )
    ids, truth = torch.unique(slot, sorted=True, return_inverse=True)
    anchors = model.encode(templates.index_select(0, ids))
    keys = model.predict(spatial[a, t])
    sim = model.compare(keys, anchors)
    binary, ranking, latent = joint_loss(sim, keys, anchors, truth, shown)
    loss = heat + placement + 0.5 * blank + 0.4 * binary + 0.55 * ranking + 0.2 * latent
    with torch.no_grad():
        gaps = (((read[:, 3] > 0) == is_gap) & shown).sum()
        value, choice = sim.max(1)
        linked = (value > 0) & shown
        correct = choice == truth
        row = torch.stack(
            (
                loss,
                heat,
                placement,
                blank,
                binary,
                ranking,
                latent,
                shown.sum(),
                (~shown).sum(),
                gaps,
                (correct & shown).sum(),
                linked.sum(),
                (correct & linked).sum(),
                (correct & linked & ~is_gap).sum(),
            )
        )
        assert row.shape == (len(METRICS),)
    return loss, row


def report(sums, n):
    return {
        k: float(x) / n if j < 7 else int(x)
        for j, (k, x) in enumerate(zip(METRICS, sums.cpu().tolist(), strict=True))
    }
