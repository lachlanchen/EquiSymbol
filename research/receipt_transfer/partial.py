"""Marginalize all matching proposals and mask the unobserved roles."""

import torch
from torch.nn import functional as F
from equisymbol.visual_dialogue import amount_lens as m
from research.amount_reader import teach as t

TOTAL = m.NAMES.index("total")


def support(g, labels, p, rows, cut):
    correct, local = t.targets(g, labels, p)
    alternatives = F.one_hot(correct, m.SITES + 1).bool()
    active = torch.arange(len(rows), device=p.device) < cut
    proposals = alternatives & active[:, None, None]
    # Compute on device. Use explicit annotation order for the single-site control.
    overlap = t.overlap(m.boxes(p), m.boxes(g))
    quality, nearest = overlap.max(-1)
    positive = torch.zeros(g.shape[:2], dtype=torch.bool, device="cpu")
    for i in range(cut, len(rows)):
        for j in rows[i]["answers"]:
            positive[i, j] = True
    eligible = positive.to(p.device).gather(1, nearest) & (quality >= 0.26)
    proposals[:, TOTAL, 1:] |= eligible
    first = nearest.masked_fill(~eligible, g.shape[1]).min(-1, keepdim=True).values
    chosen = quality.masked_fill((nearest != first) | (~eligible), -1.0).argmax(-1)
    alone = F.one_hot(chosen, m.SITES).bool() & eligible
    first_set = proposals.clone()
    first_set[cut:, TOTAL, 1:] = alone[cut:]
    empty_set = proposals.clone()
    empty_set[:, :, 0] |= ((~active) & eligible.any(-1))[:, None] & (
        torch.arange(m.D, device=p.device) != TOTAL
    )[None, :]
    return {"set": proposals, "first": first_set, "empty": empty_set}, local, active


def partial_nll(logits, allowed):
    """Return a vector of per-page costs, with a finite gradient for empty masks."""
    if allowed.dtype != torch.bool or allowed.shape != logits.shape or logits.ndim != 3:
        raise ValueError("Expected one boolean set per role and document")
    z = logits.float() if logits.element_size() < 4 else logits
    seen = allowed.any(-1)
    safe = allowed | ~seen[..., None]
    observed = z.masked_fill(~safe, -torch.inf).logsumexp(-1)
    cost = torch.where(seen, z.logsumexp(-1) - observed, 0.0)
    return cost.sum(-1) / seen.sum(-1).clamp_min(1)


def objective(logits, allowed, coarse, targets, cord):
    loss = partial_nll(logits, allowed).mean()
    cost = F.cross_entropy(coarse.transpose(1, 2), targets, reduction="none")
    factor = (1 + 3 * (targets > 0).float()) * cord[:, None]
    aux = (cost * factor).sum() / factor.sum().clamp_min(1.0)
    choice = logits.detach().argmax(-1, keepdim=True)
    score = allowed.gather(-1, choice).sum() / allowed.any(-1).sum().clamp_min(1)
    return loss + 0.25 * aux, torch.stack([loss, aux, score])
