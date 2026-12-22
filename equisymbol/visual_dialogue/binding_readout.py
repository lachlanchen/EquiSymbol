"""Production choice of one original region, without access to character names."""

from __future__ import annotations
import numpy as np
import torch
from . import binding_eyes as vision


def request(sheet, query, device):
    return tuple(
        torch.as_tensor(a, device=device).unsqueeze(0).float()
        if isinstance(a, np.ndarray)
        else torch.as_tensor([a], device=device)
        for a in vision.pack(sheet, query)
    )


def erase(batch):
    return (*batch[:3], torch.zeros_like(batch[3]))


def metric(batch):
    scene, question, n, m = batch
    return (
        torch.cat(
            (
                scene[..., : vision.w.DIM],
                torch.zeros_like(scene[..., vision.w.DIM : vision.VISUAL]),
                scene[..., vision.VISUAL :],
            ),
            -1,
        ),
        torch.cat(
            (
                question[..., : vision.w.DIM],
                torch.zeros_like(question[..., vision.w.DIM :]),
            ),
            -1,
        ),
        n,
        m,
    )


@torch.inference_mode()
def select(model, batch, n, *, mean=False, inspect=False):
    values = model(*batch, mean=mean, features=inspect)
    scores = (values[0] if inspect else values)[0, :n].double().cpu().numpy()
    if not np.isfinite(scores).all():
        raise FloatingPointError("Invalid choice")
    if not inspect:
        return scores
    if mean:
        raise ValueError("Use the assignment law for inspection")
    return scores, tuple(
        value[0].cpu().numpy()
        for value in (values[1][:, :n], values[2][:, :, :n], values[3][:, :, :n, :n])
    )


def intervention(factors):
    """Double precision from realised factor logits. Test one context site at a time."""
    b, a, e = (x.astype(np.float64) for x in factors)
    la = np.pad(a, ((0, 0), (0, 1)))
    energy = np.pad(e, ((0, 0), (0, 0), (0, 1)))
    terms = la[:, None, :] + energy
    den = np.logaddexp.reduce(terms, axis=2)
    weights = np.exp(terms - den[..., None])
    score = b + (den - np.logaddexp.reduce(la, axis=1)[:, None]).sum(0)
    if not np.isfinite(score).all():
        raise FloatingPointError("Invalid partition")
    # Stable log deletion from exclusive prefix and suffix sums, even at p=1.
    pref = np.logaddexp.accumulate(terms, axis=-1)
    suff = np.logaddexp.accumulate(terms[..., ::-1], axis=-1)[..., ::-1]
    prior = np.pad(pref[..., :-2], ((0, 0), (0, 0), (1, 0)), constant_values=-np.inf)
    after = score[:, None] + (np.logaddexp(prior, suff[..., 1:]) - den[..., None]).sum(
        0
    )
    return score, weights, after


def detail(factors, winner):
    score, p, after = intervention(factors)
    n = len(score)
    best = int(np.argmax(score))
    second = float(np.max(np.delete(score, winner))) if n > 1 else None
    final = after.argmax(0)
    sites = p[:, winner, :-1]
    ratio = float(np.exp(second - score[winner])) if second is not None else 0.0
    linear = 1.0 - sites.sum(0)
    product = (1.0 - sites).prod(0)
    bound = ratio + 1.0e-9
    certain = product > bound
    if np.any(certain & (final != winner)):
        raise ArithmeticError("Contradictory occupancy certificate")
    influence = after[winner] - score[winner]
    peak = int(np.argmin(influence))
    return dict(
        double_choice=best,
        changed=np.flatnonzero(final != winner).tolist(),
        runner_gap=None if second is None else float(score[winner] - second),
        certified=int(certain.sum()),
        simple=int((linear > bound).sum()),
        most_influential=peak,
        alternative=int(final[peak]),
        log_survival=float(influence[peak]),
        roles=p[:, winner].tolist(),
    )
