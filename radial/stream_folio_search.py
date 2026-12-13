"""Read a set of ordered addresses without consulting a character code."""

from __future__ import annotations
import numpy as np
import torch

from .stream_concordance import SCORED, LEARNED, compare, through_field


def decisions(s, rule):
    if rule == "one":
        return [] if not len(s) else [int(np.argmax(s))]
    if rule is None:
        return []
    return np.flatnonzero(s >= float(rule)).tolist()


def exact_addresses(scores, kind, thresholds):
    if kind == "one":
        return decisions(scores["router"], "one")
    if kind == "empty":
        return []
    return decisions(scores[kind], thresholds[kind])


@torch.inference_mode()
def scores_for_page(views, shape, positions, requests, models, gate):
    """Queries indexed in the same bank as the page. Duplicated positions are retained."""
    n = len(positions)
    if n > 1024:
        raise ValueError("Expected at most 1024 target positions")
    methods = [*SCORED[: -len(LEARNED)], *models]
    if not n or not len(requests):
        return {a: np.zeros((len(requests), n), np.float32) for a in methods}
    ids = torch.as_tensor(positions, device=views.device, dtype=torch.long).unsqueeze(0)
    cue = torch.as_tensor(requests, device=views.device, dtype=torch.long).unsqueeze(0)
    terms = compare(
        views[cue], views[ids], cue[:, :, None] == ids[:, None, :], shape[cue], shape[ids], models, gate
    )
    positions = through_field(torch.stack([terms[k][0] for k in methods])).cpu().numpy()
    return dict(zip(methods, positions, strict=True))
