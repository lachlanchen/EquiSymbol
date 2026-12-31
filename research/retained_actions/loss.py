"""Relative entropy over a refusal or a located action on one physical page."""

from __future__ import annotations
import torch
from torch.nn import functional as F
from equisymbol.addressed_reader import Forecast, MASK


def branch(old, now):
    """The masks depend only on the supplied layout. Empty rows carry zero mass.

    A right edge beyond the printed page can have exact log zero. Never
    subtract two infinities. Leave an inconsistent support visible as an
    infinite loss when a positive old route has been dropped.
    """
    off = old <= MASK * 0.5
    lp = old.masked_fill(off, 0.0)
    lq = now.masked_fill(off, 0.0)
    return (old.exp() * (lp - lq)).sum(-1)


def relative(reference: Forecast, learning: Forecast, windows):
    """Per document, before merging alternative actions to equal output strips."""
    old = reference.positive
    new = learning.positive
    text = branch(old.log_quote, new.log_quote)
    routed = branch(old.log_view, new.log_view)
    quoted = routed + (old.log_view.exp() * text[windows.clamp_min(0)]).sum(1)
    inside = torch.stack(
        [quoted, *[branch(p, q) for p, q in zip(old[3:], new[3:], strict=True)]], 1
    )
    action = branch(old.log_kind, new.log_kind) + (old.log_kind.exp() * inside).sum(1)
    u = reference.log_odds
    v = learning.log_odds
    accept = u.sigmoid()
    binary = (F.logsigmoid(u) - F.logsigmoid(v)) * accept + (
        F.logsigmoid(-u) - F.logsigmoid(-v)
    ) * (-u).sigmoid()
    return binary + accept * action


def third(old, final):
    if old.keys() != final.keys():
        raise ValueError("Names changed")
    result = {}
    for k, x in old.items():
        y = final[k]
        if x.dtype != y.dtype or x.shape != y.shape:
            raise ValueError("Incompatible tensors")
        if x.is_floating_point():
            if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
                raise ValueError("Non-finite endpoint")
            result[k] = ((x.double() * 2 + y.double()) / 3).to(x.dtype)
        elif torch.equal(x, y):
            result[k] = x.clone()
        else:
            raise ValueError("Non-floating state changed")
    return result
