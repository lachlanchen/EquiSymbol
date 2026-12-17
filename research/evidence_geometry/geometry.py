"""A predictive loss over pairs of physical positions, with linear memory in page length."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from equisymbol.phrase_reader import Field

WIDTH = 96
TEMPERATURE = 2.0
MASK = 3


def passage(sizes, n):
    i = torch.arange(n, device=sizes.device)[None]
    return (i >= sizes[:, :1]) & (i < sizes.sum(-1, keepdim=True))


def conceal(field: Field, generator):
    """Hide a whole run at once, preserving the width and original addresses.

    Geometry is observed even at a hole. It can carry length or spacing cues.
    Explicit matches and the optical vectors at the covered positions cannot.
    """
    words = field.words
    owner = field.marks.long() & 1023
    eligible = torch.zeros_like(words, dtype=torch.long)
    eligible.scatter_add_(1, owner, passage(field.sizes, owner.size(1)).long())
    row = torch.rand((words.size(0), 1), device=words.device, generator=generator) < 0.5
    draw = torch.rand(words.shape, device=words.device, generator=generator) < 0.2
    hidden = row & draw & (words >= 5) & (eligible != 0)
    removed = hidden.gather(1, owner) & passage(field.sizes, owner.size(1))
    return (
        field._replace(
            words=words.masked_fill(hidden, MASK),
            optics=field.optics.masked_fill(removed[..., None], 0),
            layout=field.layout.masked_fill(removed[..., None], 0),
        ),
        hidden.sum(),
        removed.sum(),
    )


def centered(features, sizes, rotate=False):
    """One unit feature vector for each physical location, frozen in the objective."""
    b, t, c = features.shape
    inside = passage(sizes, t).unsqueeze(-1)
    x = features.detach().masked_fill(~inside, 0)
    mean = x.sum(1, keepdim=True) / sizes[:, 1].view(b, 1, 1)
    x = F.normalize((x - mean).masked_fill(~inside, 0), dim=-1, eps=1e-6)
    if not rotate:
        return x
    lo, n = sizes.long().unbind(-1)
    offset = torch.arange(t, device=x.device)[None, :] - lo[:, None] + (n // 2)[:, None]
    address = lo[:, None] + torch.remainder(offset, n[:, None])
    return x.gather(1, address[..., None].expand(-1, -1, c)).masked_fill(~inside, 0)


def moments(delta, vectors):
    """Sum start, end and ordered-pair features of an interval measure.

    delta[b,i,d] has end i+d, and must vanish for impossible intervals.
    Each W by W block of offsets is skewed to W by 2W absolute columns by
    padding with W+1 zeros on the right and changing the row stride to 2W.
    Each end lies in this block or its right neighbor. No [B,T,T] matrix
    or per-interval outer product is constructed.
    """
    b, t, w = delta.shape
    c = vectors.shape[-1]
    if min(b, t, w, c) < 1 or vectors.shape[:2] != (b, t):
        raise ValueError("Misaligned interval projection")
    pad = (-t) % w
    parts = (t + pad) // w
    d = F.pad(delta, (0, 0, 0, pad)).reshape(b, parts, w, w)
    block = F.pad(d, (0, w + 1)).flatten(2)[:, :, :-w].reshape(b, parts, w, 2 * w)
    x = F.pad(vectors, (0, 0, 0, pad + w))
    here = x[:, :-w].reshape(b, parts, w, c)
    pair = x.unfold(1, 2 * w, w).transpose(-1, -2)
    # Fuse the sum over the ending coordinate before the outer product.
    weighted = block @ pair
    begin = (d.sum(-1, keepdim=True) * here).sum((1, 2))
    end = weighted.sum((1, 2))
    together = here.flatten(1, 2).transpose(1, 2) @ weighted.flatten(1, 2)
    return begin, end, together


def discrepancy(student, teacher, vectors, width=WIDTH):
    """Squared distance to the intact teacher's latent distribution of answers."""
    delta = student.softmax(-1) - teacher.detach().softmax(-1)
    got = moments(delta.unflatten(-1, (-1, width)), vectors.detach())
    return sum(x.square().flatten(1).sum(-1) for x in got) / 3


def divergence(student, teacher, temperature=TEMPERATURE):
    """KL(r_T || p_T) for the same legal band in each view, including padding."""
    s = (student / temperature).log_softmax(-1)
    t = (teacher.detach() / temperature).log_softmax(-1)
    # A forbidden position has -infinity in both inputs. Mask the difference
    # before multiplication so the contribution and its derivative are zero.
    illegal = t.isneginf()
    log_ratio = t.masked_fill(illegal, 0) - s.masked_fill(illegal, 0)
    return (t.exp() * log_ratio).sum(-1)
