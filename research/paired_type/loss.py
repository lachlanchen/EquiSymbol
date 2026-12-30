"""Evaluate the full CTC likelihood without ever building a joint grid for Pair."""

from dataclasses import dataclass
import math
import numpy as np
import torch
from torch.nn import functional as F
from equisymbol import visual_grid as g


@dataclass(frozen=True)
class Transcript:
    slots: torch.Tensor
    order: torch.Tensor
    active: torch.Tensor
    length: torch.Tensor
    full: torch.Tensor


def encode(y, device):
    """Column zero is blank. Later repeats have the same address as the first."""
    if y.ndim != 2 or len(y) == 0 or y.dtype.kind not in "iu":
        raise ValueError("A batch of transcripts is required")
    _, dim = y.shape
    length = y[:, 0].astype("i4")
    mask = np.arange(dim - 1)[None, :] < length[:, None]
    if (
        min(length) < 1
        or max(length) >= dim
        or y.max() >= g.SIZE
        or y.min() < 0
        or not np.array_equal(y[:, 1:] != 0, mask)
    ):
        raise ValueError("Malformed transcript")
    codes = y.astype("i4")
    codes[:, 0] = 0
    # Each position points to its earliest matching site. Ignore padded aliases.
    indexes = np.argmax(codes[:, 1:, None] == codes[:, None, :], axis=2).astype("i4")
    codes[:, 1:][indexes != np.arange(1, dim)[None, :]] = -1
    live = np.flatnonzero((codes >= g.EXT).any(-1))
    return Transcript(
        torch.from_numpy(codes).to(device=device, dtype=torch.long),
        torch.from_numpy(indexes[mask]),
        torch.from_numpy(live).to(device=device, dtype=torch.long),
        torch.from_numpy(length),
        torch.from_numpy(y[:, 1:][mask].astype("i4")),
    )


def relevant(p, h, law, code):
    """Evaluate each target once. No alphabet renormalization on the target."""
    T = h.shape[1]
    outcome = code.slots
    direct = outcome.clamp(0, g.EXT)
    logits = p.gather(-1, direct[:, None, :].expand(-1, T, -1))
    if code.active.numel():
        ids = code.active
        keys = outcome.index_select(0, ids)
        address = (keys - g.EXT).clamp_min(0)
        tail = law.chosen(h.index_select(0, ids), address[:, None, :].expand(-1, T, -1))
        delta = tail.masked_fill((keys < g.EXT)[:, None, :], 0)
        logits = logits.index_add(0, ids, delta)
    return logits


def expand(values, slots):
    """Allocate at least half the mass to outcomes excluded by the target.

    All unused columns share that mass. No negative infinities, small
    residual probabilities or differentiation through a discrete path.
    """
    keep = (slots >= 0)[:, None, :]
    v = values - math.log(2)
    fill = 1 + (~keep).sum(-1, keepdim=True)
    left = (
        torch.log1p(-v.exp().masked_fill(~keep, 0).sum(-1, keepdim=True))
        - fill.to(v).log()
    )
    return torch.cat([torch.where(keep, v, left), left], dim=-1)


def ctc(logs, labels, length):
    time = logs.shape[1]
    return F.ctc_loss(
        logs.transpose(0, 1).contiguous(),
        labels.to(device=logs.device, dtype=torch.long),
        torch.full_like(length, time),
        length,
        blank=0,
        reduction="none",
    )


def nll(coarse, h, law, code):
    v = relevant(coarse, h, law, code)
    frame = expand(v, code.slots)
    natural = ctc(frame, code.order, code.length)
    return natural - frame.shape[1] * math.log(2)


def objective(coarse, h, law, code):
    value = nll(coarse, h, law, code)
    return (value / code.length.to(value)).mean()
