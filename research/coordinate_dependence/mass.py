"""The change of a joint distribution when its coordinates are read independently."""

from __future__ import annotations
from math import log
import numpy as np
import torch

CUSHION = 1e-10


def budgets(p, q):
    """Two unconditional grids, including the probability of entering the grid."""
    d = q - p
    error = torch.stack(
        [d.sum(-1).abs().amax(), d.sum(-2).abs().amax(), d.sum((-1, -2)).abs().amax()]
    )
    return d.abs().sum((-1, -2)), error


def compare(outside, log_grid):
    """Each frame is independent. Keep the blank and the old non-grid letters."""
    nr, nc = log_grid.shape[-2:]
    shape = log_grid.shape[:-2]
    if min(nr, nc) < 2 or shape != outside.shape[:-1] or outside.shape[-1] < 2:
        raise ValueError("Expected nontrivial coordinate axes and a positive gate")
    nroot = outside.shape[-1] - 1
    source = outside.double().log_softmax(-1)
    gate = source[..., -1:]
    logp = log_grid.double().flatten(-2).log_softmax(-1).reshape(log_grid.shape)
    logq = logp.logsumexp(-1, keepdim=True) + logp.logsumexp(-2, keepdim=True)
    original = torch.cat((source[..., :-1], gate + logp.flatten(-2)), -1)
    reduced = torch.cat((source[..., :-1], gate + logq.flatten(-2)), -1)
    p = (logp + gate[..., None]).exp()
    q = (logq + gate[..., None]).exp()
    L, error = budgets(p, q)
    outside_best = source[..., :-1].amax(-1).exp()
    best, choice = original.max(-1)
    best = best.exp()
    outside_wins = choice < nroot
    # If the best unchanged letter dominates the entire grid, there is no
    # need to form individual margins. A tie goes to the preceding letter.
    gate_safe = outside_wins & (outside_best >= gate.squeeze(-1).exp())
    generic = gate_safe.clone()
    strong = gate_safe.clone()
    # Partition rivals of a grid winner into two complementary sets.
    # Outside the grid only its best score matters. When an outside label
    # wins, this part alone compares it with the full grid.
    gate_gap = torch.where(outside_wins, best - p.amax((-1, -2)), best - outside_best)
    slot = (choice - nroot).clamp_min(0)
    rows = slot // nc
    cols = slot % nc
    x = rows[..., None] == torch.arange(nr, device=p.device)
    y = cols[..., None] == torch.arange(nc, device=p.device)
    same = x[..., :, None] ^ y[..., None, :]
    distant = ~(x[..., :, None] | y[..., None, :])
    near_gap = best - p.masked_fill(~same, 0).amax((-1, -2))
    far_gap = best - p.masked_fill(~distant, 0).amax((-1, -2))

    def safe(one, two, three):
        return (gate_gap > L / one + CUSHION) & (
            outside_wins
            | ((near_gap > L / two + CUSHION) & (far_gap > L / three + CUSHION))
        )

    generic |= safe(2, 1, 1)
    strong |= safe(4, 2, 3)
    contender = reduced.argmax(-1)
    assert torch.isfinite(original).all() and torch.isfinite(reduced).all()
    assert error.max().item() < 1e-12
    assert not (strong & (contender != choice)).any()
    assert not (generic & ~strong).any()
    report = dict(
        original=choice,
        reduced=contender,
        gate=gate_safe,
        control=generic,
        certificate=strong,
        budget=L,
        needed=~gate_safe,
    )
    return report, error, original, reduced


def recurrence(emission, labels):
    """Independent log forward on a whole batch of blank-interleaved references."""
    n, steps, k = emission.shape
    active = np.zeros((n, k * 2 - 1), np.int64)
    active[:, 1::2] = labels
    allowed = active[:, 2:] != active[:, :-2]
    prev = np.full(active.shape, -np.inf)
    prev[:, 0] = 0.0
    which = np.arange(n)[:, None]
    # emission is restricted to the distinct labels of each reference.
    for j in range(steps):
        stay = prev.copy()
        stay[:, 1:] = np.logaddexp(stay[:, 1:], prev[:, :-1])
        stay[:, 2:] = np.logaddexp(
            stay[:, 2:], np.where(allowed, prev[:, :-2], -np.inf)
        )
        prev = stay + emission[which, j, active]
    return -np.logaddexp(prev[:, -1], prev[:, -2]) / log(2)


def bits(scores, truth):
    """No renormalization after restricting to CTC support.

    Repetitions have to refer to the *same* channel. Pad any unused
    columns with the blank. They cannot be reached by an accepting path.
    """
    n, t, _ = scores.shape
    if n != len(truth) or not (truth > 0).all():
        raise ValueError("Nonempty, aligned transcripts required")
    width = truth.shape[1]
    columns = np.zeros((n, width + 1), dtype=np.int64)
    target = np.empty(truth.shape, dtype=np.int64)
    for j, line in enumerate(truth):
        values, index = np.unique(line, return_inverse=True)
        columns[j, 1 : len(values) + 1] = values
        target[j] = 1 + index
    where = torch.as_tensor(columns, device=scores.device)
    supported = (
        scores.gather(2, where[:, None].expand(n, t, width + 1)).cpu().contiguous()
    )
    expected = recurrence(supported.numpy(), target)
    actual = torch.nn.functional.ctc_loss(
        supported.transpose(0, 1).contiguous(),
        torch.from_numpy(target),
        [t] * n,
        [width] * n,
        reduction="none",
    ).numpy() / log(2)
    assert np.isfinite(actual).all()
    drift = np.abs(actual - expected)
    assert drift.max() < 1e-8
    return actual, drift
