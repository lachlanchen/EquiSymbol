"""Share a page across alternatives and let each send one state back per layer.

An answer still sees only its own words and the common page. Intermediate
queries about an erased field cannot leak that field through later blocks
because those positions are removed from the keys in every block.
"""

from dataclasses import dataclass
import numpy as np
import torch


@dataclass(frozen=True)
class Reading:
    scores: torch.Tensor
    states: torch.Tensor
    valid: torch.Tensor


def erase(schedule, rng):
    """Erase one contiguous fifth in *observed* mark positions per page."""
    mask = np.zeros(schedule.rows.shape[:2], dtype=np.bool_)
    for i, fields in enumerate(schedule.rows[:, :, 4]):
        group = np.flatnonzero(fields == 1)
        width = len(group)
        n = (width + 4) // 5
        a = int(rng.integers(width - n + 1))
        mask[i, group[a : a + n]] = True
    return mask


def edges(rows, kind, hide="none", erased=None):
    address, _, _, owner, field = rows.unbind(-1)
    on = owner >= 0
    if hide in ("passage", "question"):
        on = on & (field != (1 if hide == "passage" else 2))
    elif hide != "none":
        raise ValueError("Unrecognized input mask")
    if erased is not None:
        if hide != "none" or erased.shape != on.shape:
            raise ValueError("Unexpected erase mask")
        on = on & ~(
            torch.as_tensor(erased, device=on.device, dtype=torch.bool) & (field == 1)
        )
    if kind == "full":
        return on[:, None, None, :]
    q, k = owner[:, :, None], owner[:, None, :]
    allowed = (k == 0) | (q == k)
    if kind == "open":
        allowed = allowed | (q == 0)
    if kind in ("shared", "open"):
        return (allowed & on[:, None, :])[:, None]
    if kind != "relay":
        raise ValueError("Unrecognized reading mode")
    marker = (owner > 0) & (address == -3)
    counts = ((owner == 0) & on).sum(1).float()
    size = marker.sum(1).float()
    b = (counts / (8 * size)).log()
    feedback = (q == 0) & marker[:, None, :]
    support = (allowed | feedback) & on[:, None, :]
    return torch.where(feedback, b[:, None, None], 0.0).masked_fill(
        ~support, -torch.inf
    )[:, None]


def read(reader, vectors, schedule, kind, *, hide="none", erased=None):
    """Keep a distinct arrival point per visible answer and suppress padding."""
    if (
        vectors.ndim != 2
        or vectors.shape[0] != schedule.cells
        or schedule.mode != ("full" if kind == "full" else "shared")
    ):
        raise ValueError("Mismatch between observed cells and feedback schedule")
    rows, starts = schedule.tensors(vectors.device)
    address, position, role, _, _ = rows.unbind(-1)
    mask = edges(rows, kind, hide, erased)
    module = reader.reader
    x = torch.cat((vectors, reader.marker))[address].to(module.pos.weight.dtype)
    x = module.initial(x + module.region(role) + module.pos(position))
    for block in module.body:
        x = block(x, mask)
    bi, offsets = starts.unbind(-1)
    h = x[bi.clamp_min(0), offsets.clamp_min(0)]
    valid = bi >= 0
    scores = module.ends(h).float().sum(-1).masked_fill(~valid, -torch.inf)
    return Reading(scores, h.float().masked_fill(~valid[:, :, None], 0.0), valid)


def centered(e, valid):
    """Return residuals relative to their valid per-question mean."""
    indicator = valid.unsqueeze(-1)
    live = e.masked_fill(~indicator, 0.0)
    mean = live.sum(1, keepdim=True) / indicator.sum(1, keepdim=True)
    return (live - mean).masked_fill(~indicator, 0.0)


def predictive_loss(student, teacher):
    """Unreduced per-page hidden and logit losses. No target gradient."""
    valid = student.valid
    common = torch.cat((student.states, student.scores.unsqueeze(-1)), dim=-1)
    other = torch.cat((teacher.states, teacher.scores.unsqueeze(-1)), dim=-1).detach()
    # Subtract only after replacing -inf padding. Avoid a NaN even transiently.
    d = centered(common, valid) - centered(other, valid)
    err = d.square().sum(1) / valid.sum(1, keepdim=True)
    return err[:, :-1].mean(-1), err[:, -1]
