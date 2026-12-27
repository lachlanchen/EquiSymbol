"""Score visible alternatives with exactly the same contextual weights.

A directed reader lets a candidate use all shared evidence but prevents
information from a candidate from entering the passage. Full is the
separately fitted unrestricted comparison. The score for each candidate
is the sum of the two existing boundary logits at its beginning mark.
"""

from dataclasses import dataclass
from itertools import accumulate
import numpy as np
import torch


@dataclass(frozen=True)
class Plan:
    # [batch, length, five]. Ink address, local position, type, owner, field.
    rows: np.ndarray
    starts: np.ndarray
    slots: int
    mode: str
    cells: int

    @property
    def work(self):
        return self.rows.shape[0] * self.rows.shape[1]

    def tensors(self, device):
        return (
            torch.from_numpy(x).to(device=device, dtype=torch.long)
            for x in (self.rows, self.starts)
        )


def plan(pages, mode="shared"):
    """Original optical cells are in passage, question, answer order.

    The encoder places the question first. Within a branch j, every
    position and type matches the corresponding private sequence.
    """
    if mode not in ("full", "repeat", "shared") or not pages:
        raise ValueError("Missing a layout or reading condition")
    separate = mode != "shared"
    slots = max(len(ns) - 2 for ns in pages)
    starts = np.full((len(pages), slots, 2), -1, np.int32)
    width = 0
    count = 0
    cells = 0
    for ns in pages:
        if not 4 <= len(ns) <= 8 or not all(0 < int(n) == n for n in ns):
            raise ValueError("Pass a positive length for each printed field")
        common = 3 + sum(ns[:2])
        limbs = [n + 2 for n in ns[2:]]
        if common + sum(limbs) > 512:
            raise ValueError("Combined page exceeds the model limit")
        width = max(width, common + (max(limbs) if separate else sum(limbs)))
        count += len(limbs) if separate else 1
        cells += sum(ns)
    # Padding has an inert address in the shared symbol bank.
    out = np.zeros((count, width, 5), np.int32)
    out[:, :, 0] = -4
    out[:, :, 3] = -1
    at = 0
    base = 0
    for j, ns in enumerate(pages):
        p, q, *values = ns
        first, common = 2 + q, 3 + p + q
        n = len(values) if separate else 1
        prefix = out[at : at + n, :common]
        # Negative indices -3 and -2 refer to the beginning and separator.
        prefix[:, :, 0] = -2
        prefix[:, 0, 0] = -3
        prefix[:, 1 : 1 + q, 0] = np.arange(base + p, base + p + q)
        prefix[:, first : first + p, 0] = np.arange(base, base + p)
        prefix[:, :, 1] = np.arange(common)
        prefix[:, first:, 2] = 1
        prefix[:, :, 3] = 0
        prefix[:, 1 : 1 + q, 4] = 2
        prefix[:, first : first + p, 4] = 1
        radii = list(accumulate(values, initial=p + q))
        start = common
        for k, m in enumerate(values):
            row = at + (k if separate else 0)
            starts[j, k] = row, start
            here = out[row, start : start + m + 2]
            here[0, 0] = -3
            here[1 : m + 1, 0] = np.arange(base + radii[k], base + radii[k + 1])
            here[-1, 0] = -2
            here[:, 1] = np.arange(common, common + m + 2)
            here[:, 3] = k + 1
            here[1 : m + 1, 4] = 3
            if not separate:
                start += m + 2
        base += sum(ns)
        at += n
    return Plan(out, starts, slots, mode, cells)


def permitted(owners, visible, full):
    """Every live query sees common keys, plus its own keys or all keys."""
    on = (owners >= 0) & visible
    if full:
        return on[:, None, None, :]
    q, k = owners[:, :, None], owners[:, None, :]
    return (((k == 0) | (q == k)) & on[:, None, :])[:, None]


def score(reader, vectors, schedule, hide="none"):
    """hide removes positions as keys at every layer, without moving the others."""
    if vectors.ndim != 2 or vectors.shape[0] != schedule.cells:
        raise ValueError("Plan and observed mark counts disagree")
    module = reader.reader
    rows, starts = schedule.tensors(vectors.device)
    address, position, role, owner, field = rows.unbind(-1)
    if hide == "none":
        visible = field >= 0
    elif hide == "passage":
        visible = field != 1
    elif hide == "question":
        visible = field != 2
    elif hide == "both":
        visible = (field != 1) & (field != 2)
    else:
        raise ValueError("Unknown evidence mask")
    mask = permitted(owner, visible, schedule.mode == "full")
    # Marker fields are always visible, so no row has an empty support.
    data = torch.cat((vectors, reader.marker))
    x = data[address].to(module.pos.weight.dtype)
    x = module.initial(x + module.region(role) + module.pos(position))
    for block in module.body:
        x = block(x, mask)
    bi, offset = starts.unbind(-1)
    head = module.ends(x[bi.clamp_min(0), offset.clamp_min(0)])
    return head.float().sum(-1).masked_fill(bi < 0, -torch.inf)
