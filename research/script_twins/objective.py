"""Retain full glyph identity when packing CTC paths into a small target alphabet."""

import numpy as np
import torch
from equisymbol import visual_grid as g
from research.paired_type.loss import Transcript


def encode(y, device, split):
    if y.ndim != 2 or not len(y) or y.dtype.kind not in "iu" or len(split) != g.N:
        raise ValueError("Invalid transcript or address set")
    rows, width = y.shape
    length = y[:, 0].astype("i4")
    active = np.arange(width - 1)[None, :] < length[:, None]
    if (
        min(length) < 1
        or max(length) >= width
        or y.max() >= g.EXT + 2 * g.N
        or y.min() < 0
        or not np.array_equal(y[:, 1:] != 0, active)
    ):
        raise ValueError("Invalid label or length")
    tokens = y.astype("i4")
    tokens[:, 0] = 0
    borrowed = tokens[tokens >= g.SIZE] - g.SIZE
    if len(borrowed) and not np.asarray(split, dtype=bool)[borrowed].all():
        raise ValueError("Form is outside this alphabet")
    # Keep one CTC column for each distinct full label, including variants.
    where = np.argmax(tokens[:, 1:, None] == tokens[:, None, :], axis=2).astype("i4")
    tokens[:, 1:][where != np.arange(1, width)[None, :]] = -1
    used = np.flatnonzero((tokens >= g.EXT).any(-1))
    return Transcript(
        torch.as_tensor(tokens, dtype=torch.long, device=device),
        torch.from_numpy(where[active]),
        torch.as_tensor(used, dtype=torch.long, device=device),
        torch.from_numpy(length),
        torch.from_numpy(y[:, 1:][active].astype("i4")),
    )
