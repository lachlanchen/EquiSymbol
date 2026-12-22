"""Train the distinction between two requests about a single picture.

This module never decodes an address as text. A word boundary and the
two different stop events participate in the same tree as painted cells.
"""

from bisect import bisect_left
from dataclasses import dataclass
from functools import lru_cache

import torch
from torch.nn import functional as F

from .surface import CONTENT, STOPS, partner


@dataclass(frozen=True)
class Fork:
    time: int
    depth: int
    x: tuple[int, ...]
    y: tuple[int, ...]

    def index(self, replies):
        return Fork(
            self.time, self.depth, (replies[0][self.time],), (replies[1][self.time],)
        )


class Branches:
    """Two binary searches give the contiguous interval below a painted edge."""

    def __init__(self, keys):
        # Each unsigned 16-bit value is a physical edge class. 65535
        # cannot occur in the index and is a strict upper sentinel.
        self.by_id = dict(keys)
        self.order = sorted(self.by_id, key=self.by_id.__getitem__)
        self.paths = tuple(self.by_id[i] for i in self.order)
        for j, key in enumerate(self.paths):
            if (
                not key
                or len(key) % 2
                or any(key[i : i + 2] == b"\xff\xff" for i in range(0, len(key), 2))
                or (j and key.startswith(self.paths[j - 1]))
            ):
                raise ValueError("Paths must close with a distinct boundary")

    @classmethod
    def compile(cls, index):
        ids = (*range(index.joint.static), *index.stops)
        stream = index.path.astype(">u2").tobytes()
        offsets = tuple(map(int, index.offset)) + (len(index.path),)
        if len(offsets) != len(ids) + 1 or offsets[0] != 0:
            raise ValueError("Damaged address table")
        return cls(
            (i, stream[2 * offsets[k] : 2 * offsets[k + 1]]) for k, i in enumerate(ids)
        )

    @lru_cache(maxsize=1024)
    def interval(self, edge):
        lower = bisect_left(self.paths, edge)
        upper = bisect_left(self.paths, edge + b"\xff\xff")
        return tuple(self.order[lower:upper])

    def pair(self, replies):
        if len(replies) == 1:
            return None
        a, b = replies
        for t, (i, j) in enumerate(zip(a, b)):
            if i != j:
                x, y = self.by_id[i], self.by_id[j]
                for d in range(0, min(len(x), len(y)), 2):
                    if x[d : d + 2] != y[d : d + 2]:
                        u = self.interval(x[: d + 2])
                        v = self.interval(y[: d + 2])
                        if i not in u or j not in v:
                            raise ArithmeticError("Lost the observed edge")
                        return Fork(t, d // 2, u, v)
                raise ArithmeticError("Distinct actions have no visible separation")
        if len(a) != len(b):
            raise ValueError("An end event is missing")
        return None


@lru_cache(maxsize=1)
def branches():
    return Branches.compile(partner())


def validate(replies):
    if not 1 <= len(replies) <= 2:
        raise ValueError("Use one or two responses")
    for ids in replies:
        if (
            not 1 <= len(ids) <= 48
            or ids[-1] not in STOPS
            or any(
                isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < CONTENT
                for i in ids[:-1]
            )
        ):
            raise ValueError("Expected a bounded reference with a single native stop")


def positions(prefix, replies, length):
    """Index hidden states before the corresponding reference actions. Right pad."""
    validate(replies)
    indices = []
    for row, (p, ids) in enumerate(zip(prefix, replies, strict=True)):
        if p < 1 or p + len(ids) - 1 > length:
            raise ValueError("Invalid teacher-forcing interval")
        start = row * length + p - 1
        indices.extend(range(start, start + len(ids)))
    return indices


def select(states, prefix, replies):
    b, n, h = states.shape
    if b != len(replies):
        raise ValueError("One history per response")
    ii = torch.as_tensor(positions(prefix, replies, n), device=states.device)
    return states.reshape(-1, h).index_select(0, ii)


def margin(rows, pair):
    """Log odds using four event sums, independent of row normalisers."""
    if rows.ndim != 2 or len(rows) != 2:
        raise ValueError("Expected two time-aligned predictions")

    def mass(branch):
        col = torch.as_tensor(branch, dtype=torch.long, device=rows.device)
        return rows.index_select(1, col).logsumexp(-1)

    x, y = mass(pair.x), mass(pair.y)
    return (x[0] - y[0]) - (x[1] - y[1])


def score(rows, pair):
    return torch.sigmoid(-margin(rows, pair)).square()


def credit(logits, replies, pair, mode):
    """Loss summed over questions. Legal native actions only.

    The full forward pass contains reserved, unwritable addresses.
    Each CE is averaged over the entire stopped path for one question.
    Both questions share the binary loss at their common history.
    """
    validate(replies)
    if mode not in ("index", "paint", "answer"):
        raise ValueError(mode)
    if logits.ndim != 2 or len(logits) != sum(map(len, replies)):
        raise ValueError("One score per reference action required")
    if logits.dtype in (torch.bfloat16, torch.float16):
        logits = logits.float()
    legal = torch.cat((logits[:, :CONTENT], logits[:, list(STOPS)]), -1)
    labels = [
        i if i < CONTENT else CONTENT + STOPS.index(i) for r in replies for i in r
    ]
    y = torch.as_tensor(labels, device=logits.device)
    costs = F.cross_entropy(legal, y, reduction="none")
    ce = sum(v.mean() for v in costs.split(list(map(len, replies))))
    value = logits.new_zeros(())
    if pair is not None:
        t = pair.time
        if (
            len(replies) != 2
            or replies[0][:t] != replies[1][:t]
            or replies[0][t] not in pair.x
            or replies[1][t] not in pair.y
        ):
            raise ValueError("Request contrast is not at the common history")
        anchor = logits[[t, len(replies[0]) + t]]
        if mode == "index":
            value = score(anchor, pair.index(replies))
        elif mode == "paint":
            value = score(anchor, pair)
    return ce + len(replies) * value, torch.stack((ce, len(replies) * value)).detach()
