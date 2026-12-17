"""Exact one-decision search over the visible sequences of a strip.

Only non-unique prefixes need to be extended. Never use an optical vector
as an identity key. The caller passes original hashable rectangles.
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass
from typing import Hashable, Sequence
import numpy as np


@dataclass(frozen=True, slots=True)
class Choice:
    kind: str  # stop, literal or copy
    start: int  # -1 on stop, palette offset on literal
    width: int
    mass: float
    alternatives: int  # contributors to the selected mass


def repetitions(groups, code):
    """Return packed (group starts, left endpoints, right endpoints).

    By induction every repeated interval of width w+1 is an extension of
    exactly one class of width w. Occurrences may overlap. Store only
    left/right *coordinates*, not copies of the long intervals.
    """
    n = len(code)
    cuts = array("I")
    left = array("H")
    right = array("H")
    # DFS order does not determine how ties are resolved.
    stack = [(1, v) for v in groups if len(v) > 1]
    while stack:
        k, v = stack.pop()
        children = {}
        for i in v:
            if i + k < n:
                children.setdefault(code[i + k], []).append(i)
        for child in children.values():
            if len(child) > 1:
                cuts.append(len(left))
                left.extend(child)
                right.extend(i + k for i in child)
                stack.append((k + 1, child))
    return (
        np.frombuffer(cuts, np.uint32),
        np.frombuffer(left, np.uint16),
        np.frombuffer(right, np.uint16),
    )


class Table:
    """A query-independent occurrence index, reusable through generation."""

    def __init__(self, source: Sequence[Hashable], palette: Sequence[Hashable], *, group=True):
        n = len(source)
        if not 1 <= n <= 4096 or len(set(palette)) != len(palette):
            raise ValueError("Expected 1–4096 source marks and a distinct physical palette")
        columns = {}
        starts = []
        labels = []
        first = []
        for i, c in enumerate(source):
            if c not in columns:
                first.append(i)
                columns[c] = len(columns)
                starts.append([])
            k = columns[c]
            starts[k].append(i)
            labels.append(k)
        self.n = n
        self.palette = len(palette)
        self.index = repetitions(starts, labels) if group else None
        for j, c in enumerate(palette):
            if c not in columns:
                first.append(n + j)
                columns[c] = len(columns)
            labels.append(columns[c])
        self.labels = np.asarray(labels, dtype=np.intp)
        self.first = np.asarray(first, dtype=np.intp)
        self.multiplicity = np.bincount(self.labels)

    def _best_long(self, a, b, combine):
        # Earliest end, then greatest start factor, then earliest start.
        pref = np.maximum.accumulate(a[:-1])
        j = 1 + int(np.argmax(pref * b[1:]))
        i = int(np.argmax(a[:j]))
        best = a[i] * b[j]
        if combine:
            cuts, left, right = self.index
            if len(cuts):
                # Sums include the raw winner itself if it is repeated.
                masses = np.add.reduceat(a[left] * b[right], cuts)
                peak = masses.max()
                if peak >= best:
                    tied = np.flatnonzero(masses == peak)

                    def rank(s):
                        t = cuts[s]
                        return (int(right[t]), -a[left[t]], int(left[t]))

                    k = min(tied, key=rank)
                    # Resolve repeated ties at their first source occurrence.
                    if peak > best or rank(k) <= (j, -a[i], i):
                        t = cuts[k]
                        end = cuts[k + 1] if k + 1 < len(cuts) else len(left)
                        return int(left[t]), int(right[t]), peak, int(end - t)
        return i, j, best, 1

    def choose(self, gate, pointer, *, combine=True):
        """Rows of pointer are singleton, left, right. Endpoints inclusive."""
        if self.index is None and combine:
            raise ValueError("Grouping requires an occurrence index")
        n = self.n
        g = np.asarray(gate, dtype=np.float64)
        z = np.asarray(pointer, dtype=np.float64)
        if g.shape != (3 + self.palette,) or z.shape != (3, n):
            raise ValueError("Wrong number of scores")
        if not (np.max(np.abs(g)) <= 12 and np.max(np.abs(z)) <= 12):
            raise ValueError("Expected bounded logits")
        den = np.exp(g)
        if n == 1:
            den[2] = 0.0
        den /= den.sum()
        point, a, b = np.exp(z)
        short = np.concatenate((point * (den[1] / point.sum()), den[3:]))
        if combine:
            m = np.bincount(self.labels, short)
            k = int(np.argmax(m))
            slot = int(self.first[k])
            num = int(self.multiplicity[k])
            score = m[k]
        else:
            slot = int(np.argmax(short))
            num = 1
            score = short[slot]
        if score <= den[0]:
            take = Choice("stop", -1, 0, float(den[0]), 1)
        else:
            literal = slot >= n
            take = Choice(
                "literal" if literal else "copy", slot - n if literal else slot, 1, float(score), num
            )
        if n > 1:
            r = np.cumsum(b[:0:-1])[::-1]
            norm = np.sum(a[:-1] * r)
            i, j, mass, num = self._best_long(a, b, combine)
            p = den[2] * (mass / norm)
            if p > take.mass:
                return Choice("copy", i, j - i + 1, float(p), num)
        return take
