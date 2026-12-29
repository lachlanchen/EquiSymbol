"""Search several books as one optical collection.

The position part of a posting remains local to a book. The frequencies and
lengths in an inverse document frequency score belong to the collection.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from . import index as ix


@dataclass(frozen=True)
class Directory:
    parts: tuple[ix.Index, ...]

    def __post_init__(self):
        if not self.parts or any(not isinstance(p, ix.Index) for p in self.parts):
            raise ValueError("Supply at least one visual directory")

    @property
    def nbytes(self):
        return sum(x.nbytes for x in self.parts)

    @property
    def ends(self):
        return np.cumsum([len(part.end) for part in self.parts], dtype=np.int64)

    def locate(self, offset):
        """Resolve a zero-based collection position to book and page offsets."""
        ends = self.ends
        if not isinstance(offset, (int, np.integer)) or not 0 <= offset < ends[-1]:
            raise ValueError("Invalid page offset")
        j = int(np.searchsorted(ends, offset, side="right"))
        return j, int(offset) - (int(ends[j - 1]) if j else 0)

    def features(self, marks):
        if not 1 <= len(marks) <= 96:
            raise ValueError("Use one to 96 observed question marks")
        ids, weights = ix.symbols(marks)
        sizes = np.concatenate([x.sizes for x in self.parts]).astype(np.float64)
        den = 1.2 * (0.25 + 0.75 * sizes / (float(sizes.mean()) or 1.0))
        base = np.r_[0, self.ends[:-1]]
        count = len(sizes)
        table = np.zeros((count, len(ix.CHANNELS), 4), np.float64)
        previous = [(np.empty(0, np.int32), np.empty((0, 3)))] * len(base)
        visits = matches = 0
        for row, weight in zip(ids, weights, strict=True):
            values, pages = [], []
            for j, part in enumerate(self.parts):
                loc, hit, cost = part.hits(row, weight)
                visits += cost
                matches += len(loc)
                value = ix.channels(loc, hit, *previous[j])
                previous[j] = loc, value[:, [0, 2, 3]]
                if len(loc):
                    values.append(value)
                    pages.append(base[j] + np.searchsorted(part.end, loc, side="right"))
            if pages:
                table += ix.pool(np.concatenate(values), np.concatenate(pages), den)
        table[:, :, [1, 3]] /= len(marks)
        return np.column_stack((table.reshape(count, -1), np.log1p(sizes))), dict(
            visits=visits, matches=matches, positions=int(sizes.sum()), terms=len(marks)
        )


def ranks(scores):
    """One-based rank in source order. Earlier pages break score ties."""
    order = ix.rank(scores)
    answer = np.empty(len(order), dtype=np.int64)
    answer[order] = np.arange(1, len(answer) + 1)
    return answer


def fused(first, second):
    """Add reciprocal ranks, with a one-place shift, then round once.

    Equal fractions must get equal scores even when the component ranks differ.
    """
    if len(first) != len(second):
        raise ValueError("Different collection sizes")
    a, b = ranks(first) + 1, ranks(second) + 1
    return (a + b) / (a * b)


class Shelf:
    """Stable order of (local name, Volume) items. No text index or target keys."""

    def __init__(self, items):
        items = tuple(items)
        if not items:
            raise ValueError("Supply one or more open books")
        self.names, self.volumes = zip(*items, strict=True)
        if len(set(self.names)) != len(self.names) or not all(
            isinstance(k, str) and k.strip() for k in self.names
        ):
            raise ValueError("Use distinct book names")
        first = self.volumes[0]
        if any(
            (b.stamp, b.pin, b.method) != (first.stamp, first.pin, first.method)
            for b in self.volumes
        ):
            raise ValueError("All books must use the same reader and page score")
        self.directory = Directory(tuple(v.index for v in self.volumes))
        self.stamp = first.stamp

    def search(self, reader, question, *, book=None):
        """Locally normalize a named book, or search the entire collection."""
        from .library import find

        if reader.stamp != self.stamp:
            raise ValueError("Different reader")
        tic = perf_counter()
        query = reader.question(question)
        first = self.volumes[0]
        directory = (
            self.directory
            if book is None
            else self.volumes[self.names.index(book)].index
        )
        scores, order, work = find(
            directory, query.view.marks, first.models, first.method
        )
        return Search(self, book, query.key, scores, order, perf_counter() - tic, work)

    def page(self, name, number):
        """Public PDF page numbers begin with 1."""
        return self.volumes[self.names.index(name)].page(number - 1)


@dataclass(frozen=True)
class Search:
    shelf: Shelf
    book: str | None
    question: str
    scores: np.ndarray
    order: np.ndarray
    seconds: float
    work: dict

    def entry(self, i=0):
        if not 0 <= i < len(self.order):
            raise ValueError("No result at this position")
        offset = int(self.order[i])
        if self.book is None:
            j, p = self.shelf.directory.locate(offset)
        else:
            j, p = self.shelf.names.index(self.book), offset
        return dict(
            book=self.shelf.names[j],
            page=p + 1,
            rank=int(i) + 1,
            rgb=self.shelf.volumes[j].identities[p],
            score=float(self.scores[offset]),
        )

    def page(self, i=0):
        result = self.entry(i)
        return self.shelf.page(result["book"], result["page"])
