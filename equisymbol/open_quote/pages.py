"""Request-local glyph addresses. The visual observation is the reading plane of EQR.

Only the equality pattern of the unknown shapes reaches the numerical model.
Store the two original fields to recover the exact quoted occurrence afterwards.
"""

from collections import ChainMap
from copy import copy
from dataclasses import dataclass

from equisymbol.answer_runs.tape import Tape, BARRIER
from equisymbol.ink_translation.addresses import pixels
from equisymbol.paired_stream import PairedStrip

CAP = 128


def same(left, right):
    return (left.width, left.height, left.rgba) == (
        right.width,
        right.height,
        right.rgba,
    )


def bind(boundary, sequence):
    """Map reserved input rows past the local output block."""
    return tuple(v if v < boundary else v + CAP for v in sequence)


def split(tape, cells):
    """Preserve compression within ordinary runs, marking every local singleton."""
    first = len(tape.ink.names)
    out = []
    p = 0
    for i, v in enumerate(cells):
        if v < first:
            continue
        if v >= first + CAP:
            raise ValueError("Local glyph outside register")
        if i > p:
            out.extend(tape.compress(cells[p:i]))
        out.append(tape.abc.count + v - first)
        p = i + 1
    if p < len(cells):
        out.extend(tape.compress(cells[p:]))
    if not out:
        raise ValueError("Empty field")
    return tuple(out)


@dataclass(frozen=True)
class Pattern:
    page: tuple
    question: tuple
    codes: dict
    overflow: int

    @classmethod
    def allocate(cls, page, question, first, unknown):
        """For training, hide selected known marks in *both* fields."""
        blocked = set(unknown)
        if any(k < 2 or k >= first for k in blocked):
            raise ValueError("Expected ordinary addresses")
        index = {}

        def ids(xs):
            for k in xs:
                if k not in blocked:
                    yield k
                else:
                    v = index.setdefault(k, len(index))
                    yield first + v if v < CAP else BARRIER

        left, right = tuple(ids(page)), tuple(ids(question))
        if len(index) != len(blocked):
            raise ValueError("Hidden letter not in fields")
        return cls(
            left,
            right,
            {k: first + i for k, i in index.items() if i < CAP},
            max(0, len(index) - CAP),
        )


def register(base, page, question):
    cells = []
    lookup = {}
    over = set()

    def observe(raw):
        addresses = []
        for g in PairedStrip.loads(raw).reading.cells:
            key = pixels(g)
            k = base.ink.inverse.get(key)
            if k is not None:
                other = base.ink.mark(k)
            else:
                if key not in lookup and len(cells) == CAP:
                    over.add(key)
                    addresses.append(BARRIER)
                    continue
                if key not in lookup:
                    lookup[key] = len(cells)
                    cells.append(g)
                other = cells[lookup[key]]
                k = len(base.ink.names) + lookup[key]
            if not same(other, g):
                raise ValueError("Two different images at one glyph address")
            addresses.append(k)
        return tuple(addresses)

    p, q = observe(page), observe(question)
    return tuple(cells), p, q, len(over)


class Book:
    """Reuse the fixed paths, their inverse and width table across all requests."""

    def __init__(self, base):
        self.base = base
        self.first = len(base.ink.names)
        self.offset = base.abc.count
        table = self.abc = copy(base.abc)
        extra = tuple((self.first + i,) for i in range(CAP))
        table.paths = base.abc.paths + extra
        table.indices = ChainMap(
            {x: self.offset + i for i, x in enumerate(extra)}, base.abc.indices
        )
        table.count = len(table.paths)
        table.width = base.abc.width + CAP
        table.prefix = bind(self.offset, table.prefix)
        table.suffix = bind(self.offset, table.suffix)
        # The local rows have no source tokens or lexical decoder.
        table.seeds = (
            base.abc.seeds[: self.offset] + ((),) * CAP + base.abc.seeds[self.offset :]
        )
        self.prefix = bind(self.offset, base.prefix)
        self.boundary = bind(self.offset, base.boundary)

    def line(self, page, question):
        return (
            self.prefix
            + split(self.base, page)
            + self.boundary
            + split(self.base, question)
            + self.abc.suffix
        )

    def open(self, source, query):
        raw, p, q, over = register(self.base, source, query)
        branch = Local(self, raw, over)
        if branch.observed(source) != p or branch.observed(query) != q:
            raise ValueError("Inconsistent visual register")
        return branch


class Local(Tape):
    """A temporary, reversible expansion without spelling or byte fallback for new images."""

    def __init__(self, book, physical, over):
        self.book = book
        self.abc = book.abc
        self.physical = physical
        self.overflow = over
        self.prefix = book.prefix
        self.boundary = book.boundary
        source = book.base.ink
        self.ink = copy(source)
        # The object-replacement character appears in optional text display only.
        self.ink.names = list(source.names) + ["\ufffc"] * len(physical)
        self.ink.picture = list(source.picture) + list(physical)
        self.ink.inverse = ChainMap(
            {pixels(g): book.first + i for i, g in enumerate(physical)}, source.inverse
        )

    def compress(self, marks):
        if any(x >= len(self.ink.names) for x in marks):
            raise ValueError("A shape is not registered here")
        return split(self.book.base, marks)
