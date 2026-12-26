"""Look up anonymous runs in a book with one sorted offset per mark.

Each position is keyed by the next eight symbols. A shorter prefix defines a
contiguous interval of that order. Zero separates pages and is never a mark.
Deduplication is by page and keeps the earliest occurrence, regardless of the
order of the following symbols. The reader need not split a language into words.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from numbers import Integral

import numpy as np

from . import glyph_concordance as g


class Runs:
    """A bounded suffix array of a volume. All identifiers are opaque."""

    __slots__ = ("dictionary", "text", "starts", "offsets", "size")

    def __init__(self, pages):
        vocab = {}
        flat = []
        starts = []
        for line in pages:
            starts.append(len(flat))
            for value in line:
                if not isinstance(value, bytes) or len(value) != 32:
                    raise ValueError("Each visible mark needs one 32-byte address")
                flat.append(vocab.setdefault(value, len(vocab) + 1))
            flat.append(0)
        if not starts:
            raise ValueError("An empty volume has no page")
        if len(flat) + g.ORDER >= 2**32:
            raise ValueError("The book is too long for 32-bit positions")

        # Variable width across books only. Big-endian encoding keeps byte
        # order equal to integer order, even after adding a new byte.
        self.dictionary = vocab
        self.size = 1 if len(vocab) < 256 else 2 if len(vocab) < 65536 else 4
        values = np.asarray(flat + [0] * (g.ORDER - 1), dtype=f"u{self.size}")
        self.starts = np.asarray(starts, dtype="u4")
        self.text = values.astype(f">u{self.size}", copy=False).tobytes()
        keys = tuple(values[j : j + len(flat)] for j in reversed(range(g.ORDER)))
        order = np.lexsort(keys)
        # All zero-leading positions precede the actual marks.
        self.offsets = order[len(starts) :].astype("u4")
        self.starts.setflags(write=False)
        self.offsets.setflags(write=False)

    @property
    def encoded_bytes(self):
        """Bytes in the position arrays plus a vector of hashes in ID order."""
        return (
            32 * len(self.dictionary)
            + len(self.text)
            + self.starts.nbytes
            + self.offsets.nbytes
        )

    def interval(self, key):
        if not 1 <= len(key) <= g.ORDER:
            raise ValueError("A run must contain 1 to 8 marks")
        try:
            prefix = b"".join(
                self.dictionary[v].to_bytes(self.size, "big") for v in key
            )
        except KeyError:
            return 0, 0

        def read(offset):
            j = int(offset) * self.size
            return self.text[j : j + len(prefix)]

        left = bisect_left(self.offsets, prefix, key=read)
        right = bisect_right(self.offsets, prefix, lo=left, key=read)
        return left, right

    def first(self, key):
        lo, hi = self.interval(key)
        if hi <= lo:
            return None
        pos = self.offsets[lo:hi]
        # One winner per page. The suffix order can put a later occurrence first.
        if hi == lo + 1:
            page = int(self.starts.searchsorted(pos[0], side="right")) - 1
            return np.array([page]), np.array([int(pos[0]) - int(self.starts[page])])
        pages = self.starts.searchsorted(pos, side="right") - 1
        if np.all(pages == pages[0]):
            i = int(pages[0])
            return pages[:1].copy(), np.array([int(pos.min()) - int(self.starts[i])])
        earliest = np.full(len(self.starts), len(self.text) + 1, dtype=np.int64)
        np.minimum.at(earliest, pages, pos)
        rows = np.flatnonzero(earliest <= len(self.text))
        return rows, earliest[rows] - self.starts[rows]


class Compact:
    """Use a rolling score matrix and only reconstruct the selected path."""

    def __init__(self, documents):
        self.posts = Runs(documents)
        self.n = len(self.posts.starts)
        self.edit_bound = g.SATURATION * g.price(self.n, 1)
        self.weight = (0,) + tuple(g.price(self.n, d) for d in range(1, self.n + 1))

    @classmethod
    def from_pages(cls, pages):
        return cls(g.shapes(p) for p in pages)

    def search(self, question, visual):
        return self.select(g.shapes(question), visual)

    def select(self, symbols, visual, *, width=g.ORDER, bonus=True):
        q, v = tuple(symbols), tuple(visual)
        if (
            len(v) != self.n
            or any(not isinstance(x, Integral) or isinstance(x, bool) for x in v)
            or not isinstance(width, int)
            or isinstance(width, bool)
            or not 1 <= width <= g.ORDER
        ):
            raise ValueError("Expected integer page scores and a supported run length")
        if self.edit_bound * (len(q) + 1) >= 2**63:
            raise OverflowError("Too many marks to score without overflow")

        # A new row needs only the previous width rows. Keep skip on a tie.
        h = width + 1
        bank = np.zeros((h, self.n), dtype=np.int64)
        if bonus:
            bank[0] = g.strength(v)
        for j in range(1, len(q) + 1):
            current = bank[j % h]
            current[:] = bank[(j - 1) % h]
            for k in range(1, min(j, width) + 1):
                found = self.posts.first(q[j - k : j])
                if found is None:
                    continue
                ids, _ = found
                w = min(k, g.SATURATION) * self.weight[len(ids)]
                if w:
                    current[ids] = np.maximum(current[ids], bank[(j - k) % h, ids] + w)
        scores = tuple(map(int, bank[len(q) % h]))
        page = max(range(self.n), key=lambda i: (scores[i], v[i] if bonus else 0))

        # Recover a witness on one page with unbounded integers. No backpointer
        # table of size number of pages times length of question is required.
        d = [g.strength(v)[page] if bonus else 0]
        prev = [None]
        for j in range(1, len(q) + 1):
            best, edge = d[-1], None
            for k in range(1, min(j, width) + 1):
                found = self.posts.first(q[j - k : j])
                if found is None:
                    continue
                ids, starts = found
                i = int(ids.searchsorted(page))
                if i == len(ids) or ids[i] != page:
                    continue
                w = min(k, g.SATURATION) * self.weight[len(ids)]
                if d[j - k] + w > best:
                    best = d[j - k] + w
                    edge = (j - k, j, int(starts[i]), len(ids), w)
            d.append(best)
            prev.append(edge)
        if d[-1] != scores[page]:
            raise ArithmeticError("Selected witness does not match the score")
        path, j = [], len(q)
        while j:
            if prev[j] is None:
                j -= 1
            else:
                path.append(prev[j])
                j = prev[j][0]
        runner = max(
            (s for i, s in enumerate(scores) if i != page), default=scores[page]
        )
        margin = scores[page] - runner
        return g.Choice(
            scores,
            page,
            tuple(reversed(path)),
            margin,
            self.n == 1 or margin > 2 * self.edit_bound,
        )
