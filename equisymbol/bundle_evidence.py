"""Input to a multi-document visual reader.

An integer here names a particular width, height and RGBA array within
one book. It does not name a character, an optical guess or an embedding.
Articles may retain a second, unmodified tape for output and inspection.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from radial.stream_folio import Folio, Glyph

from .visual_cache import identity
from .evidence_runs import MAX_BUNDLE, LIMIT


class Pictures:
    """Share equal shapes and retain new ones, irrespective of spelling."""

    def __init__(self, separator, *, alphabet=None):
        self.cells = [None]
        self._ids = {}
        self.white = []
        if alphabet is not None:
            for i, glyph in enumerate(alphabet, 1):
                if self.add(glyph) != i:
                    raise ValueError("Merge exact picture aliases before using a prepared book")
        self.space = self.add(separator)
        if self.space not in self.white:
            raise ValueError("The article separator must be opaque white")

    def add(self, g):
        key = identity(g)
        current = self._ids.get(key)
        if current is not None:
            return current
        i = len(self.cells)
        if i >= 65536:
            raise ValueError("Too many different symbols in one bundle")
        if g.rgba == b"\xff" * len(g.rgba):
            self.white.append(i)
        self._ids[key] = i
        self.cells.append(g.anonymous())
        return i

    def encode(self, glyphs):
        return np.fromiter((self.add(g) for g in glyphs), dtype=np.uint16)

    @classmethod
    def from_gray(cls, pixels, space):
        """Restore an anonymous digital image book with one-based local addresses."""
        if (
            pixels.dtype != np.uint8
            or pixels.ndim != 3
            or pixels.shape[1:] != (32, 32)
            or not 1 <= space <= len(pixels)
            or len(pixels) >= 65536
        ):
            raise ValueError("Supply anonymous 32 pixel glyphs and a valid blank")

        def render(bitmap):
            a = np.full((32, 32, 4), 255, dtype=np.uint8)
            a[:, :, :3] = bitmap[:, :, None]
            return Glyph(32, 32, a.tobytes())

        return cls(render(pixels[space - 1]), alphabet=map(render, pixels))


@dataclass(frozen=True)
class Article:
    title: np.ndarray
    body: np.ndarray
    original: tuple[Glyph, ...] | None = None
    boxes: tuple[tuple[int, ...] | None, ...] | None = None
    failure: str | None = None

    @property
    def gap(self):
        return int(bool(len(self.title) and len(self.body)))

    def joined(self, blank):
        if not self.gap:
            return self.title if len(self.title) else self.body
        return np.concatenate((self.title, np.array([blank], dtype=np.uint16), self.body))

    def extract(self, book, begin, end):
        """Return both views and half-open rectangles in the original page."""
        keys = self.joined(book.space)
        if not 0 <= begin < end <= len(keys):
            raise ValueError("Answer outside the selected article")
        working = Folio(tuple(book.cells[i] for i in keys[begin:end])).strip_labels()
        if self.original is None:
            return working, working, ()
        observed = []
        coords = []
        for j in range(begin, end):
            if self.gap and j == len(self.title):
                observed.append(book.cells[book.space])
                coords.append(None)
            else:
                i = j - self.gap if j > len(self.title) else j
                observed.append(self.original[i].anonymous())
                coords.append(None if self.boxes is None else self.boxes[i])
        return working, Folio(tuple(observed)), tuple(coords)

    @classmethod
    def fields(cls, layer, book, title, text):
        """Receive typed text, token pieces, glyphs or an already prepared Scene."""
        t = layer.prepare(title)
        b = layer.prepare(text)
        return cls(
            book.encode(t.working.cells),
            book.encode(b.working.cells),
            tuple(t.original.cells) + tuple(b.original.cells),
        )

    @classmethod
    def photograph(cls, layer, book, raw):
        """Detect the title on the first visible line. Never consult the underlying text."""
        try:
            view = layer.observe(raw)
        except ValueError as problem:
            return cls(np.empty(0, np.uint16), np.empty(0, np.uint16), failure=str(problem))
        coords = []
        first = None
        count = 0
        for part in view.original.doc.index:
            if first is None:
                first = part["line"]
            if part["line"] == first:
                count += len(part["boxes"])
            coords.extend(tuple(map(int, b)) for b in part["boxes"])
        g = book.encode(view.working.cells)
        if not 0 < count <= len(g) or len(g) != len(coords) or len(g) != len(view.original.cells):
            raise ArithmeticError("Inconsistent optical addresses")
        return cls(g[:count], g[count:], tuple(view.original.cells), tuple(coords))


@dataclass(frozen=True)
class Bundle:
    pictures: Pictures
    question: np.ndarray
    articles: tuple[Article, ...]

    def __post_init__(self):
        if not 2 <= len(self.articles) <= LIMIT:
            raise ValueError("A bundle contains two to sixteen documents")
        n = 0
        for field in (self.question, *(x for a in self.articles for x in (a.title, a.body))):
            if (
                not isinstance(field, np.ndarray)
                or field.ndim != 1
                or field.dtype != np.uint16
                or (len(field) and (field.min() == 0 or field.max() >= len(self.pictures.cells)))
            ):
                raise ValueError("Unknown local visual address")
            n += len(field)
        if n > MAX_BUNDLE:
            raise ValueError("Too many positions in the book")
        for a in self.articles:
            size = len(a.title) + len(a.body)
            if (a.original is not None and len(a.original) != size) or (
                a.boxes is not None and (a.original is None or len(a.boxes) != size)
            ):
                raise ValueError("Original and visual fields differ in length")

    @classmethod
    def prepare(cls, layer, question, articles):
        """Each source is an uncut image or a (heading, body) pair."""
        if not 2 <= len(articles) <= LIMIT:
            raise ValueError("Provide two through sixteen sources")
        book = Pictures(layer.stream(" ").cells[0])
        q = book.encode(layer.prepare(question).working.cells)
        pages = tuple(
            Article.fields(layer, book, *a)
            if isinstance(a, tuple)
            else Article.photograph(layer, book, a)
            for a in articles
        )
        return cls(book, q, pages)

    def route(self, selector, erased=False):
        q = self.question[:0] if erased else self.question
        return selector.labels(q, [(p.title, p.body) for p in self.articles], self.pictures.white)

    def join(self, chosen):
        """Each document owns a disjoint interval. No answer may cross the intervening white."""
        spans = []
        fields = []
        total = 0
        if not chosen or tuple(sorted(set(chosen))) != tuple(chosen):
            raise ValueError("Require distinct articles in source order")
        for i in chosen:
            if not 0 <= i < len(self.articles):
                raise ValueError("Unknown article")
            word = self.articles[i].joined(self.pictures.space)
            if not len(word):
                continue
            if fields:
                fields.append(np.asarray([self.pictures.space], dtype=np.uint16))
                total += 1
            fields.append(word)
            spans.append((total, total + len(word), i))
            total += len(word)
        return (np.concatenate(fields) if fields else np.empty(0, np.uint16)), tuple(spans)
