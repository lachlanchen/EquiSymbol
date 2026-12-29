"""Compare page scores, or look up a page, without parsing the document's text.

The optical directory is sufficient for three routes. Optional page vectors
must have exactly the identities and order of that directory. The typed route
is available only when the caller actually supplied the text.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from . import embedding, paths, postings, shelf

NATIVE = ("full", "bigram", "chain")
DENSE = ("picture", "typed")
JOINT = ("joint_picture", "joint_typed")
METHODS = NATIVE + DENSE + JOINT


def _unit(z, shape):
    if (
        not isinstance(z, np.ndarray)
        or z.dtype != np.float32
        or z.shape != shape
        or not np.isfinite(z).all()
        or (np.abs(np.linalg.norm(z, axis=-1) - 1) > 2e-5).any()
    ):
        raise ValueError("Different or invalid page encoder output")


@dataclass(frozen=True)
class Frames:
    """Public interface for an optional external image retriever. No prompts or answers."""

    identities: tuple[str, ...]
    vectors: np.ndarray

    def __post_init__(self):
        n = len(self.identities)
        if not n or any(
            not isinstance(x, str) or len(x) != 64 for x in self.identities
        ):
            raise ValueError("Supply the rendering identity of every page")
        _unit(self.vectors, (n, embedding.WIDTH))
        self.vectors.setflags(write=False)

    def check(self, sources):
        if tuple(sources) != self.identities:
            raise ValueError("Page vector order or pixels changed")

    def scores(self, vec, span=slice(None)):
        _unit(vec, (embedding.WIDTH,))
        # Accumulate the float32 vectors in the same precision as the
        # shelf experiment. Never break a tie by adding an offset.
        return self.vectors[span].astype(np.float64) @ vec.astype(np.float64)


def fuse(s):
    """Add only those combinations whose two components are present."""
    out = dict(s)
    if "chain" in out:
        for k in DENSE:
            if k in out:
                out["joint_" + k] = paths.reciprocal(out["chain"], out[k])
    return out


def ranking(scores):
    rank = paths.order(scores)
    lead = scores[rank[0]]
    return rank, int((scores == lead).sum()), bool(np.isfinite(lead))


class Finder:
    """One prepared volume or collection. Search any contiguous volume by name."""

    def __init__(self, books, *, frames=None, encoder=None):
        if not isinstance(books, shelf.Shelf):
            raise TypeError("Supply an open shelf of books")
        self.books = books
        self.frames = frames
        self.encoder = encoder
        if frames is not None:
            frames.check(k for b in books.volumes for k in b.identities)
        self._chain = None

    def range(self, book):
        if book is None:
            return None, slice(None), self.books.directory
        i = self.books.names.index(book)
        ends = self.books.directory.ends
        return (
            i,
            slice(0 if not i else int(ends[i - 1]), int(ends[i])),
            self.books.volumes[i].index,
        )

    def optical(self, marks, *, book=None, methods=NATIVE):
        i, _, directory = self.range(book)
        taken = {}
        out = {}
        if set(methods).intersection(("full", "bigram")):
            start = perf_counter()
            f, clock = postings.features(directory, marks)
            if "full" in methods:
                model = self.books.volumes[0].models.get("full")
                if model is None:
                    raise ValueError("Missing learned page ranker")
                out["full"] = model.scores(f)
            if "bigram" in methods:
                out["bigram"] = f[:, 0] + f[:, 4]
            taken["learned"] = dict(**clock, seconds=perf_counter() - start)
        if "chain" in methods:
            if self._chain is None:
                tick = perf_counter()
                self._chain = paths.OpticalPaths(self.books.directory)
                taken["prepare_s"] = perf_counter() - tick
            laws, clock = self._chain.score(marks, i)
            taken["chain"] = clock
            out["chain"] = laws["chain"]
        if not out or set(out) != set(methods):
            raise ValueError("Choose among the available optical routes")
        return out, taken

    def search(self, reader, question, *, method, book=None):
        """Use a single route. Return the tied order explicitly for human review."""
        if method not in METHODS or reader.stamp != self.books.stamp:
            raise ValueError("Wrong reader or search method")
        start = perf_counter()
        query = reader.question(question)
        scores, costs = {}, {}
        if method in NATIVE or method in JOINT:
            mode = "chain" if method in JOINT else method
            scores, costs = self.optical(query.view.marks, book=book, methods=(mode,))
        if method in DENSE + JOINT:
            if self.frames is None or self.encoder is None:
                raise ValueError("Open the optional page encoder and directory")
            k = method.removeprefix("joint_")
            if k == "typed" and not isinstance(question, str):
                raise ValueError("A typed query requires the original text")
            _, span, _ = self.range(book)
            vector, costs["external"] = self.encoder.encode(
                query.picture if k == "picture" else question, query=True
            )
            scores[k] = self.frames.scores(vector, span)
        result = fuse(scores)[method]
        rank, ties, supported = ranking(result)
        costs.update(
            method=method,
            ties=ties,
            supported=supported,
            matches=costs.get("chain", costs.get("learned", {})).get("matches", 0),
        )
        if not supported:
            raise ValueError("No visible match. Try a longer question or open a page.")
        return shelf.Search(
            self.books, book, query.key, result, rank, perf_counter() - start, costs
        )
