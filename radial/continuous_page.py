"""Pure visual interval selection from one glyph through a multi-window document.

Question and text sides only meet after stripping any text sidecar. A detached
text projection can be joined to the original picture addresses afterwards.
"""

from dataclasses import dataclass
from itertools import chain

import numpy as np

from . import stream_scroll as roll, stream_glance_cpu as local
from .stream_folio import Folio, Glyph
from .paired_ink import Paper


@dataclass(frozen=True)
class Selection:
    visual: Folio
    packet: bytes
    left: int
    score: float

    @property
    def right(self):
        return self.left + len(self.visual)


def transport(cells, winner):
    raw = winner.address.pack()
    received, flips = roll.Address.receive(raw)
    if any(flips) or received != winner.address:
        raise ArithmeticError("Internal protected address mismatch")
    return Selection(received.cells(cells), raw, received.left, winner.score)


def identity(question, source):
    if not isinstance(question, Folio):
        raise ValueError("Expected a visual question")
    cells = source.cells if isinstance(source, Folio) else source
    if not isinstance(cells, tuple):
        raise ValueError("Use an immutable tuple of visual cells")
    coordinates = roll.windows(len(question), len(cells))
    return cells, coordinates


class Reader:
    def __init__(self, eye):
        self.eye = eye

    @classmethod
    def load(cls, version="together", *, path=None):
        return cls(Paper(version=version, path=path))

    def _picture_table(self, q, cells, erased):
        # New table for each request, including calls on the same source.
        index = {}
        unique = []
        source = iter(cells) if erased else chain(q.cells, cells)
        ids = np.empty(len(q) + len(cells), dtype=np.int32)
        if erased:
            ids[: len(q)] = -1
        for i, g in enumerate(source, len(q) if erased else 0):
            if not isinstance(g, Glyph):
                raise ValueError("Expected original glyphs")
            identity = local.key(g)
            k = index.get(identity)
            if k is None:
                k = len(index)
                index[identity] = k
                unique.append(g)
            ids[i] = k
        # Group by raster, not transcription, file, position or picture dimensions alone.
        k = len(unique)
        bank = np.empty((k + int(erased), 256), np.uint8)
        for i in range(0, k, local.MAX):
            letters = unique[i : i + local.MAX]
            bank[i : i + len(letters)] = local.planes(self.eye.library, letters)
        if erased:
            bank[k] = 0
            ids[: len(q)] = k  # distinct from a white glyph on the page
        return bank, ids

    def _bands(self, q, cells, coords, erased, record):
        n = len(q)
        bank, indices = self._picture_table(q, cells, erased)
        for a, b in coords:
            part = np.concatenate((indices[:n], indices[n + a : n + b]))
            # Give the numerical kernel only the used rasters. Local row order
            # has no semantic force, equality depends on the full source RGBA.
            pool, ids = np.unique(part, return_inverse=True)
            ids = ids.astype(np.int32, copy=False)
            side = local.layout(ids, n)
            if erased and np.any(side[:, 8:]):
                raise ArithmeticError("Erased question still matches an actual glyph")
            value = local.Observation(local.LEVELS[bank[pool]], ids, n, side)
            scores = self.eye.logits(value)
            if record is not None:
                scores.setflags(write=False)
                record(a, b, scores)
            yield scores

    def predict(self, question, source, arms=("aligned",), *, erased=False, record=None):
        cells, coords = identity(question, source)
        arms = tuple(arms)
        if not arms or len(set(arms)) != len(arms) or set(arms) - set(roll.WINDOWS):
            raise ValueError("Invalid window comparison")
        if arms == ("prefix",):
            coords = coords[:1]
            cells = cells[: coords[0][1]]
        bands = self._bands(question, cells, coords, erased, record)
        # One-window choices are the same for all five policies. Taking
        # the maximum directly also keeps the native single-view ordering.
        if len(coords) == 1 and arms in (("aligned",), ("prefix",)):
            band = next(bands)
            count = roll.legal(len(cells))
            chosen = {arms[0]: roll.best(band)}
            diag = roll.Diagnostics(1, count, count, 0, 0.0, 0.0)
        else:
            chosen, diag = roll.combine(len(question), len(cells), bands, arms)
        return {k: transport(cells, v) for k, v in chosen.items()}, diag

    def select(self, question, source, mode="aligned"):
        return self.predict(question, source, (mode,))[0][mode]

    def short(self, question, passage):
        """Use the native short format to compare like-for-like wires at up to 960 cells."""
        return self.eye.select(question, passage)
