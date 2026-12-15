"""A listwise sentence reader on equality of original visual marks."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import numpy as np

from .overlap import Index, key
from .evidence import regions
from .quotation import quote
from .language import Tape
from ..stream_folio import LIMIT

WIDTHS = (1, 2, 3, 4, 6, 8, 12, 16)
LOCATION = ("first", "last", "ordinal", "reciprocal", "log_width", "relative_width")
CHANNELS = ("q", "p", "rarity", "unique", "early", "late", "front", "end")
METHODS = {"ordered": len(WIDTHS), "single": 1, "layout": 0}
MAX_Q = 576


def columns(mode):
    if mode not in METHODS:
        raise ValueError("Use ordered, single or layout")
    return LOCATION + tuple(f"{k}:{name}" for k in WIDTHS[: METHODS[mode]] for name in CHANNELS)


def layout(lengths):
    n = len(lengths)
    slot = np.arange(n, dtype=np.float64)
    return np.stack(
        [
            slot == 0,
            slot == n - 1,
            slot / max(1, n - 1),
            1 / (1 + slot),
            np.log(lengths),
            lengths / lengths.mean(),
        ],
        axis=1,
    )


def observed(query, fields):
    """Fields have no page separators. A matching run can never cross a boundary.

    Query and fields use temporary equality keys regenerated from this source.
    """
    n = len(fields)
    m = len(query)
    widths = np.asarray([len(x) for x in fields], np.int64)
    if n == 0 or not (1 <= m <= MAX_Q) or widths.min() <= 0 or widths.sum() > LIMIT:
        raise ValueError("Use one to 576 question cells and a folio of nonempty regions")
    seen = Index(query)
    qmat = np.empty((n, m), np.int32)
    pmat = np.empty(widths.sum(), np.int32)
    offsets = np.cumsum(widths) - widths
    for i, part in enumerate(fields):
        a, b = seen.runs(part)
        qmat[i] = a
        start = offsets[i]
        pmat[start : start + widths[i]] = b
    return qmat, pmat, widths


def details(qmat, pmat, widths):
    n, m = qmat.shape
    starts = np.cumsum(widths) - widths
    stats = np.zeros((n, len(WIDTHS), len(CHANNELS)), np.float64)
    for i, w in enumerate(WIDTHS):
        qwidth = m - w + 1
        if qwidth <= 0:
            break
        vals = stats[:, i]
        hit = qmat[:, :qwidth] >= w
        count = hit.sum(axis=0)
        vals[:, 0] = hit.mean(axis=1)
        vals[:, 1] = np.add.reduceat((pmat >= w).astype(np.int32), starts) / np.maximum(
            1, widths - w + 1
        )
        vals[:, 2] = (hit * np.log((n + 1) / (count + 1))).mean(axis=1)
        vals[:, 3] = (hit & (count == 1)).mean(axis=1)
        mid = (qwidth + 1) // 2
        vals[:, 4] = hit[:, :mid].mean(axis=1)
        vals[:, 5] = hit[:, -mid:].mean(axis=1)
        vals[:, 6] = hit[:, 0]
        vals[:, 7] = hit[:, -1]
    return np.column_stack((layout(widths), stats.reshape(n, -1)))


def features(query, fields):
    return details(*observed(query, fields))


@dataclass(frozen=True)
class Ranker:
    mode: str
    coefficient: tuple[float, ...]

    def __post_init__(self):
        if len(self.coefficient) != len(columns(self.mode)) or not np.isfinite(self.coefficient).all():
            raise ValueError("Expected a finite coefficient for each declared feature")

    def predict(self, x):
        a = np.asarray(x)
        n = len(self.coefficient)
        if (
            a.ndim != 2
            or a.shape[0] == 0
            or a.shape[1] not in (n, len(columns("ordered")))
            or not np.isfinite(a).all()
        ):
            raise ValueError("Missing or nonfinite region observations")
        # Fix the reduction for exact ties under reordering of candidate rows.
        result = (a[:, :n] * self.coefficient).sum(1)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite result")
        return result

    @classmethod
    def load(cls, path, pin, *, mode="ordered"):
        raw = Path(path).read_bytes()
        if sha256(raw).hexdigest() != pin:
            raise ValueError("Changed ranking file")
        data = json.loads(raw)
        names = columns(mode)
        if data["schema"] != "ilm.region.equality.1" or tuple(data["models"][mode]["columns"]) != names:
            raise ValueError("Incompatible feature schema")
        return cls(mode, tuple(float(x) for x in data["models"][mode]["coefficient"]))


@dataclass(frozen=True)
class Ranking:
    locations: tuple
    scores: tuple[float, ...]
    order: tuple[int, ...]
    index: str

    def reply(self, source, rank=0):
        if not isinstance(source, Tape) or source.fingerprint != self.index:
            raise ValueError("Changed page")
        if not isinstance(rank, int) or isinstance(rank, bool) or not 0 <= rank < len(self.order):
            raise ValueError("Invalid rank")
        row = self.order[rank]
        box = self.locations[row]
        return quote(source, box.start, box.stop)


class RegionPage:
    """Score supplied glyph regions in their declared order. Ties retain that order."""

    def __init__(self, model, page, bounds, ranker: Ranker):
        self.model = model
        self.tape = model.stream(page)
        self.boxes = regions(bounds, len(self.tape))
        self.ranker = ranker
        if sum(b.length for b in self.boxes) > LIMIT:
            raise ValueError("Use at most one folio of candidate glyphs")
        self._keys = tuple(tuple(key(x) for x in self.tape.cells[b.start : b.stop]) for b in self.boxes)

    def rank(self, question):
        q = self.model.stream(question)
        values = features(tuple(key(g) for g in q.cells), self._keys)
        s = self.ranker.predict(values)
        return Ranking(
            self.boxes,
            tuple(map(float, s)),
            tuple(np.argsort(-s, kind="stable").tolist()),
            self.tape.fingerprint,
        )

    def read(self, question):
        return self.rank(question).reply(self.tape)
