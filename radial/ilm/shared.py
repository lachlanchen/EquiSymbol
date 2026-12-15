"""A visual reader that reuses the first learned layer for any number of requests.

Only input-shape features survive across questions. All positional, overlap,
attention and span scores are recomputed. Source and question labels never
enter the cache. The ordinary read path imports no tensor runtime.
"""

from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from types import MappingProxyType

import numpy as np
from .. import continuous_page as paper, stream_glance_cpu as cpu, stream_scroll as scroll
from ..stream_folio import Folio, Glyph
from .forecast import sources
from .language import Copy, Tape
from .weights import read_file, split

N = 32


@lru_cache(maxsize=1)
def library():
    """Load one local kernel, using the same CPU and numerical options as the span reader."""
    with TemporaryDirectory(prefix="ilm-field-") as d:
        dest = Path(d) / "ink.so"
        start = perf_counter()
        subprocess.run(
            [
                "g++",
                *cpu.FLAGS,
                str(cpu.HERE / "stream_field_cpu.cpp"),
                str(cpu.HERE / "stream_thumbnail.cpp"),
                "-lmvec",
                "-lm",
                "-o",
                str(dest),
            ],
            check=True,
        )
        lib = cpu.Library(dest, cpu.digest(dest))
    i, p = ct.c_int, ct.c_void_p
    lib.code.project_marks.argtypes = [p, i, p, i, i, p, i]
    lib.code.project_marks.restype = i
    lib.code.read_marks.argtypes = [p, i, p, i, i, i, p, i, p, i, i]
    lib.code.read_marks.restype = i
    lib.compile_seconds = perf_counter() - start
    return lib


def array(value, shape):
    return (
        isinstance(value, np.ndarray)
        and value.dtype == np.float32
        and value.shape == shape
        and value.flags.c_contiguous
        and value.flags.aligned
    )


def readonly(x):
    x.flags.writeable = False
    return x


class Reader:
    """Preparable version of a 381,666-parameter shifted reader."""

    def __init__(self, state):
        self.eye = cpu.Reader(state, lib=library())
        readonly(self.eye.weights)
        self.zero = self._project(np.zeros((1, 256), np.float32))[0]

    @classmethod
    def load(cls, path, pin):
        return cls(split(read_file(path, pin))[0])

    @classmethod
    def bundled(cls, name="effect"):
        return cls.load(*sources(name))

    @property
    def _weights(self):
        w = self.eye.weights
        if not array(w, (self.eye.library.code.dimensions(),)):
            raise ValueError("Unexpected packed visual reader")
        return w

    def _project(self, planes):
        k = len(planes)
        if not 0 < k <= cpu.MAX or not array(planes, (k, 256)):
            raise ValueError("Use one to 960 visual thumbnails")
        out = np.empty((k, N), "f")
        w = self._weights
        code = self.eye.library.code.project_marks(
            w.ctypes.data, w.size, planes.ctypes.data, k, planes.size, out.ctypes.data, out.size
        )
        if code != 1 or not np.isfinite(out).all():
            raise ArithmeticError("Invalid mark projection")
        return readonly(out)

    def _read(self, seq, pos, q, hidden):
        n = len(seq)
        if (
            not isinstance(q, int)
            or not 0 < q < n <= cpu.MAX
            or not array(seq, (n, N))
            or not array(pos, (n, 18))
        ):
            raise ValueError("Need complete aligned glyph and layout arrays")
        out = np.empty((n - q, 64 if hidden else cpu.BAND), "f")
        w = self._weights
        code = self.eye.library.code.read_marks(
            w.ctypes.data,
            w.size,
            seq.ctypes.data,
            seq.size,
            n,
            q,
            pos.ctypes.data,
            pos.size,
            out.ctypes.data,
            out.size,
            int(hidden),
        )
        if code != 1 or (hidden and not np.isfinite(out).all()):
            raise ArithmeticError("Invalid page state")
        return readonly(out)

    def features(self, letters):
        out = np.empty((len(letters), N), np.float32)
        for i in range(0, len(letters), cpu.MAX):
            pictures = cpu.planes(self.eye.library, letters[i : i + cpu.MAX])
            out[i : i + len(pictures)] = self._project(cpu.LEVELS[pictures])
        return readonly(out)

    def page(self, source):
        cells = source.cells if isinstance(source, (Folio, Tape)) else source
        if not isinstance(cells, tuple) or not 0 < len(cells) <= scroll.EXTENT:
            raise ValueError("Use one immutable page of visual marks")
        distinct = {}
        letters = []
        ids = np.empty(len(cells), np.int32)
        for i, g in enumerate(cells):
            if not isinstance(g, Glyph):
                raise ValueError("Expected original ink")
            key = cpu.key(g)
            if key not in distinct:
                distinct[key] = len(letters)
                letters.append(g)
            ids[i] = distinct[key]
        return Prepared(self, cells, MappingProxyType(distinct), readonly(ids), self.features(letters))

    def select(self, question, source, mode="aligned"):
        return self.page(source).select(question, mode=mode)


@dataclass(frozen=True, eq=False)
class Prepared:
    reader: Reader
    cells: tuple
    table: MappingProxyType
    index: np.ndarray
    bank: np.ndarray

    @property
    def learned_bytes(self):
        return self.bank.nbytes + self.index.nbytes

    def _prompt(self, q):
        unique = {}
        unseen = []
        ids = np.empty(len(q), np.int32)
        base = len(self.table)
        planes = np.empty((len(q), N), "f")
        for i, g in enumerate(q.cells):
            key = cpu.key(g)
            if key in self.table:
                ids[i] = self.table[key]
                planes[i] = self.bank[ids[i]]
            else:
                if key not in unique:
                    unique[key] = len(unseen)
                    unseen.append(g)
                ids[i] = base + unique[key]
        if unseen:
            new = self.reader.features(unseen)
            pos = ids >= base
            planes[pos] = new[ids[pos] - base]
        return ids, planes

    def _windows(self, q, coords, *, erased, hidden):
        if not isinstance(q, Folio) or not 0 < len(q) < cpu.MAX:
            raise ValueError("Use 1 to 959 question cells")
        n = len(q)
        if erased:
            ids = np.full(n, -1, np.int32)
            prompt = self.reader.zero
        else:
            ids, prompt = self._prompt(q)
        for a, b in coords:
            if not (0 <= a < b <= len(self.cells) and b - a + n <= cpu.MAX):
                raise ValueError("Window outside the page")
            order = np.concatenate((ids, self.index[a:b]))
            layout = cpu.layout(order, n)
            x = np.empty((len(order), N), "f")
            x[:n] = prompt
            x[n:] = self.bank[order[n:]]
            yield self.reader._read(x, layout, n, hidden)

    def select(self, q, mode="aligned", *, erased=False, record=None):
        if not isinstance(q, Folio) or mode not in scroll.WINDOWS:
            raise ValueError("Supply anonymous question cells and a valid reading mode")
        coords = scroll.windows(len(q), len(self.cells))
        if mode == "prefix":
            coords = coords[:1]
        length = coords[-1][1]

        def scores():
            views = self._windows(q, coords, erased=erased, hidden=False)
            for (i, j), v in zip(coords, views, strict=True):
                scroll.check(v, j - i)
                if record is not None:
                    record(i, j, v)
                yield v

        if len(coords) == 1 and mode in ("aligned", "prefix"):
            winner = scroll.best(next(scores()))
        else:
            winner = scroll.combine(len(q), length, scores(), (mode,))[0][mode]
        return paper.transport(self.cells, winner)

    def fields(self, queries):
        """Full and erased visual states, each Q×S×64, over identical window plans."""
        qs = tuple(queries)
        if len(qs) < 2 or not all(isinstance(q, Folio) for q in qs):
            raise ValueError("Use at least two questions")
        coords = tuple(scroll.windows(max(map(len, qs)), len(self.cells)))
        coverage = np.zeros(len(self.cells), np.int32)
        for a, b in coords:
            coverage[a:b] += 1
        counts = coverage.astype(np.float32)[:, None]
        if not coverage.all():
            raise ArithmeticError("Missed a requested site")

        def field(q, hidden):
            answer = np.zeros((len(self.cells), 64), "f")
            parts = self._windows(q, coords, erased=hidden, hidden=True)
            for (a, b), v in zip(coords, parts, strict=True):
                answer[a:b] += v
            answer /= counts
            return answer

        removed = {}
        for q in qs:
            if len(q) not in removed:
                removed[len(q)] = field(q, True)
        return Fields(
            np.stack([field(q, False) for q in qs]),
            np.stack([removed[len(q)] for q in qs]),
            tuple(map(int, coverage)),
            coords,
        )


@dataclass(frozen=True)
class Fields:
    whole: np.ndarray
    erased: np.ndarray
    coverage: tuple[int, ...]
    windows: tuple[tuple[int, int], ...]

    def grid(self, kind="whole"):
        """Share the field with the differentiable grid objective on demand."""
        import torch
        from .grid import Grid

        if kind not in ("whole", "erased", "effect"):
            raise ValueError("Unknown requested field")
        v = self.whole - self.erased if kind == "effect" else getattr(self, kind)
        return Grid(torch.from_numpy(v), self.coverage, self.windows)


class Page:
    """Keep the original tape and reuse its measured shapes for repeated questions."""

    def __init__(self, model, page, *, reader=None):
        self.model = model
        self.tape = model.stream(page)
        chosen = model.reader if reader is None else reader
        if not isinstance(chosen, Reader):
            raise ValueError("Provide an explicit shared reader")
        self.prepared = chosen.page(self.tape.blind())

    def read(self, question, *, mode="aligned"):
        q = self.model.stream(question).blind().visual
        answer = self.prepared.select(q, mode=mode)
        reply = Copy(self.tape.fingerprint, answer.packet, answer.visual.fingerprint).apply(self.tape)
        if answer.visual != reply.visual or reply.origin[0]["position"] != answer.left:
            raise ArithmeticError("Changed glyph transport")
        return replace(reply, score=answer.score)

    def fields(self, questions):
        if isinstance(questions, (str, bytes)):
            raise TypeError("Provide a collection of independent questions")
        return self.prepared.fields(self.model.stream(q).blind().visual for q in questions)

    def replace(self, index, mark):
        return Page(self.model, self.tape.replace(index, mark), reader=self.prepared.reader)
