"""Find connected evidence in a book from a photograph of a question.

The direction votes never become a transcript. Local agreement is corrected
for frequency across the whole collection. A path follows either stream by
one or two marks. Summing over starts, lengths and steps avoids fixing word
boundaries. Zero support remains visible, including at the application edge.
"""

from ctypes import CDLL, c_int, c_uint32
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from . import index as ix, shelf
from .postings import FLAGS, vector

SOURCE = Path(__file__).with_name("paths.cpp")
EXPECTED = "eac0d2e9d5e99bfb6a8fa31783e9f1c4a83310cf3ef646ee148538a238bfcd5c"
METHODS = ("chain", "rigid", "leading", "single")
MAX_TERMS = 96


@lru_cache(maxsize=1)
def compile_kernel():
    tic = perf_counter()
    if sys.byteorder != "little" or not sys.platform.startswith("linux"):
        raise RuntimeError("Optical paths need an extended-exponent Linux build")
    body = SOURCE.read_bytes()
    if sha256(body).hexdigest() != EXPECTED:
        raise RuntimeError("Changed search source")
    if (ix.K, ix.WIDTH, ix.MAX_CURSOR, ix.MAX_MARKS, ix.MAX_PAGES, MAX_TERMS) != (
        5,
        7900,
        1 << 23,
        8192,
        2048,
        96,
    ):
        raise RuntimeError("Incompatible optical index")
    with TemporaryDirectory(prefix="optical_path_") as d:
        cwd = Path(d).resolve(strict=True)
        lib = cwd / "paths.so"
        subprocess.run(
            ["/usr/bin/c++", *FLAGS, "-x", "c++", "-", "-o", str(lib)],
            input=body,
            cwd=cwd,
            timeout=45,
            check=True,
            env={"PATH": "/usr/bin:/bin", "TMPDIR": str(cwd), "LANG": "C"},
        )
        fn = CDLL(str(lib)).marks_chain_v1
        meta = dict(
            compiler="/usr/bin/c++",
            seconds=perf_counter() - tic,
            source=EXPECTED,
            bytes=lib.stat().st_size,
            sha256=sha256(lib.read_bytes()).hexdigest(),
            flags=list(FLAGS),
        )
    fn.argtypes = [
        c_int,
        c_int,
        c_uint32,
        vector(np.uint32),
        vector(np.uint32),
        vector(np.uint32),
        vector(np.int32, 2),
        vector(np.int32, 2),
        vector(np.float64),
        vector(np.float64),
        vector(np.float64, 2, True),
        vector(np.uint64, 1, True),
    ]
    fn.restype = c_int
    return fn, meta


def priors(parts):
    """One pseudo-observation in every direction, even if no book votes for it."""
    votes = np.full(ix.WIDTH, 255, np.int64)
    winner = np.ones(ix.WIDTH, np.int64)
    for p in parts:
        if not isinstance(p, ix.Index) or len(p.codes) > ix.K * ix.MAX_CURSOR:
            raise ValueError("Invalid book")
        a = p.offsets.astype(np.int64)
        which = np.flatnonzero(np.diff(a))
        if len(which):
            votes[which] += np.add.reduceat(p.codes & 255, a[which], dtype=np.int64)
            winner[which] += np.add.reduceat(
                (p.codes & 256) != 0, a[which], dtype=np.int64
            )
    return tuple(np.ascontiguousarray(v.sum() / v) for v in (votes, winner))


def placements(n, lengths):
    """Mass of length k+1 placements at each size, marginal over skip counts."""
    sizes = np.asarray(lengths, dtype=np.int64)
    if (
        sizes.ndim != 1
        or not 1 <= n <= MAX_TERMS
        or np.any((sizes < 0) | (sizes > ix.MAX_MARKS))
    ):
        raise ValueError("Unexpected extent")
    # The number of skipped marks in k increments has binomial law.
    out = np.zeros((n, len(sizes)), dtype=np.float64)
    law = np.array([1.0])
    for k in range(n):
        # max(m-k-B,0) is linear in B away from the lower page boundary.
        out[k] = sizes - 1.25 * k
        edge = np.flatnonzero(sizes < 2 * k)
        if len(edge):
            prefix = np.r_[0.0, np.cumsum(np.cumsum(law))]
            out[k, edge] = prefix[np.maximum(0, sizes[edge] - k)]
        law = np.convolve(law, [0.75, 0.25])
    return out


@lru_cache(maxsize=MAX_TERMS)
def query_placements(n):
    result = placements(n, [n])[:, 0] * np.power(0.75, np.arange(n))
    result.setflags(write=False)
    return result


def normalization(n, sizes, table=None):
    """Base-two log of the total path weight when every site agrees at rate 1."""
    if not 1 <= n <= MAX_TERMS:
        raise ValueError("Unexpected question length")
    sizes = np.asarray(sizes, dtype=np.int64)
    if table is None:
        table = placements(n, sizes)
    elif table.shape[1] != len(sizes) or table.shape[0] < n:
        raise ValueError("Unexpected placement table")
    weights = query_placements(n)
    # np.einsum avoids allocating a process-wide pool of BLAS workers.
    chain = np.einsum("i,ij->j", weights, table[:n])
    k = np.arange(n)
    rigid = np.einsum(
        "i,ij->j", (0.75**k) * (n - k), np.maximum(0, sizes[None, :] - k[:, None])
    )
    den = np.stack([chain, rigid, chain, n * sizes], axis=-1)
    den[sizes == 0] = 1
    if (den <= 0).any():
        raise ArithmeticError("Invalid normalization")
    return np.log2(den)


def order(values):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or not len(x) or np.any(np.isnan(x) | np.isposinf(x)):
        raise ValueError("Bad optical path scores")
    return np.argsort(-x, kind="stable")


def reciprocal(a, b):
    """Identical rank convention to shelf.fused, also allowing absent evidence."""
    x, y = order(a), order(b)
    if len(x) != len(y):
        raise ValueError("Unmatched collections")
    u = np.empty(len(x), np.int64)
    v = np.empty_like(u)
    u[x] = v[y] = np.arange(2, len(u) + 2)
    return (u + v) / (u * v)


def compact(marks):
    if not 1 <= len(marks) <= MAX_TERMS:
        raise ValueError("Use one to 96 observed marks")
    labels, mass = ix.symbols(marks)
    keep = ((labels >= 0) & (mass > 0)).any(axis=1)
    return tuple(np.ascontiguousarray(x[keep]) for x in (labels, mass))


class OpticalPaths:
    """Re-use the same immutable postings for all four comparisons."""

    def __init__(self, directory):
        self.parts = (
            directory.parts if isinstance(directory, shelf.Directory) else (directory,)
        )
        if not self.parts or not all(isinstance(p, ix.Index) for p in self.parts):
            raise TypeError("A book or a shelf directory is required")
        self.background = priors(self.parts)
        self.sizes = np.concatenate([p.sizes for p in self.parts])
        self.table = placements(MAX_TERMS, self.sizes)
        self.nbytes = sum(v.nbytes for v in (*self.background, self.sizes, self.table))

    def score(self, marks, part=None):
        """Restrict returned addresses without changing the collection background."""
        start = perf_counter()
        ids, mass = compact(marks)
        if part is None:
            volumes = self.parts
            cut = slice(None)
        else:
            if not isinstance(part, int) or not 0 <= part < len(self.parts):
                raise ValueError("Unknown volume")
            volumes = (self.parts[part],)
            lo = sum(len(d.end) for d in self.parts[:part])
            cut = slice(lo, lo + len(volumes[0].end))
        n = len(ids)
        data = np.full((len(self.sizes[cut]), len(METHODS)), -np.inf, np.float64)
        seen = hits = cursor = 0
        if n:
            fn, _ = compile_kernel()
            for p in volumes:
                if (
                    p.offsets.shape != (ix.WIDTH + 1,)
                    or not 1 <= len(p.end) <= ix.MAX_PAGES
                    or p.codes.ndim != 1
                ):
                    raise ValueError("Changed directory")
                work = np.zeros(2, np.uint64)
                end = cursor + len(p.end)
                rc = fn(
                    len(p.end),
                    n,
                    len(p.codes),
                    p.end,
                    p.offsets,
                    p.codes,
                    ids,
                    mass,
                    *self.background,
                    data[cursor:end],
                    work,
                )
                if rc:
                    raise ValueError(f"Invalid optical path input ({rc})")
                seen += int(work[0])
                hits += int(work[1])
                cursor = end
            data -= normalization(n, self.sizes[cut], self.table[:, cut])
        return {name: data[:, i] for i, name in enumerate(METHODS)}, dict(
            terms=n,
            observed=len(marks),
            visits=seen,
            matches=hits,
            seconds=perf_counter() - start,
        )


class Books(shelf.Shelf):
    """Refuse an empty, unsupported or tied lookup. Ties still have an evaluation order."""

    def __init__(self, items):
        super().__init__(items)
        self.paths = OpticalPaths(self.directory)

    def search(self, reader, question, *, book=None):
        if reader.stamp != self.stamp:
            raise ValueError("Wrong reader")
        tick = perf_counter()
        query = reader.question(question)
        result, work = self.paths.score(
            query.view.marks, None if book is None else self.names.index(book)
        )
        scores = result["chain"]
        rank = order(scores)
        if (
            not np.isfinite(scores[rank[0]])
            or len(rank) > 1
            and scores[rank[0]] == scores[rank[1]]
        ):
            raise ValueError("No unique match in these books")
        return shelf.Search(
            self, book, query.key, scores, rank, perf_counter() - tick, work
        )
