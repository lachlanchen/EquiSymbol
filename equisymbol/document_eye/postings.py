"""Optional CPU implementation of the trained book score.

Use the shipped implementation only. Compilation uses a new private temporary
directory per process and never loads code from a model or book directory.
There is no on-disk binary cache, compiler network access or stored user data.
"""

from ctypes import CDLL, c_int, c_uint32
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import subprocess
import sys

import numpy as np
from numpy.ctypeslib import ndpointer

from . import index as ix, shelf

SOURCE = Path(__file__).with_name("postings.cpp")
EXPECTED = "fc25b523800413f707391c133f1ece5cc6a0bddea95f537d846e7a5dd11a80e7"
FLAGS = (
    "-std=c++17",
    "-O3",
    "-fPIC",
    "-shared",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-fno-fast-math",
    "-ffp-contract=off",
    "-fno-exceptions",
    "-fno-rtti",
)


def vector(dtype, dimensions=1, write=False):
    return ndpointer(
        dtype=dtype,
        ndim=dimensions,
        flags=("C_CONTIGUOUS", "ALIGNED") + (("WRITEABLE",) if write else ()),
    )


@lru_cache(maxsize=1)
def compile_kernel():
    tic = perf_counter()
    if not sys.platform.startswith("linux") or sys.byteorder != "little":
        raise RuntimeError("Use the portable reference search on this platform")
    body = SOURCE.read_bytes()
    if sha256(body).hexdigest() != EXPECTED:
        raise RuntimeError("Changed page-search kernel source")
    if (
        ix.K,
        ix.MAX_MARKS,
        ix.MAX_PAGES,
        ix.WIDTH,
        ix.MAX_CURSOR,
        len(ix.CHANNELS),
    ) != (5, 8192, 2048, 7900, 1 << 23, 5):
        raise RuntimeError("Incompatible camera")
    with TemporaryDirectory(prefix="visual_search_") as d:
        cwd = Path(d).resolve(strict=True)
        lib = cwd / "postings.so"
        subprocess.run(
            ["/usr/bin/c++", *FLAGS, "-x", "c++", "-", "-o", str(lib)],
            input=body,
            env={"PATH": "/usr/bin:/bin", "LANG": "C", "TMPDIR": str(cwd)},
            cwd=cwd,
            timeout=45,
            check=True,
        )
        kernel = CDLL(str(lib)).ordered_postings_v1
        meta = dict(
            seconds=perf_counter() - tic,
            bytes=lib.stat().st_size,
            sha256=sha256(lib.read_bytes()).hexdigest(),
            compiler="/usr/bin/c++",
            flags=list(FLAGS),
            source=EXPECTED,
        )
    kernel.argtypes = [
        c_int,
        c_int,
        c_uint32,
        vector(np.uint32),
        vector(np.uint32),
        vector(np.uint32),
        vector(np.int32, 2),
        vector(np.int32, 2),
        vector(np.float64, 3, True),
        vector(np.uint64, 1, True),
    ]
    kernel.restype = c_int
    return kernel, meta


def partials(part, labels, mass):
    if not isinstance(part, ix.Index):
        raise TypeError("Expected a posting index")
    terms = len(labels)
    pages = len(part.end)
    if not (
        labels.shape == mass.shape == (terms, ix.K)
        and 1 <= terms <= 96
        and 1 <= pages <= ix.MAX_PAGES
        and part.offsets.shape == (ix.WIDTH + 1,)
        and part.end.ndim == part.codes.ndim == 1
        and len(part.codes) <= ix.K * ix.MAX_CURSOR
    ):
        raise ValueError("Invalid query or entry shape")
    values = np.empty((terms, pages, 11), dtype=np.float64)
    work = np.empty(2, dtype=np.uint64)
    kernel, _ = compile_kernel()
    err = kernel(
        pages,
        terms,
        len(part.codes),
        part.end,
        part.offsets,
        part.codes,
        labels,
        mass,
        values,
        work,
    )
    if err:
        raise ValueError(f"Malformed directory or query ({err})")
    return values, int(work[0]), int(work[1])


def features(directory, marks):
    if not 1 <= len(marks) <= 96:
        raise ValueError("Use one to 96 marks")
    parts = directory.parts if isinstance(directory, shelf.Directory) else (directory,)
    labels, mass = map(np.ascontiguousarray, ix.symbols(marks))
    sizes = np.concatenate([p.sizes for p in parts]).astype(np.float64)
    n = len(sizes)
    average = float(sizes.mean()) or 1.0
    den = 1.2 * (0.25 + 0.75 * sizes / average)
    # One compact set of per-page terms in collection order. Empty pages
    # contribute to the mean length and to N even if their posting lists are empty.
    totals = np.zeros((n, len(ix.CHANNELS), 4), np.float64)
    visits = matches = 0
    events = []
    for part in parts:
        item, a, b = partials(part, labels, mass)
        events.append(item)
        visits += a
        matches += b
    for j in range(len(marks)):
        rows = (
            events[0][j] if len(events) == 1 else np.concatenate([p[j] for p in events])
        )
        live = np.nonzero(rows[:, 10])[0]
        if len(live) == 0:
            continue
        f = rows[live, :5]
        peak = rows[live, 5:10]
        idf = np.log((1.0 + n) / (0.5 + np.minimum(f, 1.0).sum(0)))
        score = idf * 2.2 * f / (f + den[live, None])
        totals[live] += np.stack((score, score, idf * peak, peak), axis=-1)
    totals[:, :, [1, 3]] /= len(marks)
    array = np.column_stack((totals.reshape(n, -1), np.log1p(sizes)))
    return array, dict(
        visits=visits, matches=matches, positions=int(sizes.sum()), terms=len(marks)
    )


class Merged:
    def __init__(self, directory):
        self.directory = directory

    def features(self, marks):
        return features(self.directory, marks)


class Books(shelf.Shelf):
    """Drop-in optical search, including single-title searches."""

    def search(self, reader, question, *, book=None):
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
            Merged(directory), query.view.marks, first.models, first.method
        )
        return shelf.Search(
            self, book, query.key, scores, order, perf_counter() - tic, work
        )


def verify_release(*, root=None):
    """Enable only after a complete, measured bench against the same code."""
    import json
    from . import library

    root = library.ROOT if root is None else Path(root)
    path = root / "evidence/stream-v1/ordered-postings/books.json"
    if not path.is_file():
        raise ValueError(
            "The combined book search has not qualified here. Omit --fast."
        )
    report = json.loads(path.read_bytes())
    if (
        report.get("stage") != "books"
        or not report["approved"]
        or not report["identical_ranks"]
        or report["checks"] != 912
    ):
        raise ValueError("The faster search did not qualify. Omit --fast.")
    first = root / "evidence/stream-v1/ordered-postings/photos.json"
    if sha256(first.read_bytes()).hexdigest() != report["photos"]:
        raise ValueError("Missing photograph checks")
    hashes = report["bindings"]
    for name in ("postings.cpp", "postings.py", "index.py", "shelf.py", "library.py"):
        key = "equisymbol/document_eye/" + name
        if sha256((root / key).read_bytes()).hexdigest() != hashes[key]:
            raise ValueError("Different search release. Omit --fast.")
    opaque, build = compile_kernel()
    return build
