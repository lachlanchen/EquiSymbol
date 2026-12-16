"""Index unordered sets of documents by exact matches of physical image runs.

The numerical labels in these arrays are equality classes assigned to ink
in the current bundle. Permuting all the names has no effect on the scores.
"""

import ctypes
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

LENGTHS = (1, 2, 3, 4, 6, 9, 13, 20)
WIDTH = 12 * len(LENGTHS)
LIMIT = 16
MAX_BUNDLE = 4_000_000


@lru_cache(maxsize=1)
def kernel():
    src = Path(__file__).with_suffix(".cpp")
    with TemporaryDirectory(prefix="paired-evidence-") as folder:
        path = Path(folder) / "index.so"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++17",
                "-fPIC",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-shared",
                str(src),
                "-o",
                str(path),
            ],
            check=True,
        )
        handle = ctypes.CDLL(str(path))
        p, i = ctypes.c_void_p, ctypes.c_int
        handle.evidence_runs.argtypes = [i, i, p, p, p]
        handle.evidence_runs.restype = i
        return handle, dict(
            source=sha256(src.read_bytes()).hexdigest(),
            executable=sha256(path.read_bytes()).hexdigest(),
            bytes=path.stat().st_size,
        )


def rows(q, pages, white=()):
    """Index a question and 2–16 (heading, body) pairs in supplied order.

    Missing content is an empty uint16 stream. Remove completely white marks
    independently in each field. Word or character identities are unnecessary.
    The first column contains the individual scores, the other columns contain
    interactions with each possible partner. The diagonal is zero.
    """
    n = len(pages)
    if not 2 <= n <= LIMIT or any(len(pair) != 2 for pair in pages):
        raise ValueError("Supply a question with 2 to 16 documents")
    fields = [np.asarray(x) for x in (q, *(t for t, _ in pages), *(b for _, b in pages))]
    if any(v.ndim != 1 or v.dtype != np.uint16 for v in fields):
        raise ValueError("Use uint16 image classes and empty arrays for unreadable fields")
    if sum(map(len, fields)) > MAX_BUNDLE:
        raise ValueError("Bundle exceeds the visual index capacity")
    seq = np.concatenate(fields)
    bounds = np.cumsum([0] + list(map(len, fields)), dtype=np.int32)
    if len(white):
        keep = np.ones(len(seq), dtype=bool)
        for w in white:
            if not isinstance(w, (int, np.integer)) or not 0 <= w < 65536:
                raise ValueError("Expected physical image classes")
            keep &= seq != w
        bounds = np.cumsum(np.r_[False, keep], dtype=np.int32)[bounds]
        seq = seq[keep]
    out = np.empty((n, n + 1, WIDTH), dtype="f4")
    code = kernel()[0].evidence_runs(n, len(seq), seq.ctypes.data, bounds.ctypes.data, out.ctypes.data)
    if code:
        raise RuntimeError(f"Index failed with status {code}")
    return out


def images(q, pages):
    """Compute directly from 32 by 32 luminance images, including novel ink."""
    codes = {}
    blank = b"\xff" * 1024

    def encode(x):
        x = np.asarray(x)
        if x.dtype != np.uint8 or x.ndim != 3 or x.shape[1:] != (32, 32):
            raise ValueError("Expected a stream of 32 by 32 grey images")
        keys = []
        for mark in x:
            s = mark.tobytes()
            if s == blank:
                continue
            if s not in codes:
                if len(codes) >= 65536:
                    raise ValueError("Too many distinct marks")
                codes[s] = len(codes)
            keys.append(codes[s])
        return np.asarray(keys, dtype=np.uint16)

    return rows(encode(q), [(encode(a), encode(b)) for a, b in pages])
