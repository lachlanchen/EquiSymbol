"""Match two sequences through every common nonempty CTC output."""

from ctypes import CDLL, c_int
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

import numpy as np
from numpy.ctypeslib import ndpointer

SOURCE = Path(__file__).with_name("ctc_match.cpp")
EXPECTED = "97e6f98fda205ca244a908e751758f51a6f8e1dd2d3966c67e8fdba53c701511"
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


@lru_cache(maxsize=1)
def compiled():
    body = SOURCE.read_bytes()
    if sha256(body).hexdigest() != EXPECTED:
        raise RuntimeError("Unverified alignment source")
    with TemporaryDirectory(prefix="ctc_match_") as name:
        folder = Path(name).resolve()
        lib = folder / "overlap.so"
        subprocess.run(
            ["/usr/bin/c++", *FLAGS, "-x", "c++", "-", "-o", str(lib)],
            input=body,
            cwd=folder,
            env={"PATH": "/usr/bin:/bin", "LANG": "C", "TMPDIR": str(folder)},
            timeout=40,
            check=True,
        )
        fn = CDLL(str(lib)).ctc_collision
    law = ndpointer(dtype=np.float64, ndim=3, flags=("C_CONTIGUOUS", "ALIGNED"))
    vec = ndpointer(
        dtype=np.float64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE")
    )
    fn.argtypes = [c_int, c_int, c_int, c_int, law, law, c_int, c_int, vec]
    fn.restype = c_int
    return fn


def check(array):
    a = np.asarray(array)
    if a.ndim == 2:
        a = a[None]
    if (
        a.ndim != 3
        or not 1 <= len(a) <= 2**18
        or not 1 <= a.shape[1] <= 256
        or not 2 <= a.shape[-1] <= 64
        or a.dtype.kind not in "fiu"
    ):
        raise ValueError("Use one to 256 distributions with a blank slot")
    p = np.require(a, dtype=np.float64, requirements=["C", "A"])
    if not np.isfinite(p).all() or p.min() < 0:
        raise ValueError("Invalid weights")
    sums = p.sum(axis=-1, keepdims=True)
    if not np.isfinite(sums).all() or sums.min() == 0:
        raise ValueError("Empty law")
    return p / sums


def collision(first, second):
    """Batch-aligned probabilities. Either input may be a single law."""
    a = check(first)
    b = a if first is second else check(second)
    rows = max(len(a), len(b))
    if min(len(a), len(b)) not in (1, rows) or a.shape[2] != b.shape[2]:
        raise ValueError("The batches or alphabets differ")
    if a.shape[1] < b.shape[1]:
        a, b = b, a
    m, k = a.shape[1:]
    n = b.shape[1]
    v = np.empty(rows, np.float64)
    status = compiled()(
        rows, m, n, k, a, b, m * k if len(a) > 1 else 0, n * k if len(b) > 1 else 0, v
    )
    if status:
        raise ArithmeticError(f"CTC alignment failed ({status})")
    return v


def affinity(query, candidates, self_mass=None):
    """Cosine of the two collapsed measures. A missing norm has no score."""
    score = collision(query, candidates)
    q = collision(query, query)
    p = (
        collision(candidates, candidates)
        if self_mass is None
        else np.asarray(self_mass)
    )
    if (
        p.shape != (len(candidates) if np.ndim(candidates) == 3 else 1,)
        or not np.isfinite(p).all()
        or (p < 0).any()
        or (p > 1 + 1e-8).any()
    ):
        raise ValueError("Invalid self-match distribution")
    scale = np.sqrt(p) * np.sqrt(q)
    cosine = np.divide(score, scale, out=np.zeros_like(score), where=scale > 0)
    if not np.isfinite(cosine).all() or np.max(cosine) > 1 + 1e-8:
        raise ArithmeticError("Invalid overlap or inconsistent norm")
    return np.minimum(cosine, 1.0)


def best_path(probabilities):
    """Collapse one CTC path. Bytes denote optical classes. Zero is blank."""
    x = check(probabilities).argmax(-1).astype("u1")
    changed = np.diff(x, prepend=np.zeros((len(x), 1), "u1"), axis=1) != 0
    return [
        row[mask].tobytes() for row, mask in zip(x, changed & (x != 0), strict=True)
    ]


def hard_law(sequence, classes):
    if (
        not 2 <= classes <= 64
        or not isinstance(sequence, bytes)
        or not all(0 < c < classes for c in sequence)
    ):
        raise ValueError("Invalid optical sequence")
    seq = []
    for i, c in enumerate(sequence):
        if i and sequence[i - 1] == c:
            seq.append(0)
        seq.append(c)
    if len(seq) > 256:
        raise ValueError("Sequence too long")
    return np.eye(classes, dtype=np.float64)[seq or [0]]
