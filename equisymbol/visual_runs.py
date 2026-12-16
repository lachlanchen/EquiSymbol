"""Conditional means for overlapping matches. This module needs no text or font."""

from __future__ import annotations
import ctypes
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

MAX_CELLS = 960
LENGTHS = (1, 2, 4, 8, 16)
CHANNELS = 8 + 2 * len(LENGTHS)


@lru_cache(maxsize=1)
def kernels():
    source = Path(__file__).with_suffix(".cpp")
    with TemporaryDirectory(prefix="visual-runs-") as d:
        program = Path(d) / "visual.so"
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
                str(source),
                "-o",
                str(program),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(program))
        p, i = ctypes.c_void_p, ctypes.c_int
        lib.expected_runs.argtypes = [p, i, i, p, p]
        lib.expected_runs.restype = i
        lib.find_cuts.argtypes = [p, i, i, p, p, i, i, p, i]
        lib.find_cuts.restype = i
        return lib, dict(
            source=sha256(source.read_bytes()).hexdigest(),
            executable=sha256(program.read_bytes()).hexdigest(),
            bytes=program.stat().st_size,
        )


def expected(classes, match):
    """Compute the 18 features before the reader's first attention block.

    classes contains one visual identity per question mark. -1 denotes an
    unregistered picture. match[i,j] is the probability of the mark at i under
    the page distribution at j. The page may carry additional unseen mass.
    """
    q = np.asarray(classes)
    a = np.asarray(match)
    if (
        q.ndim != 1
        or a.ndim != 2
        or len(q) != len(a)
        or q.dtype.kind not in "iu"
        or a.dtype.kind not in "fibu"
        or min(a.shape) < 1
        or sum(a.shape) > MAX_CELLS
        or q.max() > np.iinfo(np.int32).max
        or q.min() < -1
    ):
        raise ValueError("Require compatible question and page within a 960-glyph window")
    q = np.require(q, dtype=np.int32, requirements=["C", "A"])
    a = np.require(a, dtype=np.float32, requirements=["C", "A"])
    out = np.zeros((sum(a.shape), CHANNELS), dtype="f4")
    if not kernels()[0].expected_runs(q.ctypes.data, *a.shape, a.ctypes.data, out.ctypes.data):
        raise ValueError("Invalid visual probabilities")
    return out


def detect(lines, raw, ink, limit=32768):
    """Use the same peaks and gutter geometry as the base line camera."""
    a = np.require(raw, dtype=np.float32, requirements=["C", "A"])
    v = np.require(ink, dtype=np.uint8, requirements=["C", "A"])
    if (
        v.ndim != 2
        or min(v.shape) < 1
        or v.size > 32000000
        or a.ndim != 3
        or a.shape[2] != 4
        or len(lines) != len(a)
        or not 1 <= len(lines) <= 512
        or not 0 < a.shape[1] <= 16384
        or not isinstance(limit, int)
        or not 1 <= limit <= 32768
    ):
        raise ValueError("Expected one image and one bounded logit matrix per band")
    geom = np.asarray(
        [(*b.box, round(b.scale * (b.box[2] - b.box[0])), b.picture.width) for b in lines], np.int32
    )
    if geom.shape != (len(lines), 6) or (geom[:, 5] % 2).any():
        raise ValueError("Invalid line geometry")
    out = np.empty((min(limit, a.shape[0] * a.shape[1]), 7), dtype="i4")
    count = kernels()[0].find_cuts(
        a.ctypes.data,
        *a.shape[:2],
        geom.ctypes.data,
        v.ctypes.data,
        v.shape[1],
        v.shape[0],
        out.ctypes.data,
        len(out),
    )
    if count < 0:
        raise ValueError("Invalid or excessive line detections")
    return out[:count]
