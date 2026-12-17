"""Unigram segmentation of shapes with an explicit, reversible glyph map."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import ctypes as ct
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import numpy as np

LIMIT = 960
WIDTH = LIMIT + 6
CAPACITY = 32768
UNKNOWN = 3
BOUNDARY = 4


@lru_cache(maxsize=1)
def kernel():
    source = Path(__file__).with_suffix(".cpp")
    flags = ["-std=c++17", "-O3", "-fPIC", "-fno-fast-math", "-ffp-contract=off", "-shared"]
    with TemporaryDirectory() as root:
        exe = Path(root) / "runs.so"
        subprocess.run(["g++", *flags, str(source), "-o", str(exe)], check=True)
        lib = ct.CDLL(str(exe))
        ptr = ct.c_void_p
        lib.groups.argtypes = [ptr, ptr, ptr, ct.c_int, ct.c_int, ptr, ct.c_int64, ptr, ptr, ptr, ptr]
        lib.groups.restype = ct.c_bool
        return lib, dict(
            source=sha256(source.read_bytes()).hexdigest(),
            binary=sha256(exe.read_bytes()).hexdigest(),
            flags=flags,
        )


def unsigned(values, rank):
    x = np.asarray(values)
    if x.ndim != rank or x.dtype.kind not in "iu" or x.size == 0 or x.min() < 0 or x.max() > 65535:
        raise ValueError("Require a nonempty array of unsigned glyph addresses")
    return np.require(x, dtype=np.uint16, requirements=["A", "C"])


@dataclass(frozen=True)
class Runs:
    words: np.ndarray
    owners: np.ndarray
    lengths: np.ndarray


class Lexicon:
    """The keys are physical shape numbers. Zero is never a lexicon shape."""

    def __init__(self, keys, scores):
        score = np.asarray(scores, np.float64)
        n = len(keys)
        if (
            not BOUNDARY < n <= CAPACITY
            or score.shape != (n,)
            or not np.isfinite(score).all()
            or np.abs(score).max() > 1000
            or np.any(score[BOUNDARY:] >= 0)
        ):
            raise ValueError("Invalid visual lexicon")
        if (
            any(len(key) for key in keys[:BOUNDARY])
            or len(keys[BOUNDARY]) != 1
            or score[UNKNOWN] >= score[BOUNDARY:].min()
        ):
            raise ValueError("Invalid control codes")
        self.gap = int(keys[BOUNDARY][0])
        self.scores = score.copy()
        root = {}
        for k in range(BOUNDARY, n):
            entry = root
            key = unsigned(keys[k], 1)
            if len(key) > LIMIT or key.min() < 1:
                raise ValueError("Invalid lexical key")
            for mark in key:
                entry = entry.setdefault(int(mark), {})
            if 0 in entry:
                raise ValueError("Nonunique image sequence")
            entry[0] = k
        todo = deque([(0, root)])
        nodes = []
        first = np.zeros(65536, dtype=np.int32)
        while todo:
            mark, subtree = todo.popleft()
            code = subtree.pop(0, 0)
            a = len(nodes) + 1 + len(todo)
            b = a + len(subtree)
            if not nodes:
                for pos, label in enumerate(sorted(subtree), a):
                    first[label] = pos
            todo.extend((k, subtree[k]) for k in sorted(subtree))
            nodes.append((mark, a, b, code))
        self.nodes = np.asarray(nodes, np.int32)
        self.first = first
        self.lib, self.compilation = kernel()
        for x in (self.nodes, self.first, self.scores):
            x.setflags(write=False)

    @property
    def bytes(self):
        return self.nodes.nbytes + self.first.nbytes + self.scores.nbytes

    def group(self, marks, sizes):
        sizes = unsigned(sizes, 2)
        marks = unsigned(marks, 1)
        m = len(sizes)
        if (
            sizes.shape != (m, 2)
            or m > 65536
            or sizes.min() < 1
            or sizes.sum(1).max() > LIMIT
            or sizes.sum() != len(marks)
        ):
            raise ValueError("A nonempty question and page fitting one field are required")
        out = Runs(np.empty((m, WIDTH), "u2"), np.empty_like(marks), np.empty(m, "u2"))
        if not self.lib.groups(
            self.nodes.ctypes.data,
            self.first.ctypes.data,
            self.scores.ctypes.data,
            self.gap,
            m,
            sizes.ctypes.data,
            len(marks),
            marks.ctypes.data,
            out.words.ctypes.data,
            out.owners.ctypes.data,
            out.lengths.ctypes.data,
        ):
            raise ValueError("Invalid visual group layout")
        return out
