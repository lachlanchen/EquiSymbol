"""Calculate all best span targets during training or a post-freeze support audit.

The recognition and question models never load the reference scorer.
"""

from __future__ import annotations

import ctypes
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

import numpy as np
from rapidfuzz.distance import Levenshtein


SOURCE = Path(__file__).with_name("addresses.cpp")
WIDTH = 96
UNKNOWN = "\ufffc"


def clean(text):
    return " ".join(text.lower().split())


def utility(hyp, refs):
    s = clean(hyp)
    result = Fraction(0)
    if not s:
        return result
    for ref in refs:
        t = clean(ref)
        n = max(len(s), len(t))
        x = Levenshtein.distance(s, t)
        if 2 * x < n:
            result = max(result, Fraction(n - x, n))
    return result


@lru_cache(maxsize=1)
def engine():
    with TemporaryDirectory() as folder:
        target = Path(folder) / "spans.so"
        subprocess.run(
            ["g++", "-std=c++17", "-O3", "-fPIC", "-shared", str(SOURCE), "-o", str(target)], check=True
        )
        ext = ctypes.CDLL(str(target))
    f = ext.best_addresses
    i = ctypes.c_int
    ptr = ctypes.POINTER(i)
    f.argtypes = [ctypes.c_char_p, i, i, ctypes.c_char_p, i, ptr, i, ptr, ptr]
    f.restype = i
    return f


def encode(text):
    return bytes(254 if c == UNKNOWN else (ord(c) if ord(c) < 128 else 255) for c in text)


def addresses(document, references, width=WIDTH):
    """The best reachable credit and all shortest-at-the-boundaries addresses.

    Blank endpoint variants are equivalent after normalization and omitted from
    supervision. Every original page contains exactly one space between words.
    """
    references = tuple(references)
    page = clean(document)
    if (
        not 1 <= width <= WIDTH
        or len(page) > 1000000
        or page != document.lower()
        or len(page) != len(document)
    ):
        raise ValueError("One physical address per normalized input mark required")
    data = encode(page)
    if 255 in data:
        raise ValueError("Document is outside the measured visual field")
    f = engine()
    best = Fraction(0)
    result = set()
    for target in dict.fromkeys(map(clean, references)):
        if not target or len(target) >= 2 * width:
            continue
        token = encode(target)
        num, den = ctypes.c_int(), ctypes.c_int()
        capacity = 128
        while True:
            values = np.empty(capacity, dtype=np.int32)
            n = f(
                data,
                len(data),
                width,
                token,
                len(token),
                values.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                capacity,
                ctypes.byref(num),
                ctypes.byref(den),
            )
            if not 0 <= n <= len(data) * width:
                raise ArithmeticError("Illegal address count")
            if n <= capacity:
                break
            capacity = n
        if n:
            rank = Fraction(num.value, den.value)
            if rank > best:
                result.clear()
                best = rank
            if rank == best:
                result.update(values[:n].tolist())
    if result:
        for index in [min(result), max(result)]:
            start, offset = divmod(index, width)
            if utility(document[start : start + offset + 1], references) != best:
                raise ArithmeticError("Independent distance check failed")
    return best, sorted(result)
