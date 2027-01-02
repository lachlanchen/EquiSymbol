"""Position-independent measurements of glyph identity and printed structure."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import unicodedata
import zlib
import numpy as np
from rapidfuzz import fuzz
from rapidfuzz.distance import LCSseq, Indel

# One finite representation shared by question and header.
BINS = 8192
BAG = 72
NP = 21
NF = 28
PAD = 0


def clean(x):
    return "".join(
        ch for ch in unicodedata.normalize("NFKC", x).casefold() if ch.isalnum()
    )


@lru_cache(maxsize=12000)
def glyphs(x):
    units = clean(x)
    grams = []
    for n in (2, 3, 4, 1):
        grams.extend(
            1 + (zlib.crc32(units[i : i + n].encode("utf8")) % (BINS - 1))
            for i in range(len(units) - n + 1)
        )
    if len(grams) > BAG:
        grams = [grams[k * (len(grams) - 1) // (BAG - 1)] for k in range(BAG)]
    return tuple(grams + [0] * (BAG - len(grams)))


def view(x):
    origin = []
    normalized = []
    for i, a in enumerate(x):
        for ch in clean(a):
            normalized.append(ch)
            origin.append(i)
    return "".join(normalized), origin


def windows(s):
    return set(s), {s[i : i + 2] for i in range(len(s) - 1)}


def cover(left, right):
    return len(left & right) / max(1, len(left))


def amount(n):
    return min(math.log1p(n) / 4, 1.5)


@dataclass(frozen=True)
class Situation:
    grid: list
    question: str
    indexes: list
    partials: list
    spans: list
    features: np.ndarray

    def remove(self, key):
        a, b = self.spans[key]
        return self.question[:a] + " " + self.question[b:]


def locate(rows, question):
    """Index the question by mark, so a matched fragment can be suppressed."""
    q, address = view(question)
    u, v = windows(q)
    indexes = []
    parts = []
    spans = []
    scores = []
    m = len(q)
    if not m:
        raise ValueError("The question needs some visible letters or numbers")
    for i, r in enumerate(rows):
        for j, original in enumerate(r):
            title = original.strip()
            value = clean(title)
            if not value:
                continue
            n = len(value)
            # Local match score refers to the shorter string. Measure its
            # coverage of this entire cell separately.
            align = fuzz.partial_ratio_alignment(value, q)
            a, b = align.dest_start, align.dest_end
            window = q[a:b]
            f, g = windows(value)
            match = len(window)
            shared = LCSseq.similarity(value, window)
            overlap = cover(f, u)
            consecutive = cover(g, v)
            present = value in q
            lo = address[a] if a < m else 0
            hi = address[b - 1] + 1 if b else lo
            # Identify partial words with the original spaces still present.
            isolated = int(
                (not lo or not question[lo - 1].isalnum())
                and (hi == len(question) or not question[hi].isalnum())
            )
            indexes.append((i, j))
            parts.append(value)
            spans.append((lo, hi))
            scores.append(
                (
                    amount(n),
                    int(n >= 2),
                    int(n >= 4),
                    min(1.0, n / m),
                    min(1.0, m / n),
                    align.score * 0.01,
                    shared / n,
                    shared / max(1, match),
                    int(present),
                    float(present) * amount(n),
                    shared / m,
                    int(value == q),
                    overlap,
                    consecutive,
                    isolated,
                    Indel.normalized_similarity(value, window),
                    sum(d.isdigit() for d in value) / n,
                    a / m,
                    b / m,
                    (match - shared) / max(1, match),
                    min(n - shared, 4) / 4,
                )
            )
    if not indexes:
        raise ValueError("There is no readable key")
    return Situation(
        rows,
        question,
        indexes,
        parts,
        spans,
        np.asarray(scores, np.float32).reshape(-1, NP),
    )


@lru_cache(maxsize=16000)
def style(v):
    n = max(1, len(v))
    digits = sum(d.isdigit() for d in v)
    letters = sum(d.isalpha() for d in v)
    blanks = sum(d.isspace() for d in v)
    marks = n - digits - blanks - letters if v else 0
    return (
        amount(n),
        digits / n,
        letters / n,
        blanks / n,
        marks / n,
        int(bool(letters and digits)),
        int(letters == 0 and digits > 0),
        int(not v),
    )


@dataclass(frozen=True)
class Options:
    columns: list
    question: tuple
    headings: list
    features: np.ndarray


def compare(state, key):
    row, col = state.indexes[key]
    phrase = state.remove(key)
    request = clean(phrase)
    u, v = windows(request)
    columns = []
    headings = []
    data = []
    for j, h in enumerate(state.grid[0]):
        if col == j:
            continue
        columns.append(j)
        a = clean(h)
        A, B = windows(a)
        match = LCSseq.similarity(request, a)
        labels = [style(r[j]) for r in state.grid[1:]] or [style(h)]
        avg = [sum(vs) / len(vs) for vs in zip(*labels)]
        vals = [
            amount(len(a)),
            int(a in request and a != ""),
            int(request in a and request != ""),
            cover(A, u),
            cover(B, v),
            cover(u, A),
            cover(v, B),
            match / max(1, len(request)),
            match / max(1, len(a)),
            fuzz.partial_ratio(request, a) * 0.01 if a and request else 0.0,
            amount(len(request)),
            fuzz.ratio(request, a) * 0.01,
            *style(h),
            *avg,
        ]
        headings.append(glyphs(h))
        data.append(vals)
    return Options(
        columns,
        glyphs(phrase),
        headings,
        np.asarray(data, dtype=np.float32).reshape(-1, NF),
    )
