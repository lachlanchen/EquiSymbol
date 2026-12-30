"""Strip optional labels before indexing. Run boundaries and case come from displayed shapes.

A registered keyboard shape and a photo's proposed shape meet only through
their pixels. The unsigned digest represents an equality key. The hash used
in the small learned embedding is separate and deliberately many-to-one.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from string import ascii_lowercase, ascii_uppercase, digits, punctuation
from struct import pack

from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph


@lru_cache(maxsize=8192)
def _key(width, height, rgba):
    return sha256(pack("<II", width, height) + rgba).digest()


def key(cell):
    return _key(cell.width, cell.height, cell.rgba)


@lru_cache(maxsize=8192)
def _draw(char):
    src = lexicon().alphabet.spelling.cell(char)
    return Glyph(src.width, src.height, src.rgba)


def paint(text):
    if not isinstance(text, str) or not 1 <= len(text) <= 4096:
        raise ValueError("Use 1 to 4,096 marks")
    return Folio(tuple(map(_draw, text)))


@lru_cache(maxsize=1)
def alphabet():
    def marks(s):
        return tuple(map(key, paint(s).cells))

    upper = marks(ascii_uppercase)
    lower = marks(ascii_lowercase)
    numbers = marks(digits)
    punct = marks(punctuation)
    blank = marks(" ")[0]
    if len({*upper, *lower, *numbers, *punct, blank}) != 95:
        raise ValueError("Expected 95 different printed keys")
    # Include common punctuation only where the actual mark has a distinct image.
    more = set(marks("–—‘’“”…·−•。")) - set(upper + lower + numbers)
    return (
        dict(zip(upper, lower, strict=True)),
        frozenset(numbers),
        frozenset({*punct, *more}),
        blank,
    )


@dataclass(frozen=True, slots=True)
class Terms:
    marks: int
    words: tuple[bytes, ...]
    counts: Counter
    pairs: Counter
    grams: Counter
    numbers: int
    capitals: int
    punctuation: int
    spaces: int

    @property
    def n(self):
        return len(self.words)


def measure(field):
    """Count word images, successive pairs and within-word triples. Ignore metadata."""
    if not isinstance(field, Folio) or not 1 <= len(field) <= 4096:
        raise ValueError("Pass one bounded visual field")
    upper, numbers, breaks, blank = alphabet()
    words = []
    grams = Counter()
    n = c = p = b = 0
    run = []

    def flush():
        if not run:
            return
        words.append(b"".join(run))
        if len(run) > 2:
            grams.update(a + d + e for a, d, e in zip(run, run[1:], run[2:]))
        run.clear()

    for g in field.cells:
        k = key(g)
        if k == blank:
            b += 1
            flush()
        elif k in breaks:
            p += 1
            flush()
        else:
            n += k in numbers
            c += k in upper
            run.append(upper.get(k, k))
    flush()
    pairs = Counter(zip(words, words[1:]))
    return Terms(len(field), tuple(words), Counter(words), pairs, grams, n, c, p, b)


def stamp(field):
    if not isinstance(field, Folio) or not len(field):
        raise ValueError("Missing marks")
    return sha256(b"".join(map(key, field.cells))).hexdigest()
