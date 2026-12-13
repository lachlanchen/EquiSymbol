"""Two visible streams, optional reversible spelling and local, nameless shape equality.

No coordinates, OCR hints, font IDs or labels enter these tensors. Physical slots are
question first for comparison. The native language model reads evidence first.
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import numpy as np

from .stream_codec import START, USER, PICTURE, READ, END, GLYPH
from .stream_folio import Folio
from .stream_spot import ink

CELLS = 960
WORDS = 1024
INTERVAL = 96
SENTINEL = "\ufffc"


@dataclass(frozen=True)
class Query:
    words: np.ndarray
    visual: np.ndarray
    question: int


class Palette:
    """Numbers only retrieve intensities and support equality. Zero denotes padding."""

    def __init__(self, joint):
        self.joint = joint
        self.rows = [None]
        self.marks = {}
        self.identities = [None]
        self.vectors = [np.zeros(256, dtype=np.int16)]

    def add(self, g):
        key = (g.width, g.height, g.rgba)
        i = self.marks.get(key)
        if i is None:
            i = len(self.rows)
            if i >= 65536:
                raise ValueError("Palette capacity")
            self.rows.append(g.anonymous())
            self.marks[key] = i
            self.identities.append(self.joint.known(g))
            self.vectors.append(np.round(ink(g) * 1020).astype(np.int16))
        return i

    def encode(self, stream):
        if not isinstance(stream, Folio) or not len(stream):
            raise ValueError("A nonempty visible stream is required")
        return tuple(self.add(g) for g in stream.cells)

    def table(self):
        shown = np.array([c is not None for c in self.identities], np.int16)
        return np.column_stack([shown, np.stack(self.vectors)])


def spelling(codec):
    # Take only the LAST piece covering each character. This is distinct
    # from using the offset of the FIRST byte of a split character.
    @lru_cache(maxsize=16384)
    def alignment(text):
        piece = codec.project(text)
        ids = piece.ids
        alignment = []
        k = 0
        for j, (a, b) in enumerate(piece.spans):
            end = piece.spans[j + 1][0] if j + 1 < len(ids) else b
            for i in range(k, end):
                alignment.append((j, min(i - a, 255) + 256 * min(b - 1 - i, 255)))
            k = end
        assert k == len(text) and len(alignment) == len(text)
        return ids, tuple(alignment)

    return alignment


def as_query(align, inventory, question, source=()):
    """Represent any mixture directly. A missing second stream means a title enquiry."""
    if not question or len(question) + len(source) > CELLS:
        raise ValueError("Supply 1 through 960 input cells without truncation")
    cells = tuple(question) + tuple(source)
    if min(cells) <= 0 or max(cells) >= len(inventory.identities):
        raise ValueError("Unknown slot")
    words = [START]

    def append(addresses, role):
        result = []
        words.append(role)
        run = []

        def flush():
            if run:
                ids, locations = align("".join(run))
                k = len(words)
                result.extend((k + j, off) for j, off in locations)
                words.extend(ids)
                run.clear()

        for address in addresses:
            letter = inventory.identities[address]
            if letter is None:
                flush()
                result.append((len(words), 0))
                words.append(GLYPH)
            else:
                run.append(letter)
        flush()
        words.append(END)
        assert len(addresses) == len(result)
        return result

    a = append(source, PICTURE) if source else []
    b = append(question, USER)
    if not source:
        words.append(READ)
    if len(words) > WORDS:
        raise ValueError("Language input exceeds 1,024 pieces")
    matrix = np.empty((len(cells), 3), dtype="<u2")
    matrix[:, 0] = cells
    matrix[:, 1:] = b + a
    return Query(np.array(words, dtype="<u2"), matrix, len(question))


def intervals(sequence, target, offset=0):
    """Every occurrence including overlapping matches. Index is start * 96 + length - 1."""
    if not 0 < len(target) <= INTERVAL or offset < 0 or offset + len(sequence) > CELLS:
        raise ValueError("Unsupported interval")
    body = "".join(map(chr, sequence))
    word = "".join(map(chr, target))
    i = body.find(word)
    matches = []
    while i >= 0:
        matches.append((offset + i) * INTERVAL + len(target) - 1)
        i = body.find(word, i + 1)
    return np.asarray(matches, dtype="<u4")
