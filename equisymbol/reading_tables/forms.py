"""A second view of dense printed shapes. Match ink, without a word list."""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image

from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio
from equisymbol.letter_parts import port
from equisymbol.paired_stream import PairedStrip

SIDE = 18
TOTAL = SIDE * SIDE


def han(c):
    return bool(c and len(c) == 1 and 0x4E00 <= ord(c) <= 0x9FFF)


def crop(ink, select=False):
    """Tighten on ink rather than on the size of the neighboring gaps."""
    ink = np.asarray(ink)
    mask = ink >= 63
    yy, xx = np.nonzero(mask)
    if not len(yy):
        return None
    a, b = yy.min(), yy.max() + 1
    left, right = xx.min(), xx.max() + 1
    if select:
        # Discard thin traces left by the next character at a cut.
        cols = mask.sum(axis=0)
        keep = np.flatnonzero(cols >= max(2, (b - a) * 0.06))
        if len(keep) and keep[0] - left >= 2:
            left = keep[0]
        if len(keep) and right - keep[-1] >= 3:
            right = keep[-1] + 1
    return ink[a:b, left:right]


def encode(ink):
    sub = Image.fromarray(ink).resize((SIDE, SIDE), Image.Resampling.BILINEAR)
    return np.asarray(sub).reshape(-1)


def vector(g):
    if min(g.width, g.height) < 10 or max(g.width, g.height) > 320:
        return None
    plane = np.frombuffer(g.rgba, dtype=np.uint8).reshape(g.height, g.width, 4)
    intensity = plane[:, :, 1].astype(np.int16)
    edge = np.concatenate(
        (intensity[:, 0], intensity[:, -1], intensity[0], intensity[-1])
    )
    paper = int(np.bincount(edge, minlength=256).argmax())
    ink = np.abs(intensity - paper)
    peak = int(ink.max())
    if peak < 44:
        return None
    aligned = crop(np.minimum(255, ink * (255.0 / peak)).astype(np.uint8), True)
    if aligned is None:
        return None
    h, w = aligned.shape
    if min(h, w) < 10 or not 0.56 <= w / h <= 1.35:
        return None
    visible = aligned >= 101
    # Reserve a second reading for complex marks. The original reader
    # handles small punctuation and simple strokes.
    if sum(np.count_nonzero(np.diff(visible, axis=i)) for i in (0, 1)) < 4.1 * (w + h):
        return None
    return encode(aligned)


def scale(matrix):
    center = matrix.astype(np.float32)
    center -= center.mean(axis=1, keepdims=True)
    center /= np.maximum(np.linalg.norm(center, axis=1, keepdims=True), 1e-6)
    return center


class Observer:
    """Return the supported printed form with the greatest shape agreement."""

    def __init__(self, code, faces, shapes):
        if (
            shapes.ndim != 2
            or shapes.shape != (len(code), TOTAL)
            or len(code) != len(faces)
            or not len(code)
        ):
            raise ValueError("Expected one reference and one face per mark")
        self.matrix = scale(shapes)
        self.code = code
        self.face = faces

    @classmethod
    def load(cls, file, pin):
        path = Path(file)
        if path.stat().st_size > 100 << 20:
            raise ValueError("Oversized optical projection")
        data = path.read_bytes()
        if sha256(data).hexdigest() != pin:
            raise ValueError("Optical projection changed")
        with np.load(BytesIO(data), allow_pickle=False) as z:
            return cls(z["code"], z["face"], z["shapes"])

    def propose(self, seq):
        slots = []
        vectors = []
        for j, g in enumerate(seq.original.cells):
            # Never reinterpret the camera's tab and newline boundaries.
            if port.meaning(seq.reading.cells[j]) in (" ", "\n", "\t"):
                continue
            f = vector(g)
            if f is not None:
                slots.append(j)
                vectors.append(f)
        result = {}
        for chunk in range(0, len(slots), 48):
            similarities = scale(np.stack(vectors[chunk : chunk + 48])) @ self.matrix.T
            for pos, values in zip(slots[chunk : chunk + 48], similarities):
                first = int(values.argmax())
                scalar = int(self.code[first])
                peak = float(values[first])
                values[self.code == scalar] = -2.0
                runner = float(values.max())
                result[pos] = (chr(scalar), peak, peak - runner, int(self.face[first]))
        return result

    @staticmethod
    def choose(seq, result, *, threshold=0.74, gap=0.035):
        cells = list(seq.reading.cells)
        changed = []
        spelling = lexicon().alphabet.spelling
        for j, (char, score, margin, face) in result.items():
            old = port.meaning(cells[j])
            if old == char or score < threshold or margin < gap:
                continue
            if (
                not han(char)
                or char not in spelling.tiles.table
                or old in (" ", "\n", "\t")
            ):
                raise ValueError("Unsupported shape substitution")
            replacement = spelling.cell(char).anonymous()
            if port.meaning(replacement) != char:
                raise ValueError("Ambiguous reading")
            cells[j] = replacement
            changed.append(dict(index=j, score=score, lead=margin, face=face))
        return PairedStrip(seq.original, Folio(tuple(cells))), dict(
            proposed=len(result), changes=changed
        )

    def apply(self, seq):
        return self.choose(seq, self.propose(seq))
