"""Keep original and canonical ink on a shared, editable intermediate stream.

The reader consumes only measurements of pictures, geometry, and repeats. The
optional spelling receiver accepts only the committed visible stream. A missing
symbol keeps its scan rectangle even when there is no spelling.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import struct

import numpy as np
import torch
from radial.ilm.paper import BookInput
from radial.stream_attention_transfer import positions
from radial.stream_field import walsh
from radial.stream_folio import Folio, Glyph
from . import scan_pixels as px
from .scan_intervals import Windows


SPACE = 1
MISSING = 96
DIM = 5
NAMES = " " + px.ALPHABET
UNKNOWN = "\ufffc"


def pixels(g):
    return (g.width, g.height, g.rgba)


def glyph(ink, box):
    x, y, r, d = map(int, box)
    if x < 0 or y < 0 or x >= r or y >= d or r > ink.shape[1] or d > ink.shape[0]:
        raise ValueError("Original box expected")
    image = 255 - ink[y:d, x:r]
    raw = np.empty((*image.shape, 4), np.uint8)
    raw[:, :, :3] = image[:, :, None]
    raw[:, :, 3] = 255
    return Glyph(r - x, d - y, raw.tobytes())


def signature(tape):
    state = sha256()
    for cell in tape:
        state.update(struct.pack(">II", cell.width, cell.height))
        state.update(cell.rgba)
    return state.hexdigest()


@lru_cache(maxsize=1)
def atlas():
    x = BookInput("trained").stream(NAMES).blind()
    if len({pixels(g) for g in x.cells}) != 95:
        raise ValueError("Ambiguous visual alphabet")
    return x.cells


@lru_cache(maxsize=1)
def directions():
    # Reserve address 95 for a picture with no known spelling.
    grid = walsh(torch.eye(128, dtype=torch.float64)[:96])
    return torch.where(grid > 0, 1, -1).to(torch.int8)


def project(tape, *, unknown=()):
    """Assign a code by visible pixels. Unrecognized ink has an explicit code."""
    index = {pixels(g): i for i, g in enumerate(atlas())}
    blank = set(unknown)
    rows = [index.get(pixels(g), 95) if k not in blank else 95 for k, g in enumerate(tape)]
    return directions()[torch.as_tensor(rows, dtype=torch.long)]


def terminal(stream):
    """Decode a Walsh packet. Accept up to 31 sign errors at each position."""
    if stream.ndim != 2 or stream.shape[1] != 128 or not ((stream == 1) | (stream == -1)).all():
        raise ValueError("One signed 128-bit equal-distance code per glyph")
    score = stream.to(device="cpu", dtype=torch.float32) @ directions().float().T
    values, rows = score.max(-1)
    # Hamming distance = (128 - inner product)/2 in this alphabet.
    ids = torch.where(values > 64, rows, 95).tolist()
    return "".join((NAMES + UNKNOWN)[i] for i in ids)


def picture_query(value):
    """Typed text, a token-preserving Tape, or a folio of intervened images."""
    cells = BookInput("trained").stream(value).blind().cells
    if not cells:
        raise ValueError("Need a question")
    return cells


class Table:
    """First-appearance keying of visual geometry. No supplied character IDs."""

    def __init__(self):
        self.photos = list(atlas()) + [None]
        self.keys = {pixels(c): i + 1 for i, c in enumerate(atlas())}

    def query(self, cells, *, allow_new=True):
        keys = []
        for c in cells:
            raw = pixels(c)
            if raw not in self.keys:
                if not allow_new:
                    raise ValueError("Cannot fit new table entries")
                self.photos.append(c)
                self.keys[raw] = len(self.photos)
            keys.append(self.keys[raw])
        return np.asarray(keys, dtype=np.int32)

    def bank(self, reader):
        from .context_reader import optical

        cells = list(self.photos)
        cells[MISSING - 1] = cells[0]
        obs = optical(reader.eye, cells)
        blank = torch.zeros((1, 384), dtype=obs.dtype)
        full = torch.cat([blank, obs])
        full[MISSING].zero_()
        return full.to(reader.device)


@dataclass(frozen=True)
class Document:
    """One geometry row and original word link per glyph. Positions are zero-based."""

    keys: np.ndarray
    measures: np.ndarray
    locations: np.ndarray
    word: np.ndarray

    def __post_init__(self):
        n = len(self.keys)
        if (
            self.keys.ndim != 1
            or self.measures.shape != (n, DIM)
            or self.word.shape != (n,)
            or self.locations.shape != (n, 4)
            or self.keys.dtype.kind not in "iu"
            or self.measures.dtype != np.int8
            or (self.keys < 1).any()
            or (self.keys > MISSING).any()
        ):
            raise ValueError("Damaged physical page")

    def __len__(self):
        return len(self.keys)

    def quote(self, ink, begin, end):
        if not 0 <= begin < end <= len(self):
            raise ValueError("Answer outside scan")
        originals = []
        selected = []
        unknown = []
        for j in range(begin, end):
            k = int(self.keys[j])
            actual = atlas()[0] if k == SPACE else glyph(ink, self.locations[j])
            if k == MISSING:
                unknown.append(j - begin)
            originals.append(actual)
            selected.append(actual if k == MISSING else atlas()[k - 1])
        raw = Folio(tuple(originals)).strip_labels()
        committed = Folio(tuple(selected)).strip_labels()
        codes = project(committed.cells, unknown=unknown)
        spelling = terminal(codes)
        return dict(
            original=raw,
            visual=committed,
            codes=codes,
            text=spelling,
            locations=self.locations[begin:end].tolist(),
            word=self.word[begin:end].tolist(),
            unknown=unknown,
        )

    def support_view(self):
        """For the separate offline credit computation only."""
        names = "~" + NAMES + UNKNOWN
        return "".join(names[i] for i in self.keys)


def document(words, shape):
    """An unlabelled scan. Preserve one original visual field for every undecoded word."""
    height, width = shape
    if min(height, width) < 1:
        raise ValueError("Missing canvas")
    n = len(words.boxes)
    runs = words.runs
    counts = np.diff(words.boundaries)
    no_reading = counts == 0
    length = np.maximum(1, counts)
    tops = np.cumsum(length + 1) - length - 1
    size = int(length.sum() + max(0, n - 1))
    targets = np.ones(size, np.int32)
    place = np.zeros((size, 4), np.int32)
    parent = np.full(size, -1, np.int32)
    conf = np.zeros(size, np.float32)
    if n:
        gaps = tops[1:] - 1
        conf[gaps] = 1.0
        missing = tops[no_reading]
        targets[missing] = MISSING
        place[missing] = words.boxes[no_reading]
        parent[missing] = np.flatnonzero(no_reading)
        if len(runs):
            row = runs[:, 0]
            pos = tops[row] + np.arange(len(runs)) - words.boundaries[row]
            targets[pos] = runs[:, 3] + 1
            place[pos] = words.locations
            parent[pos] = row
            conf[pos] = words.probabilities
    geo = np.zeros((size, DIM), np.float64)
    if n:
        b = words.boxes.astype(np.float64)
        h = b[:, 3] - b[:, 1]
        if (h <= 0).any():
            raise ValueError("Invalid word geometry")
        space = np.where(np.diff(words.lines) == 0, (b[1:, 0] - b[:-1, 2]) / h[1:], 4.0)
        gap = np.clip(np.r_[4.0, space] / 4, -1, 1)
        idx = np.maximum(parent, 0)
        geo[:, 0] = (place[:, 0] + place[:, 2]) / width - 1
        geo[:, 1] = (place[:, 1] + place[:, 3]) / height - 1
        geo[:, 2] = np.log2(h / np.median(h))[idx] * 0.5
        geo[tops, 3] = gap
        geo[:, 4] = conf
        geo[parent < 0] = 0.0
    return Document(targets, np.rint(127 * geo.clip(-1, 1)).astype(np.int8), place, parent)


def fields(query, where, *, erased=False):
    """One iteration per visible window. Erasure never leaves a shared run."""
    plan = Windows(len(query), len(where))
    for start, end in plan:
        stack = np.concatenate([query, where.keys[start:end]])
        marks = positions(stack, len(query))
        if erased:
            stack[: len(query)] = 0
            marks[:, 8:] = 0
        loc = np.zeros((len(stack), DIM), np.int8)
        loc[len(query) :] = where.measures[start:end]
        yield stack, marks, loc, (len(query), end - start), start, plan.count
