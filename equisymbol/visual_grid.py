"""Arrange physical marks on an equally addressed product table.

The inherited 95+blank frame law stays in place. The 96th nonblank action
is refined into one alphabet, including an unregistered observation.
"""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from radial.ilm.tokens import lexicon
from radial.stream_folio import Glyph
from . import line_alphabet as base

ROWS = 128
COLS = 64
N = ROWS * COLS
EXT = base.UNREGISTERED
SIZE = EXT + N
VER = "EquiSymbol/VisualGrid/1"


def key(cell):
    return sha256(cell.rgba).hexdigest()


def partition(values, levels):
    """Split the most variable coordinate. Stable initial rank breaks equalities."""
    if values.ndim != 2 or len(values) != 1 << levels or levels < 1:
        raise ValueError("Use a full binary tree")
    x = np.asarray(values, dtype=np.int64)
    first = np.arange(len(values))
    out = np.empty_like(first)

    def assign(ids, level, row, col):
        if level == levels:
            out[ids[0]] = (row << (levels // 2)) | col
            return
        y = x[ids]
        spread = len(ids) * (y * y).sum(0) - y.sum(0) ** 2
        axis = int(spread.argmax())
        order = ids[np.lexsort((ids, y[:, axis]))]
        for bit, half in enumerate(np.split(order, 2)):
            if level % 2:
                assign(half, level + 1, row, col * 2 + bit)
            else:
                assign(half, level + 1, row * 2 + bit, col)

    assign(first, 0, 0, 0)
    return out


def slots(chars):
    if len(set(chars)) != N - 1 or len(chars) != N - 1:
        raise ValueError("Expected one literal position")
    codec = lexicon()
    ranking = {"": None}
    latin = base.codes()
    for c in chars:
        if len(c) != 1 or c in latin or c not in codec.alphabet.spelling.tiles.table:
            raise ValueError("Expected a new glyph with an original optical tile")
        cell = codec.alphabet.spelling.cell(c)
        if codec.known(cell) != c or key(cell) in ranking:
            raise ValueError("Unreadable or duplicate visual address")
        ranking[key(cell)] = c
    order = sorted(ranking)
    data = np.zeros((N, 16 * 16), dtype=np.int64)
    for i, sign in enumerate(order[1:], 1):
        cell = codec.alphabet.spelling.cell(ranking[sign])
        x = 255 - np.frombuffer(cell.rgba, dtype=np.uint8).reshape(32, 32, 4)[..., 0]
        data[i] = x.reshape(16, 2, 16, 2).sum((1, 3)).ravel()
    address = partition(data, 13)
    if not np.array_equal(np.sort(address), np.arange(N)):
        raise ArithmeticError("Incomplete grid")
    values = [None] * N
    for k, j in zip(order, address, strict=True):
        if k:
            values[j] = [ranking[k], k]
    return dict(format=VER, latin=base.alphabet_sha(), size=[ROWS, COLS], table=values)


@dataclass(frozen=True)
class Grid:
    # index 0 is a blank frame. A missing value in the extension carries a crop.
    keys: tuple
    glyphs: tuple
    codes: dict
    escape: int

    @classmethod
    def create(cls, description):
        table = description["table"]
        if (
            description["format"] != VER
            or len(table) != N
            or table.count(None) != 1
            or description["latin"] != base.alphabet_sha()
            or description["size"] != [ROWS, COLS]
        ):
            raise ValueError("Wrong extension")
        chars = [None] + [v[1] for v in base.glyphs()]
        views = [None] + [v[2].anonymous() for v in base.glyphs()]
        known = {key(g) for g in views[1:]}
        model = lexicon()
        for row in table:
            if row is None:
                chars.append(None)
                views.append(None)
                continue
            label, claim = row
            g = model.alphabet.spelling.cell(label)
            if (
                not isinstance(g, Glyph)
                or claim in known
                or key(g) != claim
                or model.known(g) != label
            ):
                raise ValueError("Invalid shape")
            known.add(claim)
            chars.append(label)
            views.append(g.anonymous())
        mapping = {s: i for i, s in enumerate(chars) if s is not None}
        if len(mapping) != SIZE - 2:
            raise ValueError("Alias")
        return cls(tuple(chars), tuple(views), mapping, EXT + table.index(None))

    @classmethod
    def load(cls, path, digest):
        data = Path(path).read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError("Wrong visual grid")
        return cls.create(json.loads(data))
