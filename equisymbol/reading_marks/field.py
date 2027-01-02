"""Bidirectional reading over known glyphs and local crops in one interval space."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from radial.stream_attention_transfer import positions
from radial.stream_folio import Glyph
from radial.stream_selection_input import INTERVAL
from equisymbol.letter_parts.port import meaning
from equisymbol.open_reading.observations import local_ink, tiles
from equisymbol.phrase_reader import Field
from equisymbol.phrase_runs import LIMIT, Lexicon


class TooWide(ValueError):
    """Incomplete evidence must not be silently clipped."""


@lru_cache(maxsize=32768)
def name(w, h, rgba):
    return meaning(Glyph(w, h, rgba))


def spell(tape):
    return "".join(
        name(g.width, g.height, g.rgba) or "\ufffc" for g in tape.reading.cells
    )


def region(lo, hi):
    if (
        not isinstance(lo, int)
        or isinstance(lo, bool)
        or not isinstance(hi, int)
        or isinstance(hi, bool)
        or not 0 <= lo < hi
        or hi - lo > INTERVAL
    ):
        raise TooWide("A valid interval must contain 1 to 96 marks")
    return INTERVAL * lo + (hi - lo - 1)


def cut(address, question, page):
    start, width = divmod(int(address), INTERVAL)
    start -= question
    end = start + width + 1
    if not 0 <= start < end <= page:
        raise ValueError("The selected location is outside the page")
    return start, end


def layout(keys, q, cells):
    """Equal crops can match inside this request without becoming permanent IDs."""
    index = keys.astype(np.int32)
    ids = {}
    for j in np.flatnonzero(index == 0):
        g = cells[j]
        index[j] = ids.setdefault((g.width, g.height, g.rgba), len(ids) + 65536)
    return positions(index, q)


def sample(glyph):
    view = glyph.visual(32).convert("L")
    return 255 - np.asarray(view, dtype="u1")


@dataclass
class Row:
    q: int
    p: int
    keys: np.ndarray
    words: np.ndarray
    owners: np.ndarray
    geometry: np.ndarray
    unknown: np.ndarray


class Input:
    def __init__(self, grid, trie):
        self.codes = grid.codes
        self.known = local_ink(tiles(grid))
        self.vocabulary = Lexicon(trie["keys"], trie["scores"])

    def encode(self, page, question):
        p, q = len(page), len(question)
        if min(p, q) < 1 or p + q > LIMIT:
            raise TooWide("Use a question and page of at most 960 marks together")
        cells = question.reading.cells + page.reading.cells
        keys = np.fromiter(
            (self.codes.get(name(g.width, g.height, g.rgba), 0) for g in cells),
            dtype="u2",
        )
        if len(keys) != p + q:
            raise ValueError("A cell must supply one physical position")
        blocks = self.vocabulary.group(keys, np.array([[q, p]], "u2"))
        width = int(blocks.lengths[0])
        unknown = np.asarray(
            [sample(cells[i]) for i in np.flatnonzero(keys == 0)], dtype="u1"
        ).reshape(-1, 32, 32)
        return Row(
            q,
            p,
            keys,
            blocks.words[0, :width].copy(),
            blocks.owners,
            layout(keys, q, cells),
            unknown,
        )

    def batch(self, rows, device="cpu"):
        cols = max(x.q + x.p for x in rows)
        runs = max(len(x.words) for x in rows)
        n = len(rows)
        size = np.empty((n, 2), "i8")
        tokens = np.full((n, runs), 1, "i4")
        owners = np.zeros((n, cols), "i4")
        geometry = np.zeros((n, cols, 18), "u1")
        views = np.zeros((n, cols, 384), "f4")
        for i, r in enumerate(rows):
            count = r.q + r.p
            size[i] = [r.q, r.p]
            tokens[i, : len(r.words)] = r.words
            owners[i, :count] = r.owners
            geometry[i, :count] = r.geometry
            views[i, :count] = self.known[r.keys]
            if len(r.unknown):
                views[i, np.flatnonzero(r.keys == 0)] = local_ink(r.unknown)

        def send(a):
            return torch.from_numpy(a).to(device)

        return Field(
            send(tokens),
            send(owners),
            send(views),
            send(geometry).float().mul_(1 / 255),
            send(size),
        )
