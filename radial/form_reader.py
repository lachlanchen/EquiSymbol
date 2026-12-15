"""Read a pictured question and return an inspectable stream of source glyphs.

Directory indices, addresses and drawing IDs are opaque at prediction time.
Display strings, byte-token alignments and source links belong to the viewer.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Callable

import numpy as np

from . import form_ink as ink, form_order as order
from .stream_folio import Folio


@dataclass(frozen=True)
class Board:
    """Every page has the same pictured labels. A drawing address may be empty."""

    keys: tuple[bytes, ...]
    rows: tuple[tuple[str | None, ...], ...]
    directory: ink.Directory

    def __post_init__(self):
        order.orient(self.keys)
        if any(len(g) != 1024 or not any(g) for g in self.keys):
            raise ValueError("Six nonempty title cells")
        if not self.rows or any(len(row) != 6 for row in self.rows):
            raise ValueError("Incomplete page")
        if max(self.directory.values.values(), default=-1) >= len(self.rows):
            raise ValueError("No such entry")

    def shuffle(self, perm):
        if sorted(perm) != list(range(6)):
            raise ValueError("Not a permutation")
        return Board(
            tuple(self.keys[i] for i in perm),
            tuple(tuple(row[i] for i in perm) for row in self.rows),
            self.directory,
        )

    def replace(self, row, slot, value):
        if not value or self.rows[row][slot] is None:
            raise ValueError("Must replace an occupied slot")
        return Board(
            self.keys,
            tuple(
                (r if i != row else r[:slot] + (value,) + r[slot + 1 :]) for i, r in enumerate(self.rows)
            ),
            self.directory,
        )

    def at(self, i):
        if i is None:
            return (None,) * 6
        if not 0 <= i < len(self.rows):
            raise ValueError("No such entry")
        return self.rows[i]

    def occupancy(self, i, index):
        values = self.at(i)
        return tuple(values[j] is not None for j in index)


def layout(entries, face=0, also=(), header_face=None):
    kg = tuple(ink.print_cell(c, face if header_face is None else header_face) for c in ink.TITLES)
    rows = tuple(tuple(x["addresses"]) for x in entries)
    deck = []
    for ix, x in enumerate(entries):
        for c in (x["head"], *x.get("aliases", ())):
            for f in (face, *also):
                try:
                    g = ink.print_cell(c, f)
                except ValueError:
                    continue
                deck.append((ix, g))
    return Board(kg, rows, ink.Directory(deck))


def public_entries(edition):
    files = edition["files"]
    entries = []
    for record in edition["entries"]:
        art = []
        for stage in ink.NAMES:
            idx = record["slots"].get(stage)
            if idx is None:
                art.append(None)
                continue
            stamp = files[idx]
            if stamp["head"] != record["head"] or stamp["stage"] != stage:
                raise ValueError("Changed image address")
            art.append(stamp["png"])
        entries.append(dict(record, addresses=art))
    return entries


@dataclass(frozen=True)
class Answer:
    position: int
    row: int | None
    addresses: tuple[int, ...]
    stop: bool
    shortcut: bool | None

    def return_stream(self, board, query, picture: Callable[[str], bytes]):
        # Return the actual question picture. A missing heading has no book content.
        cells = [query.cells[self.position].anonymous()]
        if self.row is not None:
            for step in self.addresses:
                cells.append(ink.as_glyph(board.keys[step]))
                payload = board.rows[self.row][step]
                if payload is not None:
                    raw = picture(payload)
                    if sha256(raw).hexdigest() != payload:
                        raise ValueError("Wrong response bytes")
                    cells.append(ink.addressed_picture(raw))
        return Folio(tuple(cells))

    def items(self, board):
        return [board.rows[self.row][j] for j in self.addresses] if self.row is not None else []


def readout(index, pos, row, scores, *, legal=True, check=False):
    logs = order.log_probs(scores)
    if legal:
        selected, fast = order.solve(logs)
        if check and selected != order.exhaustive(logs)[0]:
            raise ArithmeticError("Early exit differed from the constrained MAP")
    else:
        selected = order.greedy(logs)
        fast = None
    return Answer(pos, row, tuple(selected.addresses(index)), selected.stop, fast)


def baseline(board, cells, chronological):
    pos, row = board.directory.first(cells)
    want = tuple(i for i in chronological if board.at(row)[i] is not None)
    return Answer(0 if pos is None else pos, row, want, True, None)


def checked(path, pin):
    data = Path(path).read_bytes()
    if not pin or sha256(data).hexdigest() != pin:
        raise ValueError("Invalid receipt or asset " + str(path))
    return data


class Reader:
    def __init__(self, model, device="cpu"):
        self.model = model.eval().requires_grad_(False).to(device)
        self.device = device

    @classmethod
    def load(cls, path, receipt, device="cpu"):
        from .form_selector import Selector
        from safetensors.torch import load

        directory = Path(path)
        meta = json.loads(checked(directory / "fit.json", receipt))
        if meta["updates"] != meta["steps_saved"] or meta["learned"] != 476098:
            raise ValueError("Wrong state")
        params = load(checked(directory / "reader.safetensors", meta["reader"]))
        model = Selector()
        model.load_state_dict(params, strict=True)
        return cls(model, device)

    def tensor(self, array):
        import torch

        return torch.as_tensor(array, device=self.device)

    def encode(self, questions):
        import torch
        from .form_selector import average_ink

        lengths = [len(s) for s in questions]
        if not lengths or min(lengths) < 1 or max(lengths) > ink.MAXLEN:
            raise ValueError("Invalid input lengths")
        data = np.zeros((len(lengths), max(lengths), 32, 32), dtype=np.uint8)
        for i, cells in enumerate(questions):
            data[i, : len(cells)] = ink.stack(cells)
        with torch.inference_mode():
            scores, state = self.model.read(average_ink(self.tensor(data)), self.tensor(lengths))
        return scores.cpu().numpy(), state

    def select(self, board, questions):
        scores, state = self.encode(questions)
        proposals = scores.argmax(-1).tolist()
        lookup = [
            board.directory.find(cells[position])
            for cells, position in zip(questions, proposals, strict=True)
        ]
        return proposals, lookup, scores, state

    def compose(self, board, rows, state):
        import torch
        from .form_selector import average_ink

        index = order.orient(board.keys)
        headers = ink.stack([board.keys[j] for j in index]).copy()
        occupancy = [board.occupancy(i, index) for i in rows]
        with torch.inference_mode():
            s = self.model.plan(state, average_ink(self.tensor(headers)), self.tensor(occupancy))
        return index, s.cpu().numpy()

    def predict(self, board, query, *, legal=True):
        p, rows, _, latent = self.select(board, [ink.cells(query)])
        index, s = self.compose(board, rows, latent)
        return readout(index, p[0], rows[0], s[0], legal=legal)
