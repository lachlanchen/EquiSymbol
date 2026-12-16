"""Expose detected line changes as visual events without transcribing the page."""

from __future__ import annotations

from dataclasses import dataclass
from math import comb
from PIL import Image
from radial.ilm.language import Glyph, Folio, Tape
from radial.stream_raster import special
from radial.stream_scroll_input import Document
from .lines import Reading, _packed
from .scene import Scene
from .vision import VisualInput

VIEWS = ("flat", "lines", "cuts")


def _view(view):
    if view not in VIEWS:
        raise ValueError("Choose flat, lines or cuts")
    return view


def _rows(reading):
    if not isinstance(reading, Reading):
        raise TypeError("Give the line reader's original observation")
    previous = None
    for part in reading.original.doc.index:
        row = part.get("line")
        if part.get("kind") != "image" or not isinstance(row, int) or isinstance(row, bool) or row < 0:
            raise ValueError("Missing measured line")
        if previous is not None and previous > row:
            raise ValueError("Unordered measured lines")
        yield previous, row, part
        previous = row


def paragraph(reading: Reading, *, view="lines") -> Scene:
    """Keep the measured order, introducing a visual return at each row change.

    The source of a return is layout. Its index entry has no rectangle or
    optical slot. All other addresses still point to their original boxes.
    'cuts' bypasses glyph substitution. 'flat' uses the existing joined view.
    """
    _view(view)
    if not isinstance(reading, Reading):
        raise TypeError("Give the line reader's original observation")
    tape = reading.original
    if view == "flat":
        return Scene(tape, reading.working, reading.hits)
    original = []
    working = []
    hits = []
    index = []
    proposal = tape if view == "cuts" else reading.working
    mark = Glyph.from_image(Image.fromarray(special()["\n"]))
    identity = Folio((mark,)).fingerprint
    for previous, row, part in _rows(reading):
        left, right = part["start"], part["stop"]
        if previous is not None and previous != row:
            at = len(original)
            index.append(
                dict(kind="layout", start=at, stop=at + 1, between=(previous, row), visual=identity)
            )
            original.append(mark)
            working.append(mark)
            hits.append(None)
        at = len(original)
        original.extend(tape.cells[left:right])
        working.extend(proposal.cells[left:right])
        hits.extend(reading.hits[left:right] if view == "lines" else (None,) * (right - left))
        index.append(dict(part, start=at, stop=len(original)))
    if len(original) == len(tape):
        return Scene(tape, _packed(proposal.cells), tuple(hits))
    measured = Tape(Document(tuple(original), tuple(index), (None,) * len(original)))
    # Working views have no locations, labels or line numbers.
    return Scene(measured, _packed(tuple(working)), tuple(hits))


@dataclass(frozen=True)
class Breaks:
    """How many line layouts are distinguishable with these fixed cells?

    Positions refer to the payload before adding the layout marks. The
    returned integers can be large. Keep them binary for very long pages.
    """

    cells: int
    before: tuple[int, ...]
    interior_returns: tuple[int, ...]
    possible_streams: int
    layouts_for_observation: int

    @property
    def separates_all(self):
        return self.possible_streams == 1 << (self.cells - 1)


def measure_breaks(reading: Reading, *, view="lines") -> Breaks:
    """Count layouts giving exactly the observed anonymous stream.

    Runs of k-1 literal interior returns bring k boundary choices together.
    Only the number of breaks in such a group survives in the visible tape.
    """
    _view(view)
    cuts = tuple(part["start"] for prev, row, part in _rows(reading) if prev is not None and prev != row)
    mark = Glyph.from_image(Image.fromarray(special()["\n"]))
    payload = reading.original if view == "cuts" else reading.working
    n = len(payload)
    held = tuple(i for i in range(1, n - 1) if payload.cells[i] == mark)
    if view == "flat":
        return Breaks(n, cuts, held, 1, 1 << (n - 1))
    joins = set(held)
    active = set(cuts)
    count = alternatives = 1
    size = filled = 0
    for i in range(1, n):
        size += 1
        filled += i in active
        if i not in joins:
            count *= size + 1
            alternatives *= comb(size, filled)
            size = filled = 0
    return Breaks(n, cuts, held, count, alternatives)


class LineInput(VisualInput):
    """Apply a layout policy to measured images in any input position.

    The default assumes hard line breaks. For soft-wrapped prose use an
    explicit flat comparison. A framed stream or earlier scene is unchanged.
    """

    def __init__(self, *, view="lines", **kwargs):
        self.view_of_lines = _view(view)
        if view == "cuts":
            kwargs.setdefault("match", False)
        super().__init__(**kwargs)

    def separate(self, raw):
        measured = super().separate(raw)
        if isinstance(measured, Reading):
            return paragraph(measured, view=self.view_of_lines)
        return measured
