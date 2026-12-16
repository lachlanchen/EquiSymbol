"""Expose detected line changes as visual events without transcribing the page."""

from __future__ import annotations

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
    previous = None
    proposal = tape if view == "cuts" else reading.working
    mark = Glyph.from_image(Image.fromarray(special()["\n"]))
    identity = Folio((mark,)).fingerprint
    for part in tape.doc.index:
        row = part.get("line")
        if part.get("kind") != "image" or not isinstance(row, int) or isinstance(row, bool) or row < 0:
            raise ValueError("Missing measured line")
        left, right = part["start"], part["stop"]
        if previous is not None and previous != row:
            if previous > row:
                raise ValueError("Unordered measured lines")
            at = len(original)
            index.append(
                dict(kind="layout", start=at, stop=at + 1, between=(previous, row), visual=identity)
            )
            original.append(mark)
            working.append(mark)
            hits.append(None)
        previous = row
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
