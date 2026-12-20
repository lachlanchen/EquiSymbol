"""A resolution-independent intake for a single picture of print.

A large camera image is read through the *same* visual samples as the original.
Unmodified live turns can also expose the original source regions on demand.
An edit deliberately becomes a new document with its own coordinate system.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

from . import ink, intake, paper_view as paper, print_page, prompt, reading


@dataclass(frozen=True)
class Original:
    """Lazy source stream: an overview does not inflate a whole photo."""

    view: paper.Sheet = field(repr=False)

    def __len__(self):
        return len(self.view.boxes)

    def take(self, positions):
        if not isinstance(positions, range) or positions.step != 1:
            raise ValueError("Choose consecutive source positions")
        return self.view.take(positions.start, positions.stop).glyphs


@dataclass(frozen=True)
class LinkedPage(print_page.MeasuredPage):
    source: Original = field(repr=False, compare=False)


def attach(view):
    """Keep the original on the live measured page only. The model reads its normal stream."""
    current = view.stream.page
    if not isinstance(current, print_page.MeasuredPage):
        raise ValueError("Expected a full measured view")
    item = LinkedPage(
        current.paper, current.words, current.places, current.scan, Original(view)
    )
    return reading.take(item)


def take(value, model, camera, *, page=False):
    if isinstance(value, paper.Sheet):
        return attach(value)
    if isinstance(value, bytes) and isinstance(camera, print_page.Camera):
        with intake._open(value) as pic:
            large = pic.width * pic.height > 8_000_000 or max(pic.size) > 8192
        if large:
            reader = SimpleNamespace(camera=camera, model=model)
            return attach(
                paper.view(
                    reader,
                    value,
                    adaptive=False,
                    budget=prompt.PAGE if page else prompt.ASK,
                )
            )
    return intake.take(value, model, camera, page=page)


def linked(item):
    doc = getattr(item, "page", None)
    return doc.source if isinstance(doc, LinkedPage) else None


def original(item, box):
    """Read the original photographic bounds under a box in the model view."""
    from radial.stream_folio import Glyph, Folio

    source = linked(item)
    if source is None:
        raise ValueError("There is no retained high-resolution source")
    view = source.view
    rect = view.coordinates(box)
    if paper.area(rect) > ink.MAX_PIXELS:
        raise ValueError("Use a smaller region")
    photo = paper.decode(view.original)
    return reading.channel(Folio((Glyph.from_image(photo.crop(rect)),)))
