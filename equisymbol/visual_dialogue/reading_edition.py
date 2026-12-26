"""Read and write page-local signs without a Unicode fallback.

The selection of a sheet is independent of any answer. A slot means one
lossless rectangle on that sheet. The observed picture determines feedback.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from time import monotonic
from typing import Any


from radial.stream_folio import png
from . import (
    glyph_citations as gc,
    ink,
    library,
    print_run,
    prompt,
    reading,
    reading_windows,
    volume,
)


@dataclass(frozen=True)
class Sheet:
    """A single numbered view and its executable addresses."""

    drawing: Any
    table: volume.Table
    origin: dict

    @property
    def rows(self):
        return self.table.rows

    def render(self, *, labels=True):
        return self.drawing.render(labels=labels)

    def describe(self):
        return dict(
            self.origin,
            title=self.table.title,
            entries=[row.record() for row in self.rows],
        )


def printed_column(leaf, view="horizontal"):
    """Arrange the camera's own readings. No labelled boxes are accepted."""
    if view not in ("horizontal", "spelling"):
        raise ValueError("Choose a visible caption method")
    board = leaf.arrange(view)
    return Sheet(
        board, board.table, dict(kind="column", view=view, camera=leaf.evidence())
    )


def scan(source: reading.Input, detector, camera=None, *, view="horizontal"):
    """Read original strokes, preserving addresses after orientation correction."""
    status = "no_camera" if camera is None else "no_plate"
    if camera is not None and source.page is not None:
        raw = png(source.picture())
        if len(raw) <= 32 << 20:
            leaf = camera.read(raw)
            status = leaf.status
            if status == "ready":
                return printed_column(leaf, view)
        else:
            status = "uncropped_large_image"
    reg = reading_windows.from_input(source, detector)
    return Sheet(
        reg,
        reg.table,
        dict(
            kind=reg.method,
            camera=status if source.page is not None else "glyphs",
            count=reg.count,
            scale_denominator=reading_windows.cost((0, 0, 1, 1)),
            scales=[a.need for a in reg.regions],
        ),
    )


def question(proc, data: reading.Input):
    return prompt.Plane.prepare(proc, data.picture(), prompt.ASK)


def open_entry(net, proc, q, book, name):
    key = gc.title(net, proc, q)
    table, status = library.read_page(book, key)
    if table is None:
        return None, status, key
    return Sheet(table, table, dict(kind="book", edition=name)), status, key


def verify(sheet: Sheet, reply: gc.Reply):
    """Check the raw actions, the feedback raster and the exposed print run."""
    marks = reading.opaque(reply.mixed.packet.payload)
    if marks != reply.mixed.packet.ink:
        raise ArithmeticError("Changed answer channel")
    cursor = 0
    citations = []
    for part in reply.mixed.parts:
        if "mark" in part:
            if part["cells"] != 1 or marks.cells[cursor].digest != part["mark"]:
                raise ArithmeticError("Broken picture cell")
            citations.append(cursor)
        cursor += part["cells"]
    if cursor != len(marks) or len(citations) != len(reply.citations):
        raise ArithmeticError("Broken answer boundaries")
    if [
        i for i, event in enumerate(reply.mixed.path) if event.boundary == "picture"
    ] != [i for i, _ in reply.citations]:
        raise ArithmeticError("An original did not enter the answer")
    aligned = []
    for pos, (step, number) in zip(citations, reply.citations, strict=True):
        if not 1 <= number <= len(sheet.rows):
            raise ArithmeticError("Unknown address")
        ref = sheet.rows[number - 1].ink
        stroke = reply.mixed.path[step]
        if stroke.surface.cells != (ref,) or marks.cells[pos] != ref:
            raise ArithmeticError("The returned drawing changed")
        aligned.append(dict(cell=pos, step=step, number=number, digest=ref.digest))
    return aligned


def printed(packet):
    """Original PNG plus an inverse cut list, including transparent pixels."""
    marks = reading.opaque(packet.payload)
    if marks != packet.ink:
        raise ArithmeticError("Answer and wire disagree")
    page, boxes = print_run.proof(marks)
    if print_run.recover(page, boxes) != marks:
        raise ArithmeticError("Printed output failed the physical round trip")
    return png(page), boxes


@dataclass(frozen=True)
class Answer:
    status: str
    request: reading.Input
    source: reading.Input | None
    sheet: Sheet | None
    title: Any
    reply: gc.Reply | None
    method: str
    cost: dict

    @property
    def packet(self):
        return self.reply.mixed.packet if self.reply is not None else None

    def export(self):
        files = {"question.png": png(self.request.picture())}
        info = dict(
            method=self.method,
            status=self.status,
            seconds=self.cost,
            title=None,
            sheet=None,
            answer=None,
        )
        if self.title is not None:
            info["title"] = self.title.record()
            files["title.eqg"] = self.title.displayed.payload
            files["title.png"], info["title"]["boxes"] = printed(self.title.displayed)
        if self.reply is not None:
            sheet, reply = self.sheet, self.reply
            actual = verify(sheet, reply)
            display, loc = sheet.render()
            info["sheet"] = dict(sheet.describe(), preview_boxes=loc)
            files["sheet.png"] = png(display)
            files["answer.eqg"] = self.packet.payload
            data, boxes = printed(self.packet)
            files["answer.png"] = data
            info["answer"] = dict(
                text=reply.text(sheet),
                numbered=reply.text(sheet, address=True),
                complete=reply.mixed.valid,
                stop=reply.mixed.stop,
                hash=self.packet.ink.fingerprint,
                aligned=actual,
                boxes=boxes,
                trace=reply.record(),
            )
        info["files"] = {key: sha256(data).hexdigest() for key, data in files.items()}
        return info, files


def issue(
    reader,
    request,
    source,
    detector,
    camera=None,
    *,
    book=None,
    edition="commons",
    view="horizontal",
    delta=None,
    before_feedback=None,
    limit=192,
):
    """Hold the shared backbone lock for this operation, including the key."""
    if (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or not 1 <= limit <= gc.LIMIT
    ):
        raise ValueError("Choose 1 to 512 writing decisions")
    if (source is None) == (book is None):
        raise ValueError("Supply either the open page or the reference book")
    method = "ink" if delta is not None else "original"
    start = monotonic()
    q = question(reader.proc, request)
    prepared = monotonic()
    key = None
    if source is None:
        sheet, status, key = open_entry(reader.net, reader.proc, q, book, edition)
    else:
        sheet = scan(source, detector, camera, view=view)
        status = "opened"
    ready = monotonic()
    result = None
    area = 0

    def observe(i, event):
        nonlocal area
        area += sum(g.width * g.height for g in event.surface.cells)
        if area > ink.MAX_PIXELS:
            raise ValueError("The answer is too large for one glyph stream")
        if before_feedback is not None:
            before_feedback(i, event)

    if sheet is not None:
        result = gc.write(
            reader.net,
            reader.proc,
            q,
            sheet,
            delta=delta,
            before_feedback=observe,
            limit=limit,
        )
        verify(sheet, result)
    cost = dict(
        question=prepared - start, open=ready - prepared, write=monotonic() - ready
    )
    return Answer(status, request, source, sheet, key, result, method, cost)
