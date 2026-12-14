"""An editable image boundary for the local visual writer.

Every continuation arrives as unlabelled PNGs plus event sizes. A user may
erase a stamp, keep an opaque picture, or substitute an entirely new drawing.
The default route does not restore the output interpreter. The optional
dictionary action reads a finished lookup before making a second pass.
"""

from __future__ import annotations
from contextlib import closing
from functools import cached_property
from io import BytesIO
from time import perf_counter
from types import SimpleNamespace
from PIL import Image

from . import stream_canvas_desk as chunks
from . import stream_written_page as hand
from . import write_glyphs as app
from .stream_folio import Folio, Glyph
from .stream_ink_sheet import sheet, unpack

RELEASE = "f9396a21b4ff61ae76f6e9751379d80164d59844764a89a75f974522cd707415"
CELLS = chunks.SLOTS
EVENTS = 256


def flatten(parts):
    return Folio(tuple(g for s in parts if isinstance(s, hand.Fragment) for g in s.cells.cells))


def unlabelled(data):
    """Read raw RGBA bytes. There is no path for a glyph name or an address."""
    if not isinstance(data, dict) or set(data) != {"png", "events"}:
        raise ValueError("A visible prefix needs only pictures and event widths.")
    cells = data["png"]
    events = data["events"]
    if (
        not isinstance(events, list)
        or not isinstance(cells, list)
        or len(cells) > CELLS
        or len(events) > EVENTS
        or any(type(n) not in (int, str) for n in events)
        or any(not isinstance(v, str) for v in cells)
        or sum(map(len, cells)) > chunks.BODY
    ):
        raise ValueError("Use a smaller prefix.")
    page = []
    left = chunks.AREA
    for v in cells:
        with Image.open(BytesIO(chunks.raw(v)), formats=["PNG"]) as pic:
            left -= pic.width * pic.height
            if pic.mode != "RGBA" or getattr(pic, "is_animated", False) or left < 0:
                raise ValueError("Use static RGBA pictures of at most two megapixels together.")
            page.append(Glyph.from_image(pic))
    parts = hand.reenter(Folio(tuple(page)), dict(format="ink-events/1", events=events))
    if hand.boundary(parts)["events"] != events:
        raise ValueError("Ambiguous visible prefix.")
    return parts


def material(parts):
    page = flatten(parts)
    if not len(page):
        return dict(cells=[], surface=page.fingerprint)
    return chunks.package(page)


class Notebook:
    def __init__(self, joint):
        self.joint = joint

    @cached_property
    def pen(self):
        if not RELEASE:
            raise ValueError("The verified local writer is unavailable.")
        return hand.Writer.load(RELEASE, device="cpu")

    @cached_property
    def reader(self):
        return hand.visual.Interpreter.load(self.pen.spec["replay"], device="cpu")

    @cached_property
    def splicer(self):
        from .stream_spliced_input import Splicer

        return Splicer(self.joint)

    @cached_property
    def drawer(self):
        from .stream_mark_desk import Drawer

        return Drawer(self.joint)

    def write(self, obj):
        chunks.only(obj, "question", "passage", "prefix", "illustrated", "library", "limit")
        limit, illustrated, library = obj["limit"], obj["illustrated"], obj["library"]
        if (
            (not isinstance(limit, int) or isinstance(limit, bool))
            or not 1 <= limit <= 192
            or not isinstance(illustrated, bool)
            or library not in ("off", "fit", "room")
        ):
            raise ValueError("Select a valid writer, shelf and limit.")
        q = chunks.receive(obj["question"])
        passage = None if obj["passage"] is None else chunks.receive(obj["passage"])
        if passage is not None and library != "off":
            raise ValueError("Use one supplied passage or a shelf.")
        prefix = unlabelled(obj["prefix"])
        budget = CELLS - len(flatten(prefix))
        if budget < 1 or limit + len(prefix) > EVENTS:
            raise ValueError("Shorten the visible prefix.")
        page = app.media(q, passage, self.joint, illustrated)
        started = perf_counter()
        pen = self.pen
        restored = perf_counter()
        replayed = None
        visit = None
        if library != "off":
            # A title is learned in the same model. Never guess a heading from a question.
            first = pen.write(page, maximum=limit, width=CELLS)
            visit = dict(status="no_request")
            if first.lookup:
                reading = hand.interpret(first, self.reader, known=self.joint.known)
                with closing(app.library(expand=library == "room")) as books:
                    follow, _, details = app.requested(
                        page, first, reading, q, self.joint, books, illustrate=illustrated
                    )
                visit = {
                    k: details[k]
                    for k in ("fields", "status", "head", "record", "stages")
                    if k in details
                }
                visit.update(glyphs=material(first.parts), events=hand.boundary(first.parts)["events"])
                if follow is not None:
                    page = follow
            if visit["status"] != "found" and first.lookup:
                if prefix:
                    raise ValueError("The model could not retrieve this article.")
                replayed = first
            elif not first.lookup and not prefix:
                replayed = first
        output = replayed or pen.write(page, prefix=prefix, maximum=limit, width=budget)
        elapsed = perf_counter() - restored
        parts = prefix + output.parts
        if len(parts) > EVENTS:
            raise ValueError("Shorten the visible prefix.")
        content = material(parts)
        return dict(
            release=RELEASE,
            weights=pen.spec["selected"]["weights"],
            page=content,
            events=hand.boundary(parts)["events"],
            prior=len(prefix),
            asked=q.fingerprint,
            source=passage.fingerprint if passage is not None else None,
            visit=visit,
            trace=output.trace(),
            end=output.stop,
            load=restored - started,
            seconds=elapsed,
        )

    def read(self, obj):
        chunks.only(obj, "answer", "minimum")
        minimum = obj["minimum"]
        if type(minimum) not in (int, float) or not 0 <= minimum <= 1:
            raise ValueError("Invalid confidence.")
        parts = unlabelled(obj["answer"])
        page = flatten(parts)
        if not len(page):
            raise ValueError("This reply contains no ink cells.")
        reading = hand.interpret(
            SimpleNamespace(parts=parts, cells=page), self.reader, known=self.joint.known
        )
        kept = []
        for g, c, p in zip(page.cells, reading.names, reading.probabilities, strict=True):
            # A low score or an unfamiliar picture is always an opaque object.
            kept.append(
                g if c is None or p is not None and p < minimum else self.joint.alphabet.spelling.cell(c)
            )
        projection = Folio(tuple(kept))
        return dict(
            surface=page.fingerprint,
            names=reading.names,
            probabilities=reading.probabilities,
            routes=reading.routes,
            minimum=minimum,
            text=reading.project(minimum=minimum),
            projection=chunks.recording(self.joint, projection),
        )

    def export(self, obj):
        chunks.only(obj, "answer", "format")
        parts = unlabelled(obj["answer"])
        page = chunks.valid(flatten(parts))
        if obj["format"] == "html":
            output = sheet(page)
            if unpack(output).strip_labels() != page:
                raise ArithmeticError("Pictures changed.")
            bundle = dict(surface=page.fingerprint, html=chunks.data(output))
        elif obj["format"] == "eqg":
            bundle = chunks.recording(self.joint, page)
        else:
            raise ValueError("Choose HTML or EQG.")
        return dict(bundle, events=hand.boundary(parts))

    def request(self, obj):
        if not isinstance(obj, dict) or obj.get("op") != "written":
            raise ValueError("Invalid request.")
        if obj.get("step") == "mark":
            return self.drawer.handle(obj)
        if obj.get("step") in ("weave", "photo"):
            return self.splicer.handle(obj)
        for step in ("write", "read", "export"):
            if step == obj.get("step"):
                return getattr(self, step)(obj)
        raise ValueError("Unknown writer operation.")


def handle(desk, obj):
    if not hasattr(desk, "written_notebook"):
        desk.written_notebook = Notebook(desk.agent.joint)
    output = desk.written_notebook.request(obj)
    return dict(event="written", step=obj["step"], **output)
