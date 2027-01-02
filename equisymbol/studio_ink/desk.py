"""One resident language body. Explicit task choice, no answer retries."""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from PIL import Image
import torch

from equisymbol.ink_translation.desk import Answer
from equisymbol.letter_parts import desk as latin, port
from equisymbol.phrase_ink import cli as model
from equisymbol.written_numbers import forms
from . import active, assets, quote, typeset

LATIN = ("letters", "spaces")
PRINT = ("rows", "columns")
LAYOUTS = PRINT + ("strokes", "letters") + (("spaces",) if active.GAPS else ())
MODES = ("read", "answer", "translate") + tuple(active.WRITING)


@dataclass
class Input:
    doc: object
    kind: str
    site: dict | None
    unlocated: bool
    camera: str
    key: str | None


def kind(value):
    if isinstance(value, str):
        return "text"
    if isinstance(value, Path):
        return {
            ".eqr": "paired",
            ".eqg": "single",
            ".txt": "text",
            ".json": "tokens",
        }.get(value.suffix.lower(), "image")
    if isinstance(value, bytes):
        if value.startswith(b"eqread01"):
            return "paired"
        if value.startswith(b"eqglyph\x01"):
            return "single"
        raise ValueError("Supply an image as an open picture or a path")
    if isinstance(value, (list, tuple)):
        return "tokens"
    if isinstance(value, Image.Image):
        return "image"
    raise ValueError("Use a picture, text, native IDs or a glyph stream")


class Studio:
    def __init__(self, base):
        self.base = base
        self.writer = base.writer
        self.quoter = quote.Quoter(base)
        self.calculations = None
        self.cameras = {}

    def sensor(self, name):
        if name not in self.cameras:
            if name == "strokes":
                from equisymbol.unified_ink import optics

                self.cameras[name] = optics.sensor()
            elif name == "letters":
                self.base.letters = latin.Reader(self.base)
                self.cameras[name] = self.base.letters.reader
            elif name == "spaces":
                self.cameras[name] = assets.gaps(self.sensor("letters"))
            else:
                raise ValueError("Unknown camera")
        return self.cameras[name]

    def observe(self, page, layout, literal=None):
        k = kind(page)
        if literal is not None or k in ("paired", "single"):
            if layout in LATIN:
                # Install that writer even if its camera is bypassed.
                self.sensor(layout)
            if literal is not None:
                data = typeset.literal(literal).eqr
                name = "typeset"
            else:
                data = port.Port(None, None, None).field(page).packet
                name = "stream"
            return Input(port.show_pair(data, name, None), k, None, False, name, None)
        if layout in PRINT:
            seen = self.base.submit(page, "read", layout=layout)
            info = seen.report
            return Input(
                seen.source,
                k,
                info["picture"],
                info["picture_unlocated"],
                info["reader"],
                info.get("camera_update"),
            )
        camera = self.sensor(layout)
        field = camera.field(page)
        if field.kind != k:
            raise ValueError("Unexpected input kind")
        return Input(
            camera.read(field.packet), k, field.site, False, camera.model, camera.patch
        )

    @torch.no_grad()
    def calculate(self, doc, operation):
        tap = self.base.standard
        problem = forms.Form(tap.tape, operation).open(doc.eqr)
        if not problem.within:
            raise ValueError("The whole question must fit in one context")
        if not any(k >= 2 and tap.tape.ink.names[k].strip() for k in problem.marks):
            raise ValueError("The question has no legible marks")
        if self.calculations is None:
            self.calculations = forms.Writer(tap.tape, tap.net)
        assets.switch(self.base.tasks, operation)
        start = perf_counter()
        raw = self.calculations.write([problem])[0]
        elapsed = perf_counter() - start
        data = raw["packet"]
        reply = port.show_pair(data, "writer", None) if data else None
        if reply and (
            reply.text != raw["text"]
            or list(tap.tape.observed(reply.eqr)) != raw["actions"]
        ):
            raise ValueError("Cannot recover the written calculation")
        info = {k: raw[k] for k in ("actions", "trace", "widths", "stop")}
        status = "limit" if raw["stop"] == "limit" else "answer" if data else "empty"
        return Answer(
            doc,
            None,
            reply,
            dict(
                operation=operation,
                status=status,
                barriers=dict(page=problem.unknown),
                parameters=active.WRITING[operation],
                writing_seconds=elapsed,
                model_positions=len(problem.line),
                writing=info,
            ),
        )

    def submit(
        self,
        page,
        operation,
        question=None,
        *,
        layout="rows",
        temporary=False,
        progress=None,
    ):
        start = perf_counter()
        if operation not in MODES or layout not in LAYOUTS:
            raise ValueError("Unknown or unavailable option")
        if (operation == "answer") != (question is not None):
            raise ValueError("Supply a question only for page answers")
        if not isinstance(temporary, bool) or (
            temporary and (operation != "answer" or not active.SHARED)
        ):
            raise ValueError("Choose temporary glyphs for a quotation")
        if operation not in ("read", "answer") and layout not in PRINT:
            raise ValueError("Use standard print for this writer")
        with self.base.lock:
            ptext = typeset.typed(page)
            qtext = typeset.typed(question)
            if operation == "translate":
                result = self.base.submit(
                    page, "translate", layout=layout, progress=progress
                )
                result.report["typing"] = dict(
                    page=typeset.describe(ptext, result.source, False)
                )
                result.report["seconds"] = perf_counter() - start
                return result
            drawn = operation == "read" or temporary
            a = self.observe(page, layout, ptext if drawn else None)
            b = (
                self.observe(question, layout, qtext if drawn else None)
                if question is not None
                else None
            )
            forms_read = dict(
                page=typeset.describe(ptext, a.doc, drawn),
                question=typeset.describe(qtext, b.doc, drawn) if b else None,
            )
            observed = perf_counter()
            if operation == "read":
                result = Answer(
                    a.doc, None, a.doc, dict(operation=operation, status="shown")
                )
            elif not self.base.tasks:
                raise ValueError("This session can read but cannot write")
            elif operation == "answer":
                letters = self.base.letters if layout in LATIN else None
                result = self.quoter.answer(a.doc, b.doc, letters, temporary)
            else:
                result = self.calculate(a.doc, operation)
            report = result.report
            stamp = port.stamp(a.doc.eqr)
            if a.site and a.site["source"] != stamp:
                raise ValueError("Incorrect source map")
            report.update(
                reader=a.camera,
                camera_update=a.key,
                page_cells=a.doc.record["count"],
                field_types=[a.kind] + ([b.kind] if b else []),
                layout=layout,
                picture=a.site,
                picture_unlocated=a.unlocated,
                question_picture=b.site if b else None,
                requested_temporary=temporary,
                typing=forms_read,
                input_sha256=stamp,
                reply_sha256=port.stamp(result.reply.eqr) if result.reply else None,
                reading_seconds=observed - start + report.get("reading_seconds", 0.0),
                seconds=perf_counter() - start,
            )
            return result


@contextmanager
def session(use_writer=True):
    with model.session(use_writer) as inner:
        yield Studio(latin.Desk(inner))
