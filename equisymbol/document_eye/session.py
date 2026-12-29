"""One reader session for questions, visible quotations and written replies.

The compact reader never calls the writer. With both loaded a written reply
can use a visual view of the source, never a guessed transcript of it.
"""

from __future__ import annotations

from contextlib import contextmanager, ExitStack
from pathlib import Path
from threading import RLock
from time import perf_counter

from radial.ilm.tokens import Pieces, lexicon
from equisymbol.visible_reply import Carrier

from . import companion, alignment, library
from .pages import sha
from .runtime import Envelope, Reader, HOME


def trace_reply(model, reply, record, files):
    started = perf_counter()
    tape = Carrier.receive(lexicon(), files["written.eqg"])
    if tape.corrections:
        raise ArithmeticError("Damaged writer response")
    engine = alignment.Evidence(reply.source.view.marks, model.labels)
    trace = engine.match(
        tape.characters, reply.posterior[:, 0], complete=record["answer"]["valid"]
    )
    details, marks = alignment.verify_ink(reply.source, trace)
    record["trace"] = dict(
        details,
        seconds=perf_counter() - started,
        files={k: sha(blob) for k, blob in marks.items()},
    )
    files.update(marks)


def one(value):
    if isinstance(value, (list, tuple)):
        return Pieces.native(list(value))
    return value


class Session:
    """Use .page once for an image and .ask for each new question about it."""

    def __init__(self, eye, writer=None, shelf=False):
        self.eye = eye
        self.writer = writer
        self.shelf = shelf
        self.lock = RLock()

    @property
    def about(self):
        written = None
        if self.writer is not None:
            info = self.writer.about
            written = {k: info[k] for k in ("backbone", "revision", "parameters")}
        return dict(
            eye=self.eye.about, writer=written, shelf=self.shelf, modes=list(self.modes)
        )

    @property
    def modes(self):
        if self.writer is None:
            return ("extract",)
        return ("extract", "wide", "guided", "whole", "compare", "ask", "illustrate")

    def page(self, source, *, cache=None):
        """Open a page, local PDF or folder of page images for reuse."""
        with self.lock:
            if cache is not None:
                return library.Volume.open(self.eye, source, cache=cache)
            if isinstance(source, library.Volume):
                if source.stamp != self.eye.stamp:
                    raise ValueError("Volume and reader differ")
                return source
            if library.is_volume(source):
                return library.Volume.open(self.eye, source)
            return self.eye.page(source)

    def ask(self, question, *, page=None, mode=None):
        """Return a self-contained Envelope with separate ink and writing.

        extract returns only original ordered cells. wide, whole and guided
        ask the writer to read a picture of the document. compare returns both
        a wide and a guided answer with no voting or correction. With no page
        an open question, a visual dictionary or a local shelf may be used.
        """
        if mode is None:
            mode = (
                "ask"
                if page is None
                else ("extract" if self.writer is None else "wide")
            )
        if mode not in self.modes:
            raise ValueError(
                "Unavailable reading mode. Open with --writer for written replies."
            )
        if (page is None) != (mode in ("ask", "illustrate")):
            raise ValueError(
                "Use a document for extraction or page reading. Omit it for an open question."
            )
        with self.lock:
            at = perf_counter()
            if page is None:
                info, assets = self._alone(question, mode)
            else:
                info, assets = self._page(page, question, mode)
            record = dict(
                format="EquiSymbol/Reading/1",
                mode=mode,
                system=self.about,
                seconds=perf_counter() - at,
                **info,
                sha256={k: sha(v) for k, v in assets.items()},
            )
            return Envelope(record, assets)

    def _alone(self, question, mode):
        value = self.writer.ask(
            one(question), reference=mode != "ask", arm="original", limit=192
        )
        assets = {
            k: blob
            for k, blob in value.files.items()
            if "/" not in k and k.endswith((".png", ".eqg"))
        }
        # Keep any source geometry and optional plates, also for a missed lookup.
        attachments = {}
        for name, blob in value.files.items():
            if name in assets:
                continue
            key = f"attachment-{len(attachments)}" + Path(name).suffix
            assets[key] = blob
            attachments[key] = name
        return dict(
            reply=dict(text=value.text, stop=value.stop, present=value.eqg is not None),
            attachments=attachments,
            language=value.report,
        ), assets

    def _page(self, page, question, mode):
        search = {}
        if library.is_volume(page):
            document = self.page(page)
            search["volume"], page = document.select(self.eye, question)
        reply = self.eye.ask(question, page=page)
        if search and search["volume"]["query"] != reply.question.key:
            raise ArithmeticError("The question changed after searching")
        evidence = reply.export(full=True)
        answers = {}
        assets = dict(evidence.files)
        if mode != "extract":
            for key in ("wide", "guided") if mode == "compare" else (mode,):
                written = companion.respond(self.writer, reply, mode=key)
                record, files = written.export()
                trace_reply(self.eye, reply, record, files)
                answers[key] = record
                assets.update({f"{key}-{k}": v for k, v in files.items()})
        return dict(evidence=evidence.record, written=answers, **search), assets


@contextmanager
def open_reader(*, folder=HOME, pin=None, writer=False, shelf=False):
    """CPU extraction by default. The optional writer shares the same GPU."""
    if shelf and not writer:
        raise ValueError("The local shelf requires a writer")
    with ExitStack() as stack:
        language = None
        if writer:
            from equisymbol.language import open_model

            # Must take the one board reservation before any CUDA initialization.
            language = stack.enter_context(open_model(shelf=shelf))
        reader = Reader.load(folder, pin=pin, device="cuda" if writer else "cpu")
        yield Session(reader, language, shelf)
