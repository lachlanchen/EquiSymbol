"""A shared image and text intermediate, before and after generation.

The physical readback is authoritative for actions and image slots. The
camera's fallible text track stays available to the lexical backbone. Close
the loop even for a pure image response with no assigned character at all.
"""

from __future__ import annotations
from dataclasses import replace, dataclass
from pathlib import Path

from .stream_open_model import OpenModel, Request, Response, history_rows
from .stream_capture import CaptureLayer
from .stream_tape import Joint, Tape
from .stream_book_camera import BookOptics, Routes, Plate
from .stream_folio import Folio
from .stream_engine import HERE


MOUNT = "evidence/stream-v1/book-plates/mount.json"
IDENTITY = "6fa52768f60969fd41ee029c845539cef94f1717a2fd4dd724f59359a6bcaad8"


class Layer(CaptureLayer):
    def __init__(self, model, joint, **kw):
        super().__init__(model, **kw)
        self.joint = joint

    def __call__(self, value):
        if isinstance(value, Tape):
            value = self.joint.read(value).cells
        if isinstance(value, Folio):
            # Preserve raw alpha, colors and visible role-like marks as images.
            return self._from_cells(self.joint.transfer(value)[0].cells)
        obs = super().__call__(value)
        if obs.kind == "folio":
            return self._from_cells(self.joint.transfer(obs.folio)[0].cells)
        return obs


@dataclass(frozen=True)
class Query(Request):
    carriers: tuple


@dataclass(frozen=True)
class Reply(Response):
    middle: Folio

    @property
    def visual(self):
        return self.middle

    @property
    def projection(self):
        return self.middle.project()


class Model(OpenModel):
    """Pass books=True when the optional printed-page weights are installed."""

    def __init__(self, model, **kw):
        super().__init__(model, **kw)
        self.joint = Joint(self.channel.alphabet)
        self.camera = Layer(model, self.joint, detector=self.camera.detector)
        self.books = None

    @classmethod
    def load(cls, *args, books=False, **kw):
        agent, spec = super().load(*args, **kw)
        try:
            if books:
                root = Path(kw.get("root") or HERE)
                path, pin = (root / MOUNT, IDENTITY) if books is True else books
                agent.install(BookOptics.load(agent.model.camera, path, pin, root=root))
        except BaseException:
            agent.close()
            raise
        return agent, spec

    def install(self, optics):
        with self.guard:
            if self.books is not None or optics.reader is not self.model.camera.reader:
                raise ValueError("Share one attached camera")
            self.books = optics
            self.camera.detector = Routes(optics, self.camera.detector)

    def _capture(self, value):
        seen = self.camera(value)
        stream, receipt = self.joint.transfer(seen.folio)
        # Reattach geometry and estimates by position, never by predicted Unicode.
        cells = tuple(
            replace(
                raw,
                box=meta.box,
                line=meta.line,
                method=meta.method,
                suggested=meta.suggested,
                confidence=meta.confidence,
                text=meta.text if meta.text == raw.text else None,
            )
            for raw, meta in zip(stream.cells.cells, seen.folio.cells, strict=True)
        )
        seen = replace(seen, folio=Folio(cells))
        seen.verify()
        if isinstance(seen, Plate):
            receipt["book"] = seen.audit()
        return seen, receipt

    def see(self, value, question=None, history=()):
        with self.guard:
            obs, wire = self._capture(value)
            asked = None
            paths = [wire]
            if question is not None:
                asked, other = self._capture(question)
                if not asked.view.text.strip():
                    raise ValueError("Empty question")
                paths.append(other)
            return Query(obs, asked, history_rows(history), tuple(paths))

    def transduce(self, reply):
        recovered, receipt = self.joint.transfer(reply.visual)
        inp = getattr(reply.query, "carriers", ())
        if recovered.cells.fingerprint != reply.visual.fingerprint:
            raise RuntimeError("Response pixels changed")
        details = dict(reply.details, visual_inputs=inp, visual_output=receipt)
        return Reply(
            reply.query,
            reply.generator,
            reply.output,
            reply.bank,
            reply.visit,
            reply.raw,
            details,
            recovered.cells,
        )

    def native(self, query, **kw):
        with self.guard:
            return self.transduce(super().native(query, **kw))

    def assisted(self, query, **kw):
        with self.guard:
            return self.transduce(super().assisted(query, **kw))
