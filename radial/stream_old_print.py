"""Automatic vertical print inside the camera. A suggestion never replaces the photographed glyph."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path

from safetensors.torch import load
from .glyph_orientation import Orientation
from .stream_book_camera import Routes
from .stream_capture import Capture
from .stream_column_vote import Route
from .stream_folio import Folio, Glyph
from .stream_print_columns import Columns, Policy, deink, read_boxes
from .stream_typebank import Matcher, Table, VIEWS
from .stream_engine import HERE


def checked(path, digest):
    raw = Path(path).read_bytes()
    if not digest or sha256(raw).hexdigest() != digest:
        raise ValueError("Unverified vertical reader component")
    return raw


@dataclass(frozen=True)
class Examples:
    encoder: Matcher
    bank: Table
    symbols: str
    mode: str

    def __post_init__(self):
        if self.mode not in VIEWS or len(self.symbols) != self.bank.channel.legal:
            raise ValueError("Different optical alphabet")

    def read(self, folio):
        pts = self.encoder.views(folio)[self.mode]
        output = self.bank.predict(pts)
        indices = self.bank.recover(output)
        # Similarity is not a calibrated probability. Keep the secondary track separate.
        return Folio(
            tuple(
                replace(g, method="impressions", suggested=self.symbols[i], confidence=None)
                for g, i in zip(folio.cells, indices, strict=True)
            )
        )


class OldPrint:
    def __init__(self, router, minimum, bank=None):
        if not 0 < minimum <= 1:
            raise ValueError("Expected a minimum fraction in (0,1]")
        self.router = router
        self.minimum = minimum
        self.bank = bank

    @classmethod
    def restore(cls, reader, plan, *, root=HERE):
        model = Path(root) / ".local/stream-v1/ancient"
        if plan["version"] != "vertical/1" or plan["engine"] not in ("line", "reference"):
            raise ValueError("Unknown optical reader")
        columns = Columns.load(
            reader, model / "cells.safetensors", plan["weights"], Policy(**plan["policy"])
        )
        route = Route(columns, level=plan["level"], direction=plan["direction"])
        bank = None
        if plan["engine"] == "reference":
            p = model / "reading"
            ref = plan["reference"]
            enc = Matcher.restore(p / "reader.safetensors", ref["encoder"])
            matrix = load(checked(p / "means.safetensors", ref["means"]))["vectors"]
            symbols = checked(p / "names.txt", ref["symbols"]).decode("utf-8")
            bank = Examples(enc, Table(matrix), symbols, ref["mode"])
        return cls(route, plan["fraction"], bank)

    @classmethod
    def attach(cls, agent, pin, *, root=HERE):
        file = Path(root) / "evidence/stream-v1/ancient/routing/camera.json"
        result = json.loads(checked(file, pin))
        if not result["eligible"] or not result["preserved"]:
            raise ValueError("Incomplete integrated page test")
        with agent.guard:
            layer = cls.restore(agent.model.camera.reader, result["plan"], root=root)
            cls.install(agent, layer)
            return layer

    @staticmethod
    def install(agent, layer):
        if agent.books is None:
            raise ValueError("Load the primary chart reader first")
        branches = getattr(agent.camera.detector, "branches", ())
        if (
            not branches
            or branches[0] is not agent.books
            or any(isinstance(b, OldPrint) for b in branches)
        ):
            raise ValueError("Ambiguous page priority")
        agent.camera.detector = Routes(agent.books, layer, *branches[1:])

    def capture(self, image, marks):
        columns = self.router.model
        ocr = columns.reader
        if self.bank is None:
            return columns.capture(
                image, marks, read_boxes(ocr.line, deink(image), marks, columns.policy.views)
            )
        original = Folio(
            tuple(Glyph.from_image(image.crop(b.rect), box=b.rect, line=b.column) for b in marks)
        )
        labelled = self.bank.read(original)
        stream = ocr.emit(
            labelled.project(suggestions=True), source="image", orientation=Orientation(0, True)
        )
        return Capture(stream, labelled, "columns", image, image)

    def __call__(self, image):
        decision, marks = self.router.survey(image)
        if not decision.accept(self.minimum):
            return None
        current = self.capture(image, marks)
        if current is None:
            raise RuntimeError("Accepted a blank page")
        current.verify()
        return current
