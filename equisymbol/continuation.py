"""Continue writing from editable ink. No token sequence is required to resume."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import hashlib
import json
from pathlib import Path

from radial.ilm.focus import PageWriter
from radial.ilm.surfaces import SurfacePen
from radial.stream_folio import Folio, Glyph
from radial.stream_ink_sheet import MAX_FILE, sheet, unpack
from radial.stream_written_page import read_bytes

from .pipeline import Pipeline


def _integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _manifest_hash(fields):
    body = json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(body).hexdigest()


def _width(value):
    if value == "stamp":
        return 1
    if value in ("field", "lookup"):
        return 0
    if not _integer(value) or not 1 <= value <= 4096:
        raise ValueError("Invalid picture-event width")
    return value


@dataclass(frozen=True)
class History:
    """Anonymous pixels and the grouping decisions that produced them.

    One drawing occupies one 16 by 16 stamp. A lifted interval occupies one
    event even if it covers many glyphs. A control has no picture.
    """

    visual: Folio = Folio(())
    events: tuple = ()

    def __post_init__(self):
        if not isinstance(self.visual, Folio) or self.visual != self.visual.strip_labels():
            raise ValueError("Feedback carries only anonymous ink")
        if not isinstance(self.events, tuple) or len(self.events) > 2048 or len(self.visual) > 4096:
            raise ValueError("Split a long reply")
        n = 0
        for e in self.events:
            n += _width(e)
            if n > len(self.visual):
                raise ValueError("Missing cells in feedback")
            if e == "stamp":
                read_bytes(self.visual.cells[n - 1])
        if n != len(self.visual):
            raise ValueError("Unclaimed picture in feedback")

    @property
    def boundaries(self):
        return dict(format="ink-events/1", events=list(self.events))

    @classmethod
    def from_reply(cls, reply):
        b = reply.trace["boundaries"]
        value = cls(reply.visual, tuple(b["events"]))
        if b != value.boundaries:
            raise ValueError("Unsupported event format")
        return value

    def through(self, count):
        """First count *events*, without splitting a quoted run."""
        if not _integer(count) or not 0 <= count <= len(self.events):
            raise ValueError("Use a complete event prefix")
        part = self.events[:count]
        return History(Folio(self.visual.cells[: sum(map(_width, part))]), part)

    def replace(self, position, mark):
        """Replace exactly one physical cell, leaving the original history untouched.

        A replacement stamp in the original format enters the writer directly.
        Other images use the visual encoder, as in a single-cell lift.
        """
        if not _integer(position) or not 0 <= position < len(self.visual) or not isinstance(mark, Glyph):
            raise ValueError("Replace one existing glyph at a zero-based index")
        values = list(self.visual.cells)
        values[position] = mark.anonymous()
        edges = list(self.events)
        cursor = 0
        for i, e in enumerate(edges):
            if e == "stamp" and cursor == position:
                try:
                    read_bytes(mark)
                except ValueError:
                    edges[i] = 1
                break
            cursor += _width(e)
        return History(Folio(tuple(values)), tuple(edges))

    def extend(self, reply):
        suffix = History.from_reply(reply)
        return History(Folio(self.visual.cells + suffix.visual.cells), self.events + suffix.events)

    def files(self):
        """The sheet carries no transcription, model parameters or hidden activations."""
        pixels = sheet(self.visual) if len(self.visual) else b""
        layout = dict(
            self.boundaries,
            sha256=hashlib.sha256(pixels).hexdigest(),
            fingerprint=self.visual.fingerprint,
            cells=len(self.visual),
        )
        layout["checksum"] = _manifest_hash(layout)
        out = {"history.json": json.dumps(layout, sort_keys=True).encode()}
        if pixels:
            out["history.html"] = pixels
        return out

    @classmethod
    def load(cls, folder):
        root = Path(folder)
        with (root / "history.json").open("rb") as src:
            encoded = src.read(65537)
        if len(encoded) > 65536:
            raise ValueError("Oversized event record")
        data = json.loads(encoded)
        if (
            not isinstance(data, dict)
            or set(data) != {"events", "format", "sha256", "cells", "fingerprint", "checksum"}
            or data["format"] != "ink-events/1"
            or not _integer(data["cells"])
            or not 0 <= data["cells"] <= 4096
            or not isinstance(data["events"], list)
        ):
            raise ValueError("Malformed event record")
        if data.pop("checksum") != _manifest_hash(data):
            raise ValueError("Stored event record changed")
        raw = b""
        if data["cells"]:
            with (root / "history.html").open("rb") as src:
                raw = src.read(MAX_FILE + 1)
        if hashlib.sha256(raw).hexdigest() != data["sha256"]:
            raise ValueError("The image sheet changed")
        cells = unpack(raw) if raw else Folio(())
        if len(cells) != data["cells"] or cells.fingerprint != data["fingerprint"]:
            raise ValueError("Stored visual history changed")
        return cls(cells, tuple(data["events"]))


class Continuation(Pipeline):
    """A shared reader, masked predictor and editable pen on the same page stream.

    Supply any writer implementing the visual pen interface. The writer
    returns only the new events. History.extend joins them to the prior ink.
    """

    def __init__(self, pen, *, layer=None, pages=None, device="cpu"):
        if not callable(getattr(pen, "write", None)):
            raise TypeError("Supply a visual pen")
        super().__init__(writer=pen, layer=layer, pages=pages, device=device, correction=None)

    @classmethod
    def load(cls, arm, pin, *, device="cpu", layer=None, pages=None, **assets):
        from radial.ilm.future_pen import ARMS, FuturePen

        factory = FuturePen if arm in ARMS else SurfacePen
        pen = factory(arm, pin, device=device, **assets)
        return cls(pen, device=device, layer=layer, pages=pages)

    @cached_property
    def model(self):
        return PageWriter(pen=self.writer, layer=self.layer, device=self.device)

    def write(
        self, question, source=None, *, history=None, maximum=128, pictures_only=False, cache=True
    ):
        if (history is not None and not isinstance(history, History)) or not isinstance(cache, bool):
            raise TypeError("Expected History and a cache switch")
        count = 0 if history is None else len(history.events)
        if not _integer(maximum) or maximum < 1 or maximum + count > 2048:
            raise ValueError("Allow one to 2048 total decisions including feedback")
        options = {} if not count else dict(prefix=history.visual, boundaries=history.boundaries)
        return super().write(
            question, source, maximum=maximum, pictures_only=pictures_only, cache=cache, **options
        )
