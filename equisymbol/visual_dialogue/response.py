"""One independent reply, its visible evidence and its reusable glyphs."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from types import SimpleNamespace

from . import exchange, reading, ink
from .page_path import Trail


@dataclass(frozen=True)
class Response:
    """Keeps no model, tokenizer, session, device tensors or live key cache.

    A step indexes a writing decision (including stop). One decision can
    emit several glyphs. The trail describes one learned attention path.
    """

    turn: reading.Turn
    view: dict
    about: dict
    trail: Trail | None = None

    def __post_init__(self):
        if self.trail is not None:
            if self.turn.page is None or len(self.trail.weights) != len(
                self.turn.result.answer.feedback
            ):
                raise ValueError(
                    "The path does not belong to a complete set of page decisions"
                )

    @property
    def text(self):
        return self.turn.result.answer.text

    @property
    def complete(self):
        return self.turn.result.answer.complete

    @property
    def glyphs(self):
        """Visible output. Supply as a question, page or part of a new request."""
        return self.turn.glyphs

    def take(self, start, stop, *, field="answer"):
        """Reuse the original marks at [start, stop) from an input or output."""
        from .mark_range import part

        return part(self.turn, field, start, stop)

    def cut(self, step, *, pad=0, original=False):
        """Read the most attended cell plus an optional border from the original page."""
        if self.trail is None:
            raise ValueError("This reply has no page path")
        if original:
            from . import photograph

            if photograph.linked(self.turn.page) is not None:
                return photograph.original(
                    self.turn.page, self.trail.box(step, pad=pad)
                )
        return self.trail.cut(self.turn.page.picture(), step, pad=pad)

    def export(self):
        record, files = self.turn.export(SimpleNamespace(about=self.about))
        record["reading"] = self.view
        if self.trail is not None:
            path = self.trail
            # Verify that we are still exporting the same unlabelled RGB page.
            if ink.visual_hash(self.turn.page.picture()) != path.rgb:
                raise ValueError("The page has changed")
            raw = path.weights.tobytes()
            filename = "attention.f32"
            files[filename] = raw
            record["files"][filename] = sha256(raw).hexdigest()
            record["attention"] = dict(
                file=filename,
                dtype="float32_le",
                rgb=path.rgb,
                size=path.size,
                shape=[len(path.weights), *path.grid],
                boxes=[path.box(i) for i in range(len(path.weights))],
            )
        return record, files

    def save(self, folder):
        """Export a complete turn, including lossless marks, picture and optional map."""
        record, files = self.export()
        exchange.save(folder, record, files)
        return record
