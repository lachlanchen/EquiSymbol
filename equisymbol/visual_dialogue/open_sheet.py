"""Independent questions about one immutable, positioned visual page.

A sheet owns the keys and values up to the first closing vision marker.
Every question forks a fresh continuation. No other answers become context.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch

from . import foveal, prompt, reading, reading_field as field
from . import session, sightline, sightline_session


@dataclass(frozen=True)
class Storage:
    prefix: int
    grid: tuple[int, int]
    bytes: int


def storage(past):
    kv = [(layer.keys, layer.values) for layer in past.keys.layers]
    if not kv or not all(
        t.shape[-2] == past.n and t.size(0) == 1 for pair in kv for t in pair
    ):
        raise ValueError("Incomplete page state")
    return Storage(
        past.n,
        field.shape(past.content.planes[0]),
        sum(t.numel() * t.element_size() for pair in kv for t in pair),
    )


def request(proc, plane, question, *, document, sight):
    line = None if sight else question.lexical(proc.tokenizer)
    if document:
        if line is None:
            raise ValueError("For an untranscribed question use document=False")
        return field.ask(proc, line, plane), line
    views = (plane,)
    if line is None:
        views += (field.plane(proc, question.picture(), 384),)
    ids = prompt.script(
        proc.tokenizer,
        [None] * len(views) + [line if line is not None else prompt.DOUBLE],
        [v.length for v in views],
    )
    return prompt.Prompt(ids, views), line


def _identity(reader):
    # The optional low-rank adapters attach forward hooks. Switching one
    # behind an open session would mix different visual representations.
    net = reader.net
    return (
        id(reader.proc),
        id(net),
        net.training,
        tuple(
            (id(m), tuple(m._forward_hooks)) for m in net.modules() if m._forward_hooks
        ),
    )


class Sheet:
    """An opaque snapshot usable only inside an open_page context."""

    @torch.inference_mode()
    def __init__(self, reader, source, mode):
        if mode not in foveal.UNIFORM:
            raise ValueError("Page memory needs a fixed view")
        if reader.net.training:
            raise ValueError("Use frozen evaluation mode")
        self._owner = reader
        self._lock = reader.lock
        self._stamp = _identity(reader)
        self._mode = mode
        self._source = reader.inspect(source)
        image = self._source.picture()
        first = field.plane(reader.proc, image, foveal.UNIFORM[mode])
        page = session.View(image, first, self._source.page, self._source.glyphs)
        root = session.prefix(reader.proc, page)
        keys = field.prefill(reader.net, root).cache
        self._past = session.Past(root, keys)
        self._storage = storage(self._past)

    @property
    def storage(self):
        return self._storage

    @torch.inference_mode()
    def ask(self, *parts, document=True, sight=False, limit=None, before_feedback=None):
        """Ask independently. For visual questions use document=False."""
        with self._lock:
            reader, past = self._owner, self._past
            if reader is None or past is None:
                raise RuntimeError("The page is closed")
            if self._stamp != _identity(reader):
                raise RuntimeError("Reader changed while the page was open")
            if limit is None:
                limit = field.CAP if document else 192
            if document and limit != field.CAP:
                raise ValueError("Short document answers have a fixed limit")
            q = reader.compose(*parts)
            target, lexical = request(
                reader.proc, past.content.planes[0], q, document=document, sight=sight
            )
            answer, _ = sightline_session.compose(
                reader.net,
                target,
                past,
                limit,
                before_feedback,
            )
            if past.keys.get_seq_length() != self.storage.prefix:
                raise RuntimeError("Page state changed during a question")
            direct = lexical is not None
            result = session.Result(
                answer,
                lexical
                if direct
                else session.View(q.picture(), target.planes[-1], q.page, q.glyphs),
                "open-sheet",
                len(target.ids),
                self.storage.prefix,
                False,
                False,
            )
            return sightline.Reply(
                dict(
                    reader.about,
                    page_prefix=self.storage.prefix,
                    shared_kv_bytes=self.storage.bytes,
                ),
                reading.Turn(q, self._source, direct, result),
                self._mode,
                limit,
                tuple(map(field.shape, target.planes)),
            )

    def close(self):
        with self._lock:
            self._past = self._source = self._owner = None


@contextmanager
def open_page(reader, source, *, mode="full2560"):
    """Take a snapshot of a source. Reopen after edits to see a new page."""
    with reader.lock:
        page = Sheet(reader, source, mode)
    try:
        yield page
    finally:
        page.close()
