"""A client-owned sequence over one visual page. No process-wide document cache."""

from copy import deepcopy
from threading import RLock
from time import perf_counter

from .day import workbook as w
from .glyphs import Reading, PDFPage, _input
from . import visual_memory as memory


class OpenPage:
    """Use the original visual sequence, including any retained optical normalization.

    Opening another page never resumes this sequence. Invalid questions and
    serialization failures do not replace the reader's last successful state.
    """

    def __init__(self, reader, page):
        import torch

        self._lock = RLock()
        self._reader_lock = reader._desk.lock
        self.reader = reader.reader
        if self.reader not in ("cited", "english"):
            raise ValueError("Open pages use the Passage or Conversation reader")
        start = perf_counter()
        self._document = None
        if isinstance(page, PDFPage):
            page, self._document = page.raster()
        field = _input(page)
        self._source = memory.source(field)
        self._channel, pixels = w.read_field(field, "page")
        with self._reader_lock, torch.inference_mode():
            before = perf_counter()
            reader._desk.load(self.reader)
            self.restore_s = perf_counter() - before
            self._sequence = reader._desk.engine.open(pixels)
        self.open_s = perf_counter() - start

    def _active(self):
        if self._sequence is None:
            raise ValueError("Page is closed")
        return self._sequence

    def __enter__(self):
        self._active()
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        with self._lock:
            self._sequence = None
            self._source = None
            self._document = None

    def reset(self):
        """Clear earlier questions and focus, preserving this page only."""
        with self._lock:
            self._active().reset()

    def ask(self, question):
        """Return a Reading. Later requests use the same visual page and prior."""
        import torch

        with self._lock, self._reader_lock, torch.inference_mode():
            t = perf_counter()
            session = self._active()
            previous = session.count
            engine = session.engine
            channel, raw = w.read_field(_input(question), "question")
            ask, capture = w.observe_question(engine, raw)
            state = session.last, session.prior, previous
            try:
                step = session.ask(ask)
                record = w.Record()
                more = {}
                pin = w.RELEASES[self.reader]
                if self.reader == "english":
                    more = dict(
                        memory=memory.describe(step, "live" if previous else "first"),
                        bookmark=memory.capture(step, self._source, pin),
                    )
                data = w.strip_result(
                    self.reader, engine, session, step, capture, record, **more
                )
                elapsed = perf_counter() - t
                packet = dict(
                    native=True,
                    reader=self.reader,
                    release=pin,
                    input=self._channel,
                    question_input=channel,
                    offered_previous=bool(previous),
                    restore_s=0.0,
                    warm_s=elapsed,
                    seconds=elapsed,
                    strips=record.strips,
                    blobs=record.blobs,
                    **data,
                )
                if self._document is not None:
                    packet["document"] = deepcopy(self._document)
                return Reading._receive(packet)
            except BaseException:
                session.last, session.prior, session.count = state
                raise
