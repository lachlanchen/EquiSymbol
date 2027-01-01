"""Feed saved readings to the shared question model. Retain the observed ink at each index."""

from __future__ import annotations

from time import perf_counter

from ..paired_stream import MAGIC
from ..stream_camera import Observation, Located
from . import workbook as w, paragraphs, reader
from .desk import BadInput, check
from .unified_answers import Unified

# Inspect only a multiple of three bytes. The usual field reader still checks
# the entire frame, both layers, their checksums, lengths and aligned cuts.
_TAG = w.encode(MAGIC[:6])


def supplied(row):
    if row.get("reader") not in ("unified", reader.KEY):
        return False
    for field in ("page", "question"):
        item = row.get(field)
        if isinstance(item, dict) and item.get("kind") == "pixels":
            s = item.get("data")
            if isinstance(s, str) and s.startswith(_TAG):
                return True
    return False


class Aligned:
    def __init__(self, base):
        self.base = base

    def read(self, page, question):
        # The model sees only the proposed marks. Quotations keep the original
        # rectangles at exactly the same addresses. No rerender from Unicode.
        observed = page if isinstance(page, Observation) else None
        capture = question if isinstance(question, Observation) else None
        if observed is not None:
            _, seen = observed.packets()
            page = self.base.open(seen.payload)
            if (
                page.photo
                or page.n != len(observed)
                or page.field.stream(0, page.n, proposed=True) != observed.visual
            ):
                raise BadInput("page")
            page.field = Located(observed, page.field)
        if capture is not None:
            _, seen = capture.packets()
            question = seen.payload
        reply, view, photo = self.base.read(page, question)
        if capture is not None:
            if photo is not None or view.question != capture.visual:
                raise BadInput("question")
            photo = capture
        return reply, view, photo


class FromPair(Unified):
    """Keep the same physical quote and numerical operation checks as live input."""

    def __init__(self, parent):
        self.engine = Aligned(parent.engine)


def answer(desk, row, pulse, cancel):
    import torch

    with desk.lock, torch.inference_mode():
        clock = perf_counter()
        check(cancel)
        key = row["reader"]
        if row.get("previous") is not None:
            raise BadInput("previous")
        opened, index = paragraphs.reopen(row)
        lap = perf_counter()
        (fmt, page), (channel, question), _ = w.inputs(dict(opened, reader="printed"))
        if "paired" not in (fmt, channel):
            raise BadInput("request")
        if pulse and desk.key != key:
            pulse("restore")
        before = perf_counter()
        cold = desk.load(key)
        ready = perf_counter()
        check(cancel)
        if pulse:
            pulse("read")
        out = w.Record()
        r = FromPair(desk.engine).respond(page, question, out, cancel)
        check(cancel)
        end = perf_counter()
        pin = reader.PIN if key == reader.KEY else w.READERS[key]["pin"]
        record = dict(
            native=True,
            reader=key,
            release=pin,
            input=fmt,
            question_input=channel,
            offered_previous=False,
            restore_s=ready - before if cold else 0.0,
            warm_s=end - ready,
            seconds=end - clock,
            reopened=index,
            strips=out.strips,
            blobs=out.blobs,
            **r,
        )
        paragraphs.attach(record)
        record["paragraph_s"] = lap - clock + perf_counter() - end
        check(cancel)
        return record
