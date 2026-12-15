"""Return an entire region as protected ink with provenance at every position.

The compact neural reader can propose short spans. An evidence ranker can
instead refer to the entire sentence or region, including much longer ones.
This module implements delivery only. Neither the transcript nor the coordinate
packet contributes to deciding which region to return.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from numbers import Integral

from ..continuous_page import Selection
from ..stream_folio import Folio, LIMIT
from ..stream_horizon import Span
from ..stream_scroll import WIDTH, Address
from .language import Copy, Lens, Reply, Tape


def _check(span):
    if not isinstance(span, Span) or span.length > LIMIT:
        raise ValueError("A reply must fit in one complete visual folio")


@dataclass(frozen=True)
class Quotation(Copy):
    """Bind a six-factor coordinate to the source, its location and the returned ink.

    A digest of the canonical packet prevents silent jumps to another identical
    occurrence, including after correction. These are consistency checks. A
    caller who can replace the digests can also construct other valid quotations.
    """

    address: str

    @classmethod
    def bind(cls, page, span):
        _check(span)
        if not isinstance(page, Tape) or span.stop > len(page):
            raise ValueError("This region is outside the source")
        packet = span.pack()
        pixels = Folio(page.cells[span.start : span.stop])
        return cls(page.fingerprint, packet, pixels.fingerprint, sha256(packet).hexdigest())

    def apply(self, tape):
        if not isinstance(tape, Tape) or tape.fingerprint != self.source:
            raise ValueError("Changed source")
        span, errors = Span.receive(self.packet)
        _check(span)
        packet = span.pack()
        if span.stop > len(tape) or sha256(packet).hexdigest() != self.address:
            raise ValueError("Changed location")
        visual = Folio(tape.cells[span.start : span.stop])
        if visual.fingerprint != self.expected:
            raise ValueError("Changed visual reply")
        # Use the existing provenance verifier on every contiguous portion.
        # Each portion has its own short address but no learned length decision.
        trace = []
        for i in range(span.start, span.stop, WIDTH):
            part = Address(i, min(span.stop - i, WIDTH))
            short = Selection(part.cells(tape.cells), part.pack(), i, 0.0)
            trace.extend(tape.doc.locate(short))
        if [entry["position"] for entry in trace] != list(range(span.start, span.stop)):
            raise ArithmeticError("Incomplete source trace")
        return Reply(
            visual,
            Lens(tape.doc.readings[span.start : span.stop]),
            "edge",
            tuple(trace),
            replace(self, packet=packet),
            tuple(map(int, errors)),
        )


def quote(tape: Tape, start: int, stop: int) -> Reply:
    """Return tape[start:stop] with a reusable address, even on an unnamed page."""
    if any(isinstance(n, bool) or not isinstance(n, Integral) for n in (start, stop)):
        raise ValueError("Use integer cell coordinates")
    span = Span(int(start), int(stop) - int(start))
    return Quotation.bind(tape, span).apply(tape)


def deliver(tape, selection):
    """Apply a visual evidence selection made on a single folio."""
    from .evidence import Selection as Region

    if not isinstance(selection, Region):
        raise TypeError("Expected a visual region selection")
    job = Quotation.bind(tape, selection.span)
    if job.expected != selection.visual.fingerprint:
        raise ValueError("Selection has different ink")
    return replace(job, packet=selection.packet).apply(tape)
