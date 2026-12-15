"""Read one autoregressive draft twice without duplicating the backbone."""

from __future__ import annotations

from copy import copy
from dataclasses import replace
import torch

from .. import stream_written_page as writing
from ..stream_folio import Folio
from .refinement import Drafts, Refinement, check


def _archive(original, final):
    changed = check(original.decisions, final.decisions)
    trace = original.trace()
    edits = [
        dict(step=j, position=trace[j]["offset"], stamp=original.decisions.events[j].ink.hex())
        for j in changed
    ]
    return dict(
        draft=original.cells.strip_labels().fingerprint,
        output=final.cells.strip_labels().fingerprint,
        previous=edits,
        events=trace,
        boundaries=writing.boundary(original.parts),
    )


def draft(ink, record):
    """Recover the recurrent visual history. Use its own boundaries to resume."""
    if (
        not isinstance(ink, Folio)
        or not isinstance(record, dict)
        or record.get("output") != ink.fingerprint
    ):
        raise ValueError("Provide the emitted visual strip and its emission record")
    raw = list(ink.cells)
    previous = -1
    for row in record["previous"]:
        step, pos = row["step"], row["position"]
        if (
            not isinstance(pos, int)
            or isinstance(pos, bool)
            or not previous < pos < len(raw)
            or not isinstance(step, int)
            or isinstance(step, bool)
            or not 0 <= step < len(record["events"])
        ):
            raise ValueError("Invalid drawing coordinates")
        item = record["events"][step]
        if (item["offset"], item["width"], item["verb"]) != (pos, 1, writing.pen.DRAW):
            raise ValueError("Inconsistent original step")
        b = bytes.fromhex(row["stamp"])
        if len(b) != writing.pen.AREA:
            raise ValueError("Expected one original stamp")
        raw[pos] = writing.square(b)
        previous = pos
    result = Folio(tuple(raw)).strip_labels()
    if result.fingerprint != record["draft"]:
        raise ValueError("Draft differs from generation history")
    if len(record["events"]) <= 2047:
        writing.reenter(result, record["boundaries"])
    return result


class _OneCall:
    def __init__(self, writer, head, inspect):
        self.writer = writer
        self.head = head
        self.inspect = inspect
        self.receipt = None

    @torch.inference_mode()
    def write(self, page, *, prefix=(), **options):
        w = self.writer
        view = writing.observe(w.camera, [page], w.device)
        prior = writing.feedback(w.camera, prefix, w.device)
        captured = Drafts.predict(w.model, view, prefix=prior, **options)
        (original,) = captured.render([page])
        (final,) = captured.render([page], self.head)
        self.receipt = _archive(original, final)
        if self.inspect is not None:
            self.inspect(page, captured, original, final)
        return final


class SecondInk:
    """Emit a reviewed glyph strip. The visual draft alone drives the recurrent state.

    A parent FeedbackPen can be shared with the original application. State is
    local to this call. An optional auditor receives the observations only
    after both emissions and the draft record have been constructed.
    """

    def __init__(self, parent, head, identity, *, inspect=None):
        if not isinstance(head, Refinement) or not identity or parent.mode != "address":
            raise ValueError("Use a pinned head and a print feedback pen")
        self.parent = parent
        self.head = head
        self.identity = identity
        self.inspect = inspect

    @classmethod
    def load(cls, parent, file, pin, **options):
        return cls(parent, Refinement.load(file, pin, device=parent.writer.device), pin, **options)

    def write(self, question, source=None, **options):
        proxy = copy(self.parent)
        op = _OneCall(proxy.writer, self.head, self.inspect)
        proxy.writer = op
        answer = proxy.write(question, source, **options)
        record = dict(op.receipt, weights=self.identity, rank=self.head.rank)
        if record["output"] != answer.visual.fingerprint:
            raise ValueError("Commit changed during visual projection")
        return replace(answer, trace=dict(answer.trace, emission=record))
