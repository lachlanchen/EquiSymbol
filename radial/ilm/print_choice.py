"""Read the renderer's choice after printing. The model still consumes only pixels."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from functools import cached_property

import numpy as np
import torch

from .choices import GlyphBank
from .redraw import FeedbackPen, FOLDER, native
from ..stream_folio import Glyph


def bank(ink, labels):
    """Create the same opaque grayscale RGBA cells as the writer, in row order."""
    if ink.dtype != torch.uint8 or ink.shape != (len(labels), 256):
        raise ValueError("Need the actual single-face print table")

    def rows():
        for begin in range(0, len(labels), 1024):
            x = ink[begin : begin + 1024].cpu().numpy()
            pixels = np.empty((*x.shape, 4), dtype=np.uint8)
            pixels[:, :, :3] = 255 - x[:, :, None]
            pixels[:, :, 3] = 255
            for j, p in enumerate(pixels):
                yield labels[begin + j].encode("utf8"), Glyph(16, 16, p.tobytes())

    return GlyphBank(rows())


class Recorder:
    """One ledger per call context. Capture on the output side of the renderer."""

    def __init__(self, renderer):
        self.renderer = renderer
        self.active = ContextVar("printed rows", default=None)

    @contextmanager
    def record(self):
        current = []
        token = self.active.set(current)
        try:
            yield current
        finally:
            self.active.reset(token)

    def pick(self, marks):
        result = self.renderer.pick(marks)
        out = self.active.get()
        if out is not None:
            out.append((marks, result.row, result.ties))
        return result


def audit_rows(records):
    if not records:
        raise ValueError("No recorded actions")
    # One transfer for the two integers per step, including unused speculative proposals.
    return torch.stack([torch.stack((index, ties), -1) for _, index, ties in records], 1).cpu().tolist()


def emitted(trace, seen):
    if len(trace) > len(seen):
        raise ValueError("Missing print states")
    sequence = []
    tied = 0
    for event, (row, ties) in zip(trace, seen):
        if event["offset"] != len(sequence):
            raise ValueError("Invalid answer offsets")
        if event["verb"] == native.pen.DRAW:
            if event["width"] != 1 or ties < 1:
                raise ValueError("Malformed printed address")
            sequence.append(row)
            tied += int(ties > 1)
        else:
            sequence.extend([None] * event["width"])
    return tuple(sequence), tied


class ChoicePen(FeedbackPen):
    """Use exactly the frozen Address path. Keep a reversible side record on request."""

    def __init__(self, folder=FOLDER, *, device="cpu"):
        super().__init__(folder, device=device, mode="address")
        paint = self.writer.model.paint
        self.capture = Recorder(paint.renderer)
        paint.renderer = self.capture

    @cached_property
    def choice_bank(self):
        return bank(self.ink, self.labels)

    def write(self, *args, **kwargs):
        if not kwargs.get("project", True):
            return super().write(*args, **kwargs)
        with self.capture.record() as records:
            reply = super().write(*args, **kwargs)
        (seen,) = audit_rows(records)
        ids, tied = emitted(reply.trace["events"], seen)
        choices = self.choice_bank.pack(reply.visual, ids)
        if self.choice_bank.unpack(reply.visual, choices) != ids:
            raise ArithmeticError("A choice changed during encoding")
        return replace(reply, trace=dict(reply.trace, choices=choices, choice_ties=tied))
