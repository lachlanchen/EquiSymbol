"""Retain one numerical page. Only the physical page can be shared between questions."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from types import SimpleNamespace

import torch

from . import paragraph_reader as pr
from . import turn_reader as turn
from . import mark_sheet as sheet
from .day import workbook
from .number_places import decimal


@dataclass(frozen=True)
class Calculation:
    """One inference, including the visible characters that supplied each operand."""

    result: pr.Answer
    view: object
    capture: object
    points: list
    prediction: object

    def issue(self, record):
        out = self.result
        meta = record.add("answer", out.ink)
        if meta["packet"] != workbook.digest(out.packet().payload):
            raise ArithmeticError("Calculation packet drift")
        changed = record.capture(self.view, len(self.view.question))
        if self.capture is not None:
            source = self.capture
            record.add("capture", source.stream(0, len(source)), field=source)
        locations = []
        for j, x in enumerate(out.operands):
            quote = x.units is None
            locations.append(
                record.span(
                    self.view,
                    x.start,
                    x.stop,
                    "quote" if quote else "operand",
                    source=x.source,
                    operand=None if quote else decimal(x.units),
                )
            )
            if x.source != x.proposed:
                record.add("original" if quote else f"operand{j+1}", x.source)
        return dict(
            action=out.operation,
            used_previous=False,
            locations=locations,
            changed=changed,
            windows=len(self.view.windows),
            candidates=len(self.points),
            mass=float(out.decision.mass),
        )


class Numbers:
    """The summary is confined to one open passage and one CPU model.

    A question has its own optical field. No pending answer, decision or
    previous question is available to the next computation.
    """

    @torch.inference_mode()
    def __init__(self, engine, paper, *, retain=True):
        self._access = RLock()
        self._model = engine
        with engine.eye.lock:
            sys = engine.eye.system
            self._page = turn.Page(sys, pr.content(paper))
            if retain and self._page.photo:
                if (
                    sys.device.type != "cpu"
                    or sys.keys.dtype != torch.float32
                    or sys.contraction is not sheet.sequential
                    or getattr(sys._moments, "__func__", None)
                    is not sheet._PageReader._moments
                ):
                    raise ValueError("Unexpected numerical camera")
                _, _, _, gaps, states = self._page.data
                self._page.system = sheet._View(sys, sheet._Field(states, gaps))

    def __enter__(self):
        with self._access:
            self._active()
            return self

    def __exit__(self, *_):
        self.close()

    def _active(self):
        if self._model is None:
            raise ValueError("Page is closed")
        return self._model

    def close(self):
        with self._access:
            self._model = None
            self._page = None

    @property
    def extra_bytes(self):
        with self._access:
            self._active()
            return sheet.retained_bytes(SimpleNamespace(page=self._page))

    def reset(self):
        """No linguistic state is kept. This also checks that the page is open."""
        with self._access:
            self._active()

    @torch.inference_mode()
    def inspect(self, prompt):
        with self._access:
            model = self._active()
            eye = model.eye
            with eye.lock:
                ask, physical = workbook.observe_question(eye, pr.content(prompt))
                query = pr.read_question(eye, ask)
                view = self._page.observe(query)
                output, points, prediction = model.inspect(view)
                return Calculation(output, view, physical, points, prediction)

    def ask(self, prompt, record):
        return self.inspect(prompt).issue(record)
