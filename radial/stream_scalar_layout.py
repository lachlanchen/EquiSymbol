"""Interpret the gaps in the stream. A rectangular cut always keeps its original position."""

from __future__ import annotations

from math import isfinite, log

from . import stream_flow as flow
from .stream_page_reading import Reading


def plan(layout, values, positions):
    """Supply only a box, method and row per observation. Ignore provisional camera text."""
    if not isinstance(values, str) or len(values) != len(positions):
        raise ValueError("Require one scalar at each original position")
    text = list(values)
    for j, (box, method, line) in enumerate(positions):
        if method == "layout":
            if box is not None:
                raise ValueError("A physical crop cannot be a layout separator")
            text[j] = "\n"
    return flow.read(layout, "".join(text), positions)


def interpret(layout, estimates, *, confidence=0.0):
    """Uncertain identities stay available as images, and can be read again."""
    if type(confidence) not in (float, int) or not 0 <= confidence <= 1:
        raise ValueError("Require a threshold in [0, 1]")
    page = estimates.original
    values = estimates.text
    if len(estimates.logp) != len(values) or not all(isfinite(p) and p <= 0 for p in estimates.logp):
        raise ValueError("Expected a log probability for each position")
    cut = log(confidence) if confidence else float("-inf")
    letters = tuple(c if p >= cut else None for c, p in zip(values, estimates.logp, strict=True))
    fields = [(g.box, g.method, g.line) for g in page.cells]
    raw = "".join(flow.UNKNOWN if c is None else c for c in letters)
    layout_plan = plan(layout, raw, fields)
    surface = layout_plan.apply(values=raw)
    layout_indices = {v.at for v in layout_plan.breaks}
    chosen = tuple(
        c if i in layout_indices else letters[i]
        for c, i in zip(surface.value, surface.positions, strict=True)
    )
    return Reading(page, letters, layout_plan, chosen, surface, "learned")
