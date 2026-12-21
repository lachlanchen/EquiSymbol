"""Read a visual page uniformly or allocate an extra look from an overview.

The utility is evaluated over physical sites. A second look is taken directly
from the original RGB pixels. A single unlabelled glyph carries those pixels
back to the caller. Output decisions use the ordinary visual surface.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from equisymbol import optimal_view as opt
from . import reading_field as f

UNIFORM = {"whole": f.WHOLE, "full1280": 1280, "full2560": 2560}
CONDITIONS = ("variable", "full1280", "full2560")


@dataclass
class Sight:
    coarse: Any
    observations: Any
    probability: Any
    view: dict
    crop: Any
    glyph: Any


def attend(net, proc, page, question, field):
    """Make a blind first pass. Training labels and output tokens are absent."""
    if field is None:
        raise ValueError("A fitted spatial contrast is required")
    overview = f.plane(proc, page, f.OVERVIEW)
    source = f.ask(proc, question, overview)
    prefix = f.prefill(net, source, watch=True)
    p = f.field(prefix.rows, f.shape(overview), field)
    view = opt.rectangle(p, page.size)
    crop = page.crop(view["box"])
    return Sight(overview, prefix.observed, p, view, crop, f.preserve(crop))


def prepare(net, proc, page, question, mode, field=None):
    """Return the model input and a reusable, optional location observation."""
    if mode in UNIFORM:
        return f.ask(proc, question, f.plane(proc, page, UNIFORM[mode])), None
    if mode != "variable":
        raise ValueError("Use a supported uniform budget or variable")
    gaze = attend(net, proc, page, question, field)
    request = f.ask(proc, question, gaze.coarse, f.plane(proc, gaze.crop, f.ZOOM))
    return request, gaze


def read(net, proc, page, question, mode, field=None, *, before_feedback=None):
    request, gaze = prepare(net, proc, page, question, mode, field)
    return f.answer(net, f.prefill(net, request), before_feedback=before_feedback), gaze
