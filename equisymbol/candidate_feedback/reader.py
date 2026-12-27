"""Candidate feedback over pictured pages, including the original answer pixels."""

from equisymbol.branches import network as layouts, optics, runtime
from equisymbol.ink_span import camera
import torch
from . import network


class Reader:
    def __init__(self, model, mode="predict"):
        if mode not in ("predict", "open", "relay"):
            raise ValueError("Expected a fitted feedback reader")
        self.model = model
        self.mode = mode

    @torch.inference_mode()
    def read(self, page, *, hide="none"):
        gray = camera.gray(page)
        try:
            obs = optics.read_scan(self.model.optical, gray)
        except optics.Unreadable as err:
            return runtime.failed(err)
        vectors = optics.project(self.model.optical, self.model.language, obs.vectors)
        schedule = layouts.plan([obs.widths])
        kind = "open" if self.mode == "open" else "relay"
        if hide == "feedback":
            kind, hide = "shared", "none"
        reading = network.read(self.model.language, vectors, schedule, kind, hide=hide)
        return runtime.outcome(gray, obs, reading.scores[0].cpu(), schedule.work)
