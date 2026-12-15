"""Load a complete visual continuation, with optional *post hoc* readings.

Categorical pens need only the camera, writer and the picture bank to write.
Neither the names nor the spelling reader participate in generating the stream.
The continuous control retains its separate Address projection at every step.
"""

from __future__ import annotations

from dataclasses import replace
from functools import cached_property
from pathlib import Path
import json
import torch
from safetensors.torch import load_file

from .. import glyph_law, stream_whole_ink
from ..stream_selection_base import ROOT, asset
from ..stream_whole_ink_desk import Unique
from . import redraw

BANK = "29dd4569ff5dbb6265fdc206dd9bb170924fe25b15a2deb03ed3359dc45e5791"
PUBLIC = Path("evidence/stream-v1/page-encoder/writing/glyph-law/")
LOCAL = Path(".local/stream-v1/page-encoder/writing/glyph-law/")
PROJECTION = Path(".local/stream-v1/ilm/redraw/projection.safetensors")
VARIANTS = {"dense": glyph_law.Dense, "shared": glyph_law.Shared}


def _restore(root, arm, pin, file):
    if arm not in (*VARIANTS, "repeat"):
        raise ValueError("Specify the terminal repeat, dense or shared writer")
    card = json.loads(asset(root, PUBLIC / arm / "fit.json", pin).read_bytes())
    if (
        card["arm"] != arm
        or card["initial"] != redraw.WEIGHTS
        or card["updates"] != 45147
        or card["active"] != 634132504
        or card["draws"] != 564935430
    ):
        raise ValueError("This release is not a full visual continuation")
    path = asset(root, LOCAL / arm / "writer.safetensors" if file is None else file, card["weights"])
    return path, card


class SurfacePen(redraw.FeedbackPen):
    """Same visual input/output interface. A separately verified continuation."""

    def __init__(self, arm, pin, *, root=ROOT, device="cpu", file=None):
        self.root = root = Path(root).resolve(strict=True)
        self.mode = arm
        self.device = device
        path, self.card = _restore(root, arm, pin, file)
        with torch.inference_mode(False), torch.random.fork_rng(devices=[]):
            canvas = None
            if arm in VARIANTS:
                canvas = VARIANTS[arm](stream_whole_ink.read_pictures(BANK, root=root))
            net = redraw.native.pen.Writer(canvas=canvas)
            eye = redraw.native.visual.camera(root=root, device=device)
        net.load_state_dict(load_file(str(path)), strict=True)
        variant = self.card["variant"]
        if (
            sum(p.numel() for p in net.parameters()) != variant["parameters"]
            or sum(p.numel() for p in net.paint.parameters()) != variant["paint"]
        ):
            raise ValueError("Incorrect parameter inventory")
        self.writer = redraw.native.Writer(eye, net.eval().requires_grad_(False).to(device))
        if arm == "repeat":
            projection = self.readout
            renderer = redraw.Renderer(self.ink.to(device), self.labels, projection.net)
            net.paint = redraw.ProjectedPaint(net.paint, renderer)

    @cached_property
    def readout(self):
        path = asset(self.root, PROJECTION, redraw.PAPER)
        data = load_file(str(path))
        if self.mode == "repeat":
            self.ink = data["palette"]
            self.labels = "".join(map(chr, data["codepoints"].tolist()))
        with torch.inference_mode(False), torch.random.fork_rng(devices=[]):
            head = redraw.native.visual.Names()
        head.load_state_dict({k[6:]: v for k, v in data.items() if k.startswith("names.")}, strict=True)
        return redraw.native.visual.Interpreter(head.eval().requires_grad_(False).to(self.device))

    @cached_property
    def exact(self):
        if self.mode == "repeat":
            return redraw.inverse(self.ink.numpy(), self.labels)
        return Unique.load(BANK, root=self.root).pairs

    def write(self, question, source=None, **kwargs):
        answer = super().write(question, source, **kwargs)
        trace = dict(answer.trace, weights=self.card["weights"], parent=redraw.WEIGHTS)
        return replace(answer, trace=trace)
