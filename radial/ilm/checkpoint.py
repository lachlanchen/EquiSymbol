"""Restore a verified writer from one checkpoint plus the installed camera.

The two categorical heads require no labels for feedback. The older
continuous writer needs the learned spelling projector inside its loop.
"""

from __future__ import annotations

from dataclasses import replace
from functools import cached_property
from pathlib import Path

import numpy as np
from safetensors import safe_open, SafetensorError
from safetensors.torch import load_file
import torch

from .. import glyph_law
from ..stream_selection_base import ROOT, asset
from ..stream_whole_ink import read_pictures
from ..stream_whole_ink_desk import Unique
from . import redraw
from .pen import FILES, INVERSE
from .surfaces import BANK


def _checked(file, digest):
    path = Path(file).expanduser().resolve(strict=True)
    if not path.is_file() or not isinstance(digest, str):
        raise ValueError("Provide a regular checkpoint and its published SHA-256")
    return asset(path.parent, path.name, digest)


def _head(keys):
    layouts = {
        "paint.paint.0.weight": "address",
        "paint.rows.weight": "dense",
        "paint.root.weight": "shared",
    }
    kinds = [value for key, value in layouts.items() if key in keys]
    if len(kinds) != 1:
        raise ValueError("Expected one supported visual readout")
    return kinds[0]


def identify(file, sha256):
    """Require the caller's pin before opening a tensor header or restoring weights."""
    path = _checked(file, sha256)
    try:
        with safe_open(path, framework="np") as state:
            return _head(state.keys())
    except SafetensorError as exc:
        raise ValueError("Not a visual writer checkpoint") from exc


class CheckpointPen(redraw.FeedbackPen):
    """Load exactly one released or independently trained visual writer.

    For a forecast continuation the architecture is still 'shared'.
    The pin identifies the weights. The architecture cannot identify a
    training intervention or its quality.
    """

    def __init__(self, file, sha256, *, device="cpu", projection=None):
        path = Path(file).expanduser().resolve(strict=True)
        self.mode = identify(path, sha256)
        self.digest = sha256
        self.device = device
        self.projection = projection
        if self.mode == "address" and projection is None:
            raise ValueError("Continuous feedback requires projection.safetensors")
        self.reader = None
        if projection is not None:
            self.reader = _checked(projection, redraw.PAPER)
        with torch.inference_mode(False), torch.random.fork_rng(devices=[]):
            canvas = None
            if self.mode != "address":
                cls = glyph_law.Shared if self.mode == "shared" else glyph_law.Dense
                canvas = cls(read_pictures(BANK, file=FILES / "paint.u8"))
            net = redraw.native.pen.Writer(canvas=canvas)
            eye = redraw.native.visual.camera(device=device)
        state = load_file(str(path), device="cpu")
        if any(not t.is_floating_point() or not bool(torch.isfinite(t).all()) for t in state.values()):
            raise ValueError("Expected finite floating point weights")
        try:
            net.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            raise ValueError("Checkpoint does not match the visual writer") from exc
        del state
        self.parameters = sum(p.numel() for p in net.parameters())
        self.writer = redraw.native.Writer(eye, net.eval().requires_grad_(False).to(device))
        if self.mode == "address":
            interpreter = self.readout
            renderer = redraw.Renderer(self.ink.to(device), self.labels, interpreter.net)
            net.paint = redraw.ProjectedPaint(net.paint, renderer)

    @cached_property
    def readout(self):
        if self.reader is None:
            raise ValueError("No optional spelling projector was requested")
        photo = load_file(str(_checked(self.reader, redraw.PAPER)))
        if self.mode == "address":
            self.ink = photo["palette"]
            self.labels = "".join(map(chr, photo["codepoints"].tolist()))
        with torch.inference_mode(False), torch.random.fork_rng(devices=[]):
            head = redraw.native.visual.Names()
        head.load_state_dict({k[6:]: v for k, v in photo.items() if k.startswith("names.")}, strict=True)
        return redraw.native.visual.Interpreter(head.eval().requires_grad_(False).to(self.device))

    @cached_property
    def exact(self):
        if self.mode == "address":
            return redraw.inverse(self.ink.numpy(), self.labels)
        reverse = asset(ROOT, FILES / "unambiguous.i32", INVERSE).read_bytes()
        table = torch.from_numpy(np.frombuffer(reverse, dtype="<i4").astype(np.int32, copy=True))
        pictures = read_pictures(BANK, file=FILES / "paint.u8")
        if len(table) != len(pictures) or int((table >= 0).sum()) != 37515:
            raise ValueError("Unexpected reverse table")
        return Unique(pictures, table).pairs

    def write(self, question, source=None, *, project=True, **options):
        use_reader = project and self.reader is not None
        reply = super().write(question, source, project=use_reader, **options)
        if project and not use_reader:
            labels = tuple(
                self.exact.get(redraw.native.read_bytes(c)) if p["action"] == "draw" else None
                for c, p in zip(reply.visual.cells, reply.origin, strict=True)
            )
            reply = replace(reply, projection=redraw.Lens(labels))
        return replace(
            reply,
            trace=dict(
                reply.trace,
                weights=self.digest,
                readback="learned" if use_reader else ("exact" if project else "none"),
                feedback="projected" if self.mode == "address" else "pictures",
            ),
        )
