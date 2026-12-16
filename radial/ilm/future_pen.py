"""Student export from the forecast experiment. No teacher or predictor at inference."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from . import surfaces as model

ARMS = ("detached", "displaced", "ahead")
PROTOCOL = "a6d4283ee0c4b91d9b4432cdaa4706495037dfc398d1475d8c0e26227fce25a7"


def _receipt(arm, release, root):
    if arm not in ARMS:
        raise ValueError("Unknown visual forecast condition")
    path = model.asset(root, model.PUBLIC / "future" / arm / "fit.json", release)
    card = json.loads(path.read_bytes())
    schedule = card["schedule"]
    parent = json.loads(model.asset(root, model.PUBLIC / "shared/fit.json", card["parent"]).read_bytes())
    if (
        card["arm"] != arm
        or card["initial"] != parent["weights"]
        or parent["arm"] != "shared"
        or parent["initial"] != model.redraw.WEIGHTS
        or card["forecast"] != PROTOCOL
        or card["updates"] not in (15049, 30098, 45147)
        or card["updates"] != schedule["updates"]
        or card["order"] != schedule["ordered"]
        or card["active"] != schedule["actions"]
        or any(card[k] != schedule["counts"][k] for k in ("draws", "active", "eligible"))
        or card["draws"] != card["checked_pixels"]
        or card["moved"] != (schedule["counts"]["rotatable"] if arm == "displaced" else 0)
        or card["predictor"]["retained_for_inference"] is not False
        or card["horizon"] != 8
        or card["coefficient"] != 0.5
    ):
        raise ValueError("Incomplete or mismatched future-change release")
    return card


class FuturePen(model.SurfacePen):
    """A categorical writer trained with an optional forecast gradient."""

    def __init__(self, arm, release, *, root=model.ROOT, device="cpu", file=None):
        self.root = root = Path(root).resolve(strict=True)
        self.card = _receipt(arm, release, root)
        self.mode = arm
        self.device = device
        where = model.LOCAL / "future" / arm / "writer.safetensors" if file is None else file
        path = model.asset(root, where, self.card["weights"])
        with torch.inference_mode(False), torch.random.fork_rng(devices=[]):
            net = model.redraw.native.pen.Writer(
                canvas=model.glyph_law.Shared(
                    model.stream_whole_ink.read_pictures(model.BANK, root=root)
                )
            )
            eye = model.redraw.native.visual.camera(root=root, device=device)
        net.load_state_dict(load_file(str(path)), strict=True)
        n = sum(p.numel() for p in net.parameters())
        if n != self.card["variant"]["parameters"] or n != 54683238:
            raise ValueError("Unexpected visual architecture")
        self.writer = model.redraw.native.Writer(eye, net.eval().requires_grad_(False).to(device))

    def write(self, question, source=None, **kwargs):
        reply = super().write(question, source, **kwargs)
        return replace(
            reply,
            trace=dict(
                reply.trace,
                parent=self.card["initial"],
                original=model.redraw.WEIGHTS,
                forecast_head=False,
            ),
        )
