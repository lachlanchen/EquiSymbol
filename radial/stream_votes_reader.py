"""Load exactly the served visual weights. Auxiliary training need not enlarge the reader."""

from __future__ import annotations

import json
from pathlib import Path
from safetensors.torch import load_file

from .stream_interval_votes import Votes, ARMS
from .stream_glance_reader import Reader, Selector, FOLDER
from .stream_selection_base import ROOT, asset

STUDY = FOLDER.parent / "intervals"


def load(arm, fit, *, root=ROOT, device="cpu", weights=None, compiled=None):
    if arm not in ARMS:
        raise ValueError("Use teach or vote")
    root = Path(root).resolve()
    doc = json.loads(asset(root, STUDY / f"{arm}.json", fit).read_bytes())
    layer = Selector("shift")
    if arm == "vote":
        layer = Votes(layer)
    if (
        doc["arm"] != arm
        or doc["steps"] != doc["total"]
        or doc["total"] != 14830
        or doc["parameters"] != 394211
        or doc["served"] != sum(p.numel() for p in layer.parameters())
    ):
        raise ValueError("Wrong objective or incomplete training")
    file = asset(root, doc["file"] if weights is None else weights, doc["weights"])
    layer.load_state_dict(load_file(str(file)), strict=True)
    return Reader(layer.eval().requires_grad_(False).to(device), fit=fit, compiled=compiled)
