"""Terminal shifted readers adapted to paired script changes. No conversion dictionary at inference."""

from __future__ import annotations

import json
from pathlib import Path

from safetensors.torch import load_file

from .stream_glance_reader import Reader, FOLDER, Selector
from .stream_selection_base import ROOT, asset

STUDY = FOLDER / "parallel"
ARMS = ("replay", "more", "together")


def load(arm, fit, *, root=ROOT, device="cpu", weights=None, compiled=None):
    if arm not in ARMS:
        raise ValueError("A signed print-pair continuation is required")
    root = Path(root).resolve()
    record = json.loads(asset(root, STUDY / (arm + ".json"), fit).read_bytes())
    net = Selector("shift")
    if (
        record["arm"] != arm
        or record["steps"] != record["total"]
        or record["parameters"] != net.dimensions()["total"]
    ):
        raise ValueError("Unexpected condition")
    path = asset(root, record["file"] if weights is None else weights, record["weights"])
    net.load_state_dict(load_file(str(path)), strict=True)
    return Reader(net.eval().requires_grad_(False).to(device), fit=fit, compiled=compiled)
