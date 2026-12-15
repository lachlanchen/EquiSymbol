"""Load a frozen reader with ordered visual anchors. Only its learned state and incoming pictures are needed."""

import json
from pathlib import Path

from safetensors.torch import load_file

from .stream_glance_reader import Reader, FOLDER
from .stream_anchor_field import Anchored, ARMS
from .stream_selection_base import ROOT, asset

STUDY = FOLDER / "anchors"


def load(arm, fit, *, unrestricted=False, root=ROOT, device="cpu", weights=None, compiled=None):
    if arm not in ARMS or (unrestricted and arm != "ordered"):
        raise ValueError("Removing order is a diagnostic on the fitted ordered model")
    root = Path(root).resolve()
    record = json.loads(asset(root, STUDY / (arm + ".json"), fit).read_bytes())
    net = Anchored("unrestricted" if unrestricted else arm)
    if (
        record["arm"] != arm
        or record["steps"] != record["total"]
        or record["steps"] != 14830
        or record["parameters"] != net.dimensions()["total"]
        or record["served"] != record["parameters"]
    ):
        raise ValueError("Incorrect or incomplete model")
    path = asset(root, record["file"] if weights is None else weights, record["weights"])
    net.load_state_dict(load_file(str(path)), strict=True)
    return Reader(net.eval().requires_grad_(False).to(device), fit=fit, compiled=compiled)
