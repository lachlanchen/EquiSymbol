"""Load a complete additional reader. Only its learned state and incoming pictures are needed."""

import json
from pathlib import Path

from safetensors.torch import load_file

from .stream_glance_reader import Reader, FOLDER
from .stream_question_innovation import Admission, ARMS
from .stream_selection_base import ROOT, asset

STUDY = FOLDER / "innovation"


def load(arm, fit, *, approximation=False, root=ROOT, device="cpu", weights=None, compiled=None):
    if arm not in ARMS or (approximation and arm != "ridge"):
        raise ValueError("The scalar approximation diagnostic requires the fitted matrix model")
    root = Path(root).resolve()
    record = json.loads(asset(root, STUDY / (arm + ".json"), fit).read_bytes())
    net = Admission("scalar" if approximation else arm)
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
