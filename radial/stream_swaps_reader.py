"""Restore the 381,666-weight reader after the exchange continuation."""

from pathlib import Path
from safetensors.torch import load_file
from .stream_glance_reader import Reader, asset, ROOT
from .stream_glance import Selector
from .stream_exchange_risk import ARMS
import json


def layer(arm, fit, *, root=ROOT, weights=None, device="cpu"):
    if arm not in ARMS or not fit:
        raise ValueError("Specify one terminal reader and its SHA-256")
    root = Path(root).resolve()
    path = asset(root, Path("evidence/stream-v1/page-encoder/glance/swaps") / (arm + ".json"), fit)
    report = json.loads(path.read_bytes())
    if (
        report["arm"] != arm
        or report["steps"] != report["total"]
        or report["steps"] != 8192
        or report["parameters"] != 381666
    ):
        raise ValueError("Different architecture or incomplete training")
    state = asset(root, report["file"] if weights is None else weights, report["weights"])
    net = Selector("shift")
    net.load_state_dict(load_file(str(state)), strict=True)
    return net.to(device).eval().requires_grad_(False)


def load(arm, fit, **kwargs):
    return Reader(layer(arm, fit, **kwargs), fit=fit)
