"""Decide at load time whether individual photographs can bypass page cutting."""

from __future__ import annotations
import json
from pathlib import Path

from .glyph_input import select, GlyphInput
from .stream_one_sign import Sensor, AutoInput, EVIDENCE, WEIGHTS
from .stream_selection_base import ROOT, asset

DECISION = "3885e749ad92af44df8c63bc1c2f31df09e58e622570c6a455a3e77e78e4cec4"
PROTOCOL = "7015bfea7f529ab6a52ea3f5775f22d2d6869577e1be63371bf6a418ded5fee0"
MATERIAL = "7f21362631f2fa3800064ac6ea389c05c0467b9853c4778fcf953fc5f0f59763"


def checked(root, name, pin):
    return json.loads(asset(root, EVIDENCE / "layout" / (name + ".json"), pin).read_bytes())


def load(root=ROOT, device="cpu", decision=None):
    root = Path(root).resolve()
    pin = DECISION if decision is None else decision
    if not pin:
        raise ValueError("No verified capture decision")
    run = checked(root, "result", pin)
    camera = run["camera"]
    for k in ("radial/stream_image_input.py", "radial/glyph_input.py"):
        asset(root, k, run["code"][k])
    choice = select(camera, root)
    gates = run["checks"]
    if (
        not gates
        or not all(isinstance(v, bool) for v in gates.values())
        or run["eligible"] is not all(gates.values())
        or run["model"]["choice"] != choice
    ):
        raise ValueError("Unverified camera choice")
    if not run["eligible"]:
        return GlyphInput(release=camera, device=device)
    state = checked(root, "fit", run["fit"])
    frozen = checked(root, "freeze", run["predictions"])
    cut = state["calibration"]["threshold"]
    if (
        state["weights"] != run["weights"]
        or state["material"] != MATERIAL
        or state["design"] != PROTOCOL
        or state["parameters"] != 68889
        or frozen["fit"] != run["fit"]
        or frozen["threshold"] != cut
        or run["threshold"] != cut
    ):
        raise ValueError("Incompatible single-sign layer")
    asset(root, "radial/stream_one_sign.py", state["code"]["radial/stream_one_sign.py"])
    file = asset(root, WEIGHTS, state["weights"])
    return AutoInput(
        Sensor.open(file, state["weights"], cut, device=device), release=camera, device=device
    )
