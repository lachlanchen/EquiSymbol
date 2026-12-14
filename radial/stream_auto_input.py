"""Resolve the verified image front end for the ordinary reader and visual writer."""

from __future__ import annotations

import json
from pathlib import Path

from .glyph_input import GlyphInput
from .stream_selection_base import ROOT, asset
from .stream_one_sign import Sensor, AutoInput, EVIDENCE, WEIGHTS, DESIGN

DECISION = "ffbc0e9b0d94a49bdb738b7d5d80c4ca7354352653384f33e563f6c3ba696aef"


def load(*, decision=None, root=ROOT, device="cpu"):
    """Resolve locally, refusing changes to selected weights or camera comparisons."""
    if decision is None:
        from . import stream_sign_sensor, stream_sign_layout

        if stream_sign_sensor.DECISION:
            return stream_sign_sensor.load(root=root, device=device)

        if stream_sign_layout.DECISION:
            return stream_sign_layout.load(root=root, device=device)
    pin = DECISION if decision is None else decision
    if not pin:
        raise ValueError("Supply a released single-sign decision.")
    root = Path(root).resolve()
    record = json.loads(asset(root, EVIDENCE / "result.json", pin).read_bytes())
    code = record["code"]
    for k in ("radial/glyph_input.py", "radial/stream_image_input.py"):
        asset(root, k, code[k])
    camera = record["camera"]
    from .glyph_input import select

    choice = select(camera, root)
    if record["model"]["choice"] != choice:
        raise ValueError("Wrong page route.")
    checks = record["checks"]
    if (
        not checks
        or any(not isinstance(x, bool) for x in checks.values())
        or all(checks.values()) != record["eligible"]
    ):
        raise ValueError("Incomplete image comparison.")
    if not record["eligible"]:
        return GlyphInput(release=camera, device=device)
    fit = json.loads(asset(root, EVIDENCE / "fit.json", record["fit"]).read_bytes())
    cut = fit["calibration"]["threshold"]
    if (
        cut != record["threshold"]
        or fit["design"] != DESIGN
        or fit["weights"] != record["weights"]
        or not 0 < fit["parameters"] < 100000
    ):
        raise ValueError("Incompatible sign layer.")
    asset(root, "radial/stream_one_sign.py", fit["code"]["radial/stream_one_sign.py"])
    p = asset(root, WEIGHTS, fit["weights"])
    instance = Sensor.open(p, fit["weights"], cut, device=device)
    return AutoInput(instance, release=camera, device=device)
