"""Verify and restore whole-image capture with a full-resolution veto."""

from __future__ import annotations

import json
from pathlib import Path

from .glyph_input import GlyphInput, select
from .stream_ink_crossings import Capture
from .stream_one_sign import Sensor, WEIGHTS, EVIDENCE
from .stream_selection_base import ROOT, asset

DECISION = "fd5973c6eab7e690cca9152f8dcc890000bdea46efc43699e1dc4484b02cee1e"
RULE = "fcff8b550108f6a2a1c431ff61b217305e689ab48faa2f912094dd41f02b7b56"
ORIGINAL = "3885e749ad92af44df8c63bc1c2f31df09e58e622570c6a455a3e77e78e4cec4"
TRAIN = "7018f0288264cd2dbeb10a21d051029b2c569cdf3f6436af619ee7ebf8f36105"
LAYOUT = EVIDENCE / "layout"


def verified(root, filename, digest):
    return json.loads(asset(root, filename, digest).read_bytes())


def load(*, root=ROOT, device="cpu", decision=None):
    root = Path(root).resolve()
    here = LAYOUT / "crossings"
    key = DECISION if decision is None else decision
    if not key:
        raise ValueError("Supply a verified capture result")
    result = verified(root, here / "result.json", key)
    checks = result["checks"]
    if (
        not checks
        or any(not isinstance(v, bool) for v in checks.values())
        or result["eligible"] is not all(checks.values())
    ):
        raise ValueError("Incomplete crossed-ink checks")
    if result["layout"] != ORIGINAL or result["fit"] != TRAIN:
        raise ValueError("Unexpected layout fit")
    previous = verified(root, LAYOUT / "result.json", ORIGINAL)
    if (
        result["camera"] != previous["camera"]
        or select(result["camera"], root) != result["model"]["choice"]
    ):
        raise ValueError("Incorrect page camera")
    for k in ("radial/glyph_input.py", "radial/stream_image_input.py"):
        asset(root, k, result["programs"][k])
    if not result["eligible"]:
        return GlyphInput(release=result["camera"], device=device)
    freeze = verified(root, here / "freeze.json", result["release"])
    calibration = verified(root, here / "calibration.json", result["selection"])
    train = verified(root, LAYOUT / "fit.json", TRAIN)
    bind = calibration["bindings"]
    if (
        bind["network"] != TRAIN
        or bind["earlier"] != ORIGINAL
        or bind["design"] != RULE
        or freeze["calibration"] != result["selection"]
        or train["parameters"] != 68889
        or train["calibration"]["threshold"] != result["threshold"]
        or any(x["weights"] != result["weights"] for x in (train, freeze, calibration, previous))
    ):
        raise ValueError("Incompatible optical checkpoint")
    for path in (
        "radial/stream_one_sign.py",
        "radial/stream_ink_crossings.py",
        "radial/stream_folio.py",
    ):
        asset(root, path, bind["files"][path])
    selection = calibration["selection"]
    grouped = selection["groups"]
    limit = result["limit"]
    if (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or limit < 0
        or set(grouped) != {"type", "hanziyuan", "obimd", "evobc"}
        or any(v["rank"] != min(v["n"], (199 * (v["n"] + 1) + 199) // 200) for v in grouped.values())
        or sum(v["n"] for v in grouped.values()) != 14700
        or limit != max(v["limit"] for v in grouped.values())
        or limit != selection["limit"]
        or limit != freeze["limit"]
    ):
        raise ValueError("Unverified crossing threshold")
    file = asset(root, WEIGHTS, result["weights"])
    eye = Sensor.open(file, result["weights"], result["threshold"], device=device)
    return Capture(eye, limit, release=result["camera"], device=device)
