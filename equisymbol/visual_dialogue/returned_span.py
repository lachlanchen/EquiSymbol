"""Predict a visible return from the prompt. No reference, search or task label."""

from hashlib import sha256
from pathlib import Path

from safetensors.torch import load
from . import writing_span as span

ROOT = Path("models/glyph-stream/returned-span")
FORECASTS = ("ordered", "inventory")


def read(name, pin, device="cpu", file=None):
    if name not in FORECASTS or not pin:
        raise ValueError("Specify a registered return predictor")
    raw = Path(file or ROOT / (name + ".safetensors")).read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError("Changed return predictor")
    state = load(raw)
    if set(state) != {name}:
        raise ValueError("Unexpected forecast")
    return span.inspect(state[name]).to(device)


def controller(plane, pin, name="ordered", file=None):
    """Capture just one frozen Plane and one scalar linear functional."""
    return span.Line(plane, read(name, pin, plane.vectors.device, file))
