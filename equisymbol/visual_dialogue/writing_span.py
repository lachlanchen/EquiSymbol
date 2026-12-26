"""Forecast the occupied line from the last observed prompt position.

The entire request must have arrived. At the first call we read the hidden
state entering the first adapted layer. The same selection applies to that
layer and its successors, including all subsequent writing steps. No extra
model invocation or parallel answer stream is needed.
"""

from __future__ import annotations

from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import torch

from . import reading_rotation as rotation, reading_gain as g

ROOT = Path("models/glyph-stream/writing-span")
WIDTH = g.WIDTH
PARAMETERS = WIDTH + 1
FORECASTS = ("line", "token")


def normalize(x):
    x = x.double()
    return x / torch.linalg.vector_norm(x, dim=-1, keepdim=True)


def inspect(coefficients, width=WIDTH):
    if (
        coefficients.dtype != torch.float32
        or coefficients.requires_grad
        or coefficients.shape != (width + 1,)
        or not bool(torch.isfinite(coefficients).all())
    ):
        raise ValueError("Invalid writing forecast")
    return coefficients


def read(name, pin, device="cpu", file=None):
    from safetensors.torch import load

    if name not in FORECASTS or not pin:
        raise ValueError("Specify a registered coefficient file")
    raw = Path(file or ROOT / (name + ".safetensors")).read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError("Changed writing forecast")
    state = load(raw)
    if set(state) != {name}:
        raise ValueError("Unexpected forecast")
    return inspect(state[name]).to(device)


def scores(hidden, weights):
    """Reduction over features only. A batch member cannot change another row."""
    if (
        hidden.ndim != 2
        or weights.ndim != 2
        or hidden.shape[1] + 1 != weights.shape[1]
        or not len(hidden)
    ):
        raise ValueError("Incompatible marker state")
    x = normalize(hidden)
    w = weights.double()
    return (x[:, None] * w[None, :, :-1]).sum(-1) + w[None, :, -1]


@dataclass
class Decision:
    values: torch.Tensor | None = None
    features: torch.Tensor | None = None
    calls: int = 0

    def report(self):
        if self.values is None or not bool(self.values.isfinite().all()):
            raise ValueError("Missing or invalid forecast")
        return [
            dict(line=q[0], plane=q[0] > 0.5, **({"token": q[1]} if len(q) > 1 else {}))
            for q in self.values.tolist()
        ]


class Line:
    """An inference-only controller. Optionally log a token-count control.

    In an audited batch, all rows have a valid final prompt position and
    are retained until generation stops. Use a fresh scope for every new
    prompt. Retain the chosen branch for a continuation of its cache.
    """

    def __init__(self, plane, weights, *, control=None, keep_features=False):
        if plane.arm != "plane" or plane.vectors.requires_grad:
            raise ValueError("Need the frozen Plane reader")
        self.plane = plane
        self.weights = torch.stack(
            [inspect(weights)] + ([] if control is None else [inspect(control)])
        )
        if self.weights.device != plane.vectors.device:
            raise ValueError("Place the forecast and Plane on the same device")
        self.maps = rotation.factors("plane", plane.vectors)
        self.busy = False
        self.keep_features = keep_features
        self.latest = None

    @contextmanager
    def apply_to(self, trunk):
        if self.busy or self.plane.in_use or trunk.training or torch.is_grad_enabled():
            raise RuntimeError("Use one inference session")
        layers = g.layers(trunk)
        if any(
            m._forward_hooks or m.weight.device != self.weights.device
            for m in layers.values()
        ):
            raise RuntimeError("Unexpected adaptation")
        first = trunk.language_model.layers[g.START]
        event = Decision()
        mask = None

        def choose(module, args):
            nonlocal mask
            x = args[0]
            if x.ndim != 3 or x.size(2) != WIDTH:
                raise ValueError("Unexpected decoder state")
            if event.calls == 0:
                u = x[:, -1, :].contiguous()
                event.values = scores(u, self.weights)
                if self.keep_features:
                    event.features = u.detach().clone()
                mask = (event.values[:, 0] > 0.5)[:, None, None]
            elif x.size(0) != mask.size(0):
                raise ValueError("Do not reorder an open batch")
            event.calls += 1

        def install(i):
            maps = tuple(x[i - g.START] for x in self.maps)

            def turn(module, args, y):
                if mask is None or y.size(0) != mask.size(0):
                    raise RuntimeError("The forecast must precede the map")
                return torch.where(mask, rotation.change(y, maps), y)

            return turn

        self.latest = None
        self.busy = self.plane.in_use = True
        try:
            with ExitStack() as stack:
                stack.callback(first.register_forward_pre_hook(choose).remove)
                for key, i, _ in g.address():
                    stack.callback(layers[key].register_forward_hook(install(i)).remove)
                yield event
            if not event.calls:
                raise ValueError("Missing prompt")
            self.latest = event
        finally:
            self.busy = self.plane.in_use = False
