"""An optional decision at the first changed layer, shared by the whole answer."""

from __future__ import annotations
from contextlib import contextmanager
from functools import partial
from pathlib import Path
import hashlib

import torch
from torch.nn import functional as F
from . import network

COST = 0.05
WIDTH = 2048


def restore(path, expected, device):
    raw = Path(path).read_bytes()
    if len(raw) != (WIDTH + 1) * 8 or hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Invalid decision coefficients")
    x = torch.frombuffer(bytearray(raw), dtype=torch.float64).to(device)
    if not torch.isfinite(x).all().item():
        raise ValueError("Invalid decision values")
    return x


def value(state, coefficients):
    """The constant is stored last. A zero vector receives just the intercept."""
    if state.ndim != 2 or coefficients.shape != (state.shape[1] + 1,):
        raise ValueError("Incompatible scoring width")
    x = F.normalize(state.double(), dim=-1)
    return torch.sum(x * coefficients[:-1], dim=-1) + coefficients[-1]


class Policy(torch.nn.Module):
    """Install once around a complete left-padded forward and all its decode steps.

    With no coefficients, keep the given arm fixed and record its input state.
    Only the final supplied position is needed. No cache from another question
    can be used, since the new question may switch the upper layers.
    """

    reuse = False

    def __init__(self, delta=None, coefficients=None, *, start=None):
        super().__init__()
        if coefficients is not None and delta is None:
            raise ValueError("An adaptive policy needs an update")
        self.delta = delta
        self.register_buffer("coefficients", coefficients)
        self.start = start
        self.active = False
        self.reset()
        self.eval()

    def reset(self):
        self.values = None
        self.state = None
        self.selected = None

    def _read(self, layer, inputs):
        if self.state is None:
            x = inputs[0]
            if x.ndim != 3 or min(x.shape) < 1:
                raise ValueError("Expected a nonempty prompt batch")
            self.state = x[:, -1].detach().clone()
            if self.coefficients is not None:
                self.values = value(self.state, self.coefficients)
                self.selected = (self.values > COST).view(-1, 1, 1)

    def _residual(self, branch, module, inputs, output):
        if (
            self.selected is None
            or output.ndim != 3
            or len(self.selected) != len(output)
        ):
            raise RuntimeError("A complete first decision must precede generation")
        return torch.where(self.selected, branch.add(module, inputs, output), output)

    @contextmanager
    def apply_to(self, trunk):
        d = self.delta
        if self.active or (d is not None and d.in_use):
            raise RuntimeError("Concurrent requests require separate objects")
        if trunk.training or (d is not None and d.training):
            raise RuntimeError("Only for evaluation")
        begin = self.start
        if begin is None:
            begin = network.cut_index(trunk, network.BLOCKS)
        if d is not None and d.begin != begin:
            raise ValueError("Mismatched boundary")
        self.reset()
        self.active = True
        handles = []
        try:
            if d is not None:
                d.in_use = True
            stack = trunk.language_model.layers
            handles.append(stack[begin].register_forward_pre_hook(self._read))
            if d is not None:
                for i in range(begin, len(stack)):
                    for name in network.PROJECTIONS:
                        branch = d.deltas[f"{i}_{name.replace('.','_')}"]
                        hook = (
                            branch.add
                            if self.coefficients is None
                            else partial(self._residual, branch)
                        )
                        handles.append(
                            stack[i].get_submodule(name).register_forward_hook(hook)
                        )
                if len(handles) != len(d.deltas) + 1:
                    raise RuntimeError("Invalid residual coverage")
            yield
        finally:
            for h in handles:
                h.remove()
            self.active = False
            if d is not None:
                d.in_use = False
