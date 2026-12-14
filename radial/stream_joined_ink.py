"""Combine image similarity and contextual reading before any mark is named."""

from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

from .stream_reading_layer import Layer, HIDDEN, LENGTH, FEATURES, MEASURE, CENTRAL
from .stream_script_ink import RANK, images

OBSERVED = FEATURES + RANK + 3
EVIDENCE = HIDDEN + CENTRAL + RANK


@torch.inference_mode()
def observe(net, planes):
    if net.training:
        raise ValueError("Use the frozen stroke encoder")
    state, style = net.observe(images(planes))
    return torch.cat((state, style.softmax(-1)), -1)


class Fusion(Layer):
    """One residual map, two scalar coefficients and the original 193-way factors."""

    def __init__(self, symbols):
        super().__init__(symbols, "field")
        self.stroke = nn.Linear(RANK + 3, HIDDEN, bias=False)
        self.scale = nn.Linear(HIDDEN, 2)
        nn.init.zeros_(self.stroke.weight)
        nn.init.zeros_(self.scale.weight)
        nn.init.zeros_(self.scale.bias)

    def attach(self, reference):
        expected = self.load_state_dict(reference, strict=False)
        if expected.unexpected_keys or set(expected.missing_keys) != {
            "stroke.weight",
            "scale.weight",
            "scale.bias",
        }:
            raise ValueError("Initial state must be the plain contextual reader")
        return self

    def contextual(self, x, keep=None, *, suppress=False):
        if x.ndim != 3 or x.size(-1) != OBSERVED or not 1 <= x.size(1) <= LENGTH:
            raise ValueError("Expected simultaneous printed and stroke observations")
        old, new = x.split((FEATURES, RANK + 3), -1)
        z = self.project[0](old)
        if not suppress:
            z = z + self.stroke(new)
        z = self.project[1](z)
        z = z + self.position[: x.size(1)].to(z.dtype)
        key = None if keep is None else keep[:, None, None, :]
        for block in self.blocks:
            z = block(z, key)
        return self.norm(z)

    def vectors(self, h, x, *, suppress=False):
        coef = self.scale(h).float().tanh()
        first = 1 + coef[..., 0:1]
        second = coef[..., 1:]
        if suppress:
            second = torch.zeros_like(second)
        a = x[..., :CENTRAL].float() * (MEASURE * first)
        b = x[..., FEATURES : FEATURES + RANK].float() * (32 * second)
        return torch.cat((h.float(), a, b), -1), torch.cat((first, second), -1)

    def scores(self, z, bank):
        if bank.shape != (self.symbols, CENTRAL + RANK) or z.shape[-1] != EVIDENCE:
            raise ValueError("Use the same alphabet for both encoders")
        w, b = self.head.expand()
        return F.linear(z, torch.cat((w, bank), -1), b)

    def forward(self, x, bank, keep=None, *, suppress=False, diagnose=None):
        h = self.contextual(x, keep, suppress=suppress)
        z, scale = self.vectors(h, x, suppress=suppress)
        if diagnose is not None:
            diagnose(scale)
        return self.scores(z, bank)
