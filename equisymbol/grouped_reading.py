"""One full-length layer over four-cell visual groups.

During training a single pair of factors controls both visits to a repeated
block. A frozen reader can fuse all factors once. The original matrices
remain available to the pen, the latent target and the restoration canvas.
"""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load

from .context_reader import ContextReader, Reader, PARAMETERS, pick, camera

MODES = ("deletion", "grouped")
PROJECT = ("qkv", "mix", "gate", "contract")
FACTOR = 16
SEED = 603120
FREED = 778752
ADDED = 520192


def extra(name):
    a = name.split(".")
    return (
        len(a) == 5
        and a[:2] == ["encoder", "layers"]
        and a[2] in ("0", "1", "2", "3")
        and a[3] in PROJECT
        and a[4] in ("down", "up")
    )


def kept(state):
    return {k: v for k, v in state.items() if not extra(k)}


class Shift(nn.Module):
    def __init__(self, base, generator):
        super().__init__()
        if not isinstance(base, nn.Linear) or base.bias is not None:
            raise TypeError("Use a bias-free visual projection")
        self.weight = base.weight
        n, d = base.weight.shape
        a = torch.empty((FACTOR, d), device="cpu", dtype=torch.float32)
        a.uniform_(-1 / sqrt(d), 1 / sqrt(d), generator=generator)
        self.down = nn.Parameter(a.to(base.weight))
        self.up = nn.Parameter(base.weight.new_zeros(n, FACTOR))
        self.register_buffer("merged", None, persistent=False)

    def forward(self, x):
        if self.merged is not None:
            if (
                self.training
                or self.up.requires_grad
                or self.down.requires_grad
                or self.weight.requires_grad
            ):
                raise RuntimeError("Use fused factors only for frozen evaluation")
            return F.linear(x, self.merged)
        return F.linear(x, self.weight) + F.linear(F.linear(x, self.down), self.up)

    @torch.no_grad()
    def fuse(self):
        if self.training or any(p.requires_grad for p in self.parameters()):
            raise ValueError("Freeze the reader before fusion")
        self.merged = torch.addmm(self.weight, self.up, self.down)
        if not torch.isfinite(self.merged).all():
            raise ArithmeticError("Invalid fused projection")
        return self.merged.numel() * self.merged.element_size()


class Field(ContextReader):
    def __init__(self, arm):
        if arm not in MODES:
            raise ValueError("Select deletion or grouped")
        super().__init__()
        del self.blocks[1]
        self.kind = arm
        if arm == "grouped":
            gen = torch.Generator(device="cpu").manual_seed(SEED)
            for layer in self.encoder.layers:
                for name in PROJECT:
                    setattr(layer, name, Shift(getattr(layer, name), gen))
        if self.size() != PARAMETERS - FREED + (ADDED if arm == "grouped" else 0):
            raise ArithmeticError("Visual budget changed")

    def plain(self):
        """Share base tensors by identity. No extra parameters or copied storage."""
        if self.kind == "deletion":
            return self.encoder
        memo = {id(p): p for p in [*self.encoder.parameters(), *self.encoder.buffers()]}
        for layer in self.encoder.layers:
            for name in PROJECT:
                m = getattr(layer, name)
                n, d = m.weight.shape
                old = nn.Linear(d, n, bias=False, device="meta")
                old.weight = m.weight
                old.eval()
                memo[id(m)] = old
        return deepcopy(self.encoder, memo)

    def measurement(self, inputs, roles, sites):
        return pick(self.plain()(inputs, roles), sites)

    def fuse(self):
        return sum(m.fuse() for m in self.modules() if isinstance(m, Shift))


def restore(file, checksum, arm, device="cpu", *, fuse=True):
    data = Path(file).read_bytes()
    if not checksum or sha256(data).hexdigest() != checksum:
        raise ValueError("Authenticate grouped reading weights")
    recorded = load(data)
    with torch.inference_mode(False), torch.random.fork_rng(devices=[]):
        network = Field(arm)
        eye = camera(device=device)
    reference = network.state_dict()
    if reference.keys() != recorded.keys():
        raise ValueError("Expected all reader weights")
    for k, t in recorded.items():
        if reference[k].shape != t.shape or reference[k].dtype != t.dtype or not torch.isfinite(t).all():
            raise ValueError("Invalid tensor " + k)
    network.load_state_dict(recorded, strict=True)
    network.eval().requires_grad_(False).to(device)
    if fuse:
        network.fuse()
    return Reader(network, eye, "shared", checksum)
