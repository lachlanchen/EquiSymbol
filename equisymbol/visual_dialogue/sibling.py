"""Restore a continuation of the visual reader from one verified update."""

from __future__ import annotations
from pathlib import Path

import torch
from safetensors.torch import load_file

from . import network, runtime, session


def load(name, file, *, expected, base, device):
    """The continuation replaces the initial update. Keep one trunk and one residual."""
    file = Path(file)
    if runtime.sha(file) != expected:
        raise ValueError("Unexpected visual update")
    owner = runtime.load("untouched", device=device)
    if owner.about["base"] != base:
        raise ValueError("Unexpected visual model")
    trunk = owner.trunk
    update = network.Update(trunk)
    state = load_file(file)
    if any(
        t.dtype != torch.float32 or not torch.isfinite(t).all() for t in state.values()
    ):
        raise ValueError("Invalid learned matrices")
    update.load_state_dict(state, strict=True)
    update.eval().requires_grad_(False).to(trunk.device)
    model = session.Model(owner.proc, trunk, owner.detector, delta=update, name=name)
    sizes = dict(
        owner.about["components"], adapter=sum(p.numel() for p in update.parameters())
    )
    model.about = dict(
        owner.about,
        model=name,
        adapter=expected,
        components=sizes,
        parameters=sum(sizes.values()),
    )
    return model
