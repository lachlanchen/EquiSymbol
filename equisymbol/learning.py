"""Optional learning API. Torch is imported only on explicit request."""

import torch
from radial.ilm.views import Pair, View
from radial.ilm.learn import Learner, model
from radial.ilm.weights import read_file, split
from .runtime import parameter_file

__all__ = ["Pair", "View", "Learner", "learner", "adapt"]


def adapt(file, pin, *, device="cpu", rate=1e-4, seed=42, decay=0.996):
    """Start a new training course using a local export as the initialization.

    Start the target as an exact, frozen copy of the student. Restore the
    prediction head only if supplied. The optimizer and RNG are new.
    """
    weights, head = split(read_file(file, pin))
    net = model("scratch", seed=seed)
    net.reader.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()}, strict=True)
    net.target.load_state_dict(net.reader.state_dict(), strict=True)
    if head:
        net.head.load_state_dict({k: torch.from_numpy(v) for k, v in head.items()}, strict=True)
    return Learner(net.to(device), rate=rate, seed=seed, decay=decay)


def learner(name="together", *, device="cpu", rate=1e-4, seed=42, decay=0.996):
    """Initialize a course for the shared selector, optionally from an exported reader."""
    if name in ("effect", "detached", "exchange"):
        return adapt(*parameter_file(name), device=device, rate=rate, seed=seed, decay=decay)
    if name not in ("scratch", "original", "more", "together"):
        raise ValueError("Training requires a shared selector. Budget adds a separate visual projection")
    return Learner(model(name, device=device, seed=seed), rate=rate, seed=seed, decay=decay)
