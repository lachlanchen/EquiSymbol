"""Choose a one- or two-subject visual pointer without storing any question strings."""

from hashlib import sha256
from pathlib import Path

import torch
from torch import nn
from . import history

GAP = 3
RANK = 16
STEPS = history.gaze.WIDTH // history.gaze.STEP


def eligible(x):
    """A convolution step covers eight columns of the input canvas."""
    if x.ndim != 3 or x.shape[1:] != (history.gaze.HEIGHT, history.gaze.WIDTH):
        raise ValueError("Expected the normalized question image")
    return x.reshape(len(x), x.size(1), STEPS, -1).amax(dim=(1, 3)) > 32


def moments(ink, positive):
    """Return the mean singleton score, ordered-pair score and number of pairs.

    A relation at i and j contributes the product L[i] R[j] precisely when
    i+GAP <= j. The inclusive left scan is shifted *before* multiplication.
    """
    if (
        ink.ndim != 2
        or ink.dtype != torch.bool
        or positive.ndim != 3
        or ink.shape != positive.shape[:2]
        or positive.shape[2] != 2 * RANK + 1
    ):
        raise ValueError("Expected one mask bit and 33 response channels per location")
    one, left, right = (positive * ink.unsqueeze(-1)).split((1, RANK, RANK), dim=2)
    present = ink.float()
    mean = one.sum((1, 2)) / present.sum(1).clamp_min(1)
    count = (present[:, :-GAP].cumsum(1) * present[:, GAP:]).sum(1)
    mass = (left[:, :-GAP].cumsum(1) * right[:, GAP:]).sum((1, 2))
    return mean, mass / (RANK * count.clamp_min(1)), count


def fields(net, x):
    return net.context(net.vision(x[:, None].float() / 255).squeeze(2))


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(
            nn.LayerNorm(96), nn.Linear(96, 64), nn.GELU(), nn.Linear(64, RANK * 2 + 1)
        )
        self.intercept = nn.Parameter(torch.zeros(()))

    def forward(self, features, active):
        z = self.local(features.transpose(1, 2)).float()
        p = (8 * torch.tanh(z / 8)).exp()
        a, b, c = moments(active, p)
        score = b.clamp_min(1e-10).log() - a.clamp_min(1e-10).log() + self.intercept
        return torch.where(c > 0, score, torch.full_like(score, -12.0))

    @classmethod
    def load(cls, path, pin):
        from safetensors.torch import load

        data = Path(path).read_bytes()
        if not pin or sha256(data).hexdigest() != pin:
            raise ValueError("Unknown visual gate")
        obj = cls()
        obj.load_state_dict(load(data), strict=True)
        if not all(v.isfinite().all() for v in obj.parameters()):
            raise ValueError("Nonfinite factors")
        return obj.eval().requires_grad_(False)


class RoutedFocus(nn.Module):
    """The pointer interface is unchanged. Only a positive gate invokes Pair."""

    def __init__(self, single, pair, gate):
        super().__init__()
        self.single, self.pair, self.gate = single, pair, gate
        self.eval().requires_grad_(False)

    @classmethod
    def restore(cls, banks, path, pin):
        return cls(
            *(
                history.Focus.load(banks[k]["path"], banks[k]["state"])
                for k in ["single", "pair"]
            ),
            Gate.load(path, pin),
        )

    def measure(self, x):
        f = fields(self.single, x)
        ink = eligible(x)
        logit = self.gate(f, ink)
        if not logit.isfinite().all():
            raise ValueError("Nonfinite routing score")
        return f, ink, logit

    def decode_one(self, f):
        net = self.single
        return net.head(net.direction(f)).transpose(1, 2).float()

    def forward(self, x):
        if x.shape[0] != 1:
            raise ValueError("The reading desk handles one question at a time")
        f, _, logit = self.measure(x)
        return self.pair(x) if logit.item() > 0 else self.decode_one(f)
