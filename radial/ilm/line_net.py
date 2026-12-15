"""Locate an ordered line of glyphs. No font, sentence, character or width input."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .line_geometry import HEIGHT

ALPHABET = 28_534
SPAN = 96
RADIX = 13
DIGITS = 8
METHODS = ("symbol", "predict", "exchange", "flat")
FEATURES = 64
STRIDE = 2


def _conv(cin, cout, kernel, step=1, *, padding=0, active=True):
    layers = [
        nn.Conv2d(cin, cout, kernel, stride=step, padding=padding, bias=False),
        nn.BatchNorm2d(cout),
    ]
    if active:
        layers.append(nn.SiLU())
    return nn.Sequential(*layers)


class Context(nn.Module):
    """Combine the appearance of a center with both its immediate neighbors."""

    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            _conv(SPAN, 64, (1, 3), padding=(0, 1)),
            _conv(64, SPAN, (1, 3), padding=(0, 1), active=False),
        )
        nn.init.constant_(self.f[-1][-1].weight, 0.25)

    def forward(self, h):
        return F.silu(h + self.f(h))


class Line(nn.Module):
    """One feature every two pixels. The optical identity head runs only at chosen centers."""

    def __init__(self, *, flat=False):
        super().__init__()
        if not isinstance(flat, bool):
            raise ValueError("Use a flat or symbol head")
        self.flat = flat
        self.body = nn.Sequential(
            _conv(1, 24, 3, 2, padding=1),
            _conv(24, 32, 3, (2, 1), padding=1),
            _conv(32, 48, 3, (2, 1), padding=1),
            _conv(48, 80, 3, (2, 1), padding=1),
            _conv(80, SPAN, (2, 3), padding=(0, 1)),
            Context(),
            Context(),
            Context(),
        )
        self.locate = nn.Sequential(_conv(SPAN, 48, (1, 3), padding=(0, 1)), nn.Conv2d(48, 4, 1))
        with torch.no_grad():
            # Center, signed subpixel displacement, log advance relative to 16, visible gap.
            self.locate[-1].bias.copy_(torch.tensor([-2.0, 0.0, 0.0, -1.0]))
        self.select = nn.Sequential(
            nn.Linear(SPAN, SPAN), nn.SiLU(), nn.Linear(SPAN, ALPHABET if flat else RADIX * DIGITS)
        )

    def forward(self, x):
        if x.ndim != 3 or x.shape[1] != HEIGHT or x.shape[-1] % STRIDE or x.shape[-1] == 0:
            raise ValueError("Expected B × 32 × even width positive ink")
        z = self.body(x.unsqueeze(1))
        return self.locate(z).squeeze(2).transpose(1, 2), z.squeeze(2).transpose(1, 2)

    def classify(self, h):
        if h.ndim != 2 or h.shape[-1] != SPAN:
            raise ValueError("Choose center features")
        return self.select(h)


def encoder_parameters(reader):
    output = sum(p.numel() for p in reader.select[-1].parameters())
    all_params = sum(p.numel() for p in reader.parameters())
    return dict(trunk=all_params - output, output=output, total=all_params)


def load(path, sha256, *, device="cpu"):
    from pathlib import Path
    from hashlib import sha256 as digest
    from safetensors.torch import load as decode

    binary = Path(path).read_bytes()
    if not sha256 or digest(binary).hexdigest() != sha256:
        raise ValueError("Unverified line reader")
    state = decode(binary)
    reader = Line(flat=state["select.2.weight"].shape[0] == ALPHABET)
    reader.load_state_dict(state, strict=True)
    return reader.eval().requires_grad_(False).to(device=device, memory_format=torch.channels_last)
