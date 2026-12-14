"""Read a 48-pixel glyph with one stencil at two scales, without a lexical input."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load
from torch import nn
from torch.nn import functional as F

from .stream_typebank import Matcher


class Strokes(nn.Module):
    """Compact 128-dimensional directions compatible with the picture table interface.

    The directions occupy a new basis. Always build the table with this encoder too.
    """

    output = 128

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 12, 3, padding=1, bias=False),
            nn.BatchNorm2d(12),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(12, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.MaxPool2d(2),
        )
        self.local = nn.Conv2d(32, 32, 3, padding=1, groups=4, bias=False)
        self.cross = nn.Conv2d(32, 32, 1, bias=False)
        self.before = nn.ModuleList(nn.BatchNorm2d(32) for _ in range(4))
        self.after = nn.ModuleList(nn.BatchNorm2d(32) for _ in range(4))
        self.view = nn.Conv2d(32, 8, 1, bias=False)
        self.calibrate = nn.BatchNorm1d(self.output)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        if x.ndim != 4 or x.shape[1:] != (1, 48, 48) or x.shape[0] == 0:
            raise ValueError("expected nonempty Bx1x48x48 ink")
        z = self.stem((x.float() - 0.15) * 3.0)
        for i in range(4):
            if i == 2:
                z = F.max_pool2d(z, 2)
            delta = self.cross(F.silu(self.before[i](self.local(z))))
            z = F.silu(z + self.after[i](delta))
        # Consecutive overlapping 2x2 windows on the 6x6 grid. Unlike strided
        # interpolation, the two inside boundaries are shared by real neighbours.
        h = self.view(F.adaptive_avg_pool2d(z, (4, 4))).flatten(1)
        return F.normalize(self.calibrate(h).float(), dim=-1)


def optical_model(source, expected):
    data = Path(source).read_bytes()
    if not expected or sha256(data).hexdigest() != expected:
        raise ValueError("unrecognized filter")
    net = Strokes()
    net.load_state_dict(load(data), strict=True)
    if not all(torch.isfinite(t).all() for t in net.state_dict().values()):
        raise ValueError("non-finite filter")
    return Matcher(net.eval())


HEADER = b"EQV1R128"
SCALARS = 8860


def to_bytes(net):
    """Exact float32 weights and statistics. Only training batch counters are omitted."""
    if net.training or not isinstance(net, Strokes):
        raise ValueError("use the restored recurrent eye in eval mode")
    floats = []
    for name, v in sorted(net.state_dict().items()):
        if name.endswith(".num_batches_tracked"):
            continue
        if v.dtype != torch.float32 or not torch.isfinite(v).all():
            raise ValueError("expected finite float32 state")
        floats.append(v.detach().cpu().contiguous().view(-1))
    x = torch.cat(floats)
    if x.numel() != SCALARS:
        raise ValueError("filter layout")
    return HEADER + x.numpy().astype("<f4", copy=False).tobytes()


def from_bytes(raw, expected):
    if (
        not isinstance(raw, bytes)
        or not raw.startswith(HEADER)
        or len(raw) != len(HEADER) + 4 * SCALARS
        or not expected
        or sha256(raw).hexdigest() != expected
    ):
        raise ValueError("incompatible optical package")
    net = Strokes().eval()
    data = np.frombuffer(raw, dtype="<f4", offset=len(HEADER))
    if not np.isfinite(data).all():
        raise ValueError("bad coefficients")
    state = net.state_dict()
    i = 0
    for name, x in sorted(state.items()):
        if name.endswith(".num_batches_tracked"):
            continue
        values = data[i : i + x.numel()]
        if name.endswith(".running_var") and (values < 0).any():
            raise ValueError("negative variance")
        x.copy_(torch.from_numpy(values.astype(np.float32)).reshape(x.shape))
        i += x.numel()
    if i != len(data):
        raise ValueError("excess coefficients")
    return Matcher(net)
