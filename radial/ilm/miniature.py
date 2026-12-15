"""A small optical metric with no categorical output table."""

from __future__ import annotations
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

DIM = 64
WIDTHS = (32, 32, 48, 48, 64, 48)


class Miniature(nn.Module):
    """One channel per drawn shape, 64 coordinates in a visual index.

    Normalize after projection, in float32. Camera grouping and assignment
    remain separate operations. Training and serving both accept N x 32 x 32
    floating masks, with zero background and unit foreground.
    """

    def __init__(self):
        super().__init__()
        layers = []
        source = 1
        for d, stride, k in zip(WIDTHS, (2, 1, 2, 1, 2, 1), (3, 3, 3, 3, 3, 1), strict=True):
            layers.extend(
                (nn.Conv2d(source, d, k, stride, k // 2, bias=False), nn.BatchNorm2d(d), nn.ReLU())
            )
            source = d
        self.layers = nn.Sequential(*layers)
        # Adjacent features are channels at a single point in the image.
        self.readout = nn.Linear(16 * source, DIM, bias=False)

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (32, 32) or not x.is_floating_point():
            raise ValueError("expected floating 32 by 32 glyph masks")
        z = self.layers(x.unsqueeze(1).contiguous(memory_format=torch.channels_last))
        v = self.readout(z.permute(0, 2, 3, 1).reshape(x.shape[0], 16 * WIDTHS[-1]))
        return F.normalize(v.float(), dim=1, eps=1e-7)

    def folded(self):
        """Clone an evaluated model with static channel normalization absorbed."""
        if any(m.training for m in self.modules()) or len(self.layers) != 3 * len(WIDTHS):
            raise ValueError("expected an unfolded, evaluated encoder")
        net = deepcopy(self)
        modules = []
        for i in range(0, len(net.layers), 3):
            a, b, c = net.layers[i : i + 3]
            modules.extend((torch.nn.utils.fusion.fuse_conv_bn_eval(a, b), c))
        net.layers = nn.Sequential(*modules)
        return net.eval().requires_grad_(False)


def load_encoder(path, pin, *, device="cpu", fold=False):
    from safetensors.torch import load

    file = Path(path)
    if not 0 < file.stat().st_size <= 1024**2:
        raise ValueError("unexpected weight size")
    content = file.read_bytes()
    if sha256(content).hexdigest() != pin:
        raise ValueError("unexpected miniature encoder")
    state = load(content)
    with torch.inference_mode(False), torch.random.fork_rng(devices=[]):
        module = Miniature()
        reference = module.state_dict()
        if set(state) != set(reference) or any(
            value.dtype != reference[k].dtype
            or value.shape != reference[k].shape
            or not bool(value.isfinite().all())
            or (k.endswith("running_var") and bool((value < 0).any()))
            for k, value in state.items()
        ):
            raise ValueError("inconsistent miniature state")
        module.load_state_dict(state)
        module.eval().requires_grad_(False)
        if fold:
            module = module.folded()
        return module.to(device)
