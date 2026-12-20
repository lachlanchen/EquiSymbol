"""Spatial attention to one address in a short pictured request.

Locations and the rejection event compete in a single distribution. There is
no character alphabet, tokenizer, line reader or text input to this network.
The centre in the public record is in the original image's coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

from radial.stream_folio import Glyph
from . import spot_ink

STRIDE = 8
MIN_PROBABILITY = 0.5


def stage(a, b, stride=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(
            a, b, 3, stride=stride, padding=dilation, dilation=dilation, bias=False
        ),
        nn.BatchNorm2d(b),
        nn.SiLU(),
    )


class Block(nn.Module):
    def __init__(self, c, dilation=1):
        super().__init__()
        self.f = nn.Sequential(
            stage(c, c, dilation=dilation),
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
        )

    def forward(self, x):
        return F.silu(x + self.f(x))


class PointNet(nn.Module):
    """Half-resolution monochrome input. Fine pen strokes meet line context at stride eight."""

    def __init__(self):
        super().__init__()
        self.strokes = nn.Sequential(
            stage(1, 24, 2), Block(24), stage(24, 48, 2), Block(48), Block(48)
        )
        self.lines = nn.Sequential(
            stage(48, 80, 2), Block(80), Block(80, 2), Block(80, 3), Block(80)
        )
        self.merge = nn.Sequential(stage(128, 64), Block(64), nn.Conv2d(64, 3, 1))
        with torch.no_grad():
            self.merge[-1].bias.copy_(torch.tensor([-7.0, 0.0, 0.0]))

    def forward(self, x, wh):
        # wh in original pixels. A padding cell cannot be an address.
        if x.ndim != 4 or x.shape[1] != 1 or wh.shape != (x.shape[0], 2):
            raise ValueError(
                "Expected single-channel half-resolution frames and original sizes"
            )
        fine = self.strokes(x)
        context = F.interpolate(self.lines(fine), size=fine.shape[-2:], mode="nearest")
        z = self.merge(torch.cat((fine, context), dim=1)).float()
        batch, _, h, w = z.shape
        y = torch.arange(h, device=x.device) * STRIDE
        x0 = torch.arange(w, device=x.device) * STRIDE
        valid = (x0[None, None, :] < wh[:, 0, None, None]) & (
            y[None, :, None] < wh[:, 1, None, None]
        )
        logit = z[:, 0].masked_fill(~valid, float("-inf")).reshape(batch, -1)
        # The additional 0 is the log weight for no point.
        logits = F.pad(logit, (0, 1))
        centres = torch.stack(torch.meshgrid(x0, y, indexing="xy"), -1) + STRIDE / 2
        offsets = z[:, 1:].permute(0, 2, 3, 1).tanh() * STRIDE
        xy = centres + offsets
        return logits, xy.reshape(batch, -1, 2)


def target(centres, w, n):
    valid = (centres >= 0).all(dim=1)
    x, y = (centres.long() // STRIDE).unbind(1)
    return torch.where(valid, y * w + x, n)


def loss(logits, locations, points, columns):
    n = locations.shape[1]
    if n % columns != 0:
        raise ValueError("Point stride mismatch")
    idx = target(points, columns, n)
    mask = idx != n
    p = locations[torch.arange(len(idx), device=idx.device), idx.clamp(max=n - 1)]
    distance = F.smooth_l1_loss(p, points, reduction="none", beta=1.0).mean(1)
    residual = (mask * distance).sum() / mask.sum().clamp_min(1)
    ce = F.cross_entropy(logits, idx)
    return ce + 0.25 * residual, ce.detach(), residual.detach()


@dataclass(frozen=True)
class Where:
    x: float
    y: float
    visible: float
    weight: float

    @property
    def accepted(self):
        return self.visible >= MIN_PROBABILITY


def decode(logits, locations):
    """Recover a continuous centre using a local posterior mean around the modal cell."""
    p = logits.softmax(dim=1)
    b = torch.arange(len(p), device=p.device)
    i = logits[:, :-1].argmax(1)
    mode = locations[b, i]
    keep = (locations - mode[:, None, :]).abs().amax(-1) <= STRIDE
    weights = p[:, :-1] * keep
    support = weights.sum(dim=1)
    mean = (weights.unsqueeze(-1) * locations).sum(1) / support[:, None].clamp_min(
        1e-24
    )
    result = torch.cat((mean, (1 - p[:, -1:]), support[:, None]), dim=1)
    return [Where(*row) for row in result.detach().cpu().tolist()]


def grid(images):
    views = [spot_ink.sample(image) for image in images]
    wh = np.array([image.size for image in images], dtype=np.int32)
    w, h = ((wh.max(0) + 31) // 32) * 16
    raw = np.zeros((len(views), 1, h, w), dtype=np.uint8)
    for slot, im in zip(raw, views, strict=True):
        slot[0, : im.shape[0], : im.shape[1]] = im
    return torch.from_numpy(raw), torch.from_numpy(wh)


@torch.inference_mode()
def pinpoint(model, images):
    if model.training:
        raise ValueError("Restore the frozen point reader for inference")
    device = next(model.parameters()).device
    pixels, wh = grid(images)
    return decode(*model(pixels.to(device, dtype=torch.float32) / 255, wh.to(device)))


def extract(image: Image.Image, x: float, y: float):
    """The returned stream is a crop of the actual question, including any uncoded shape."""
    u, v = round(x), round(y)
    x0, y0 = max(0, u - 14), max(0, v - 22)
    x1, y1 = min(image.width, u + 14), min(image.height, v + 22)
    if x1 <= x0 or y1 <= y0:
        return None, None
    return (x0, y0, x1, y1), Glyph.from_image(image.crop((x0, y0, x1, y1)))
