"""Assign photographs to words by coverage, with one common contextual field.

Model inputs are numerical rectangles and pixels only. Geometry uses unit
coordinates rounded exactly as in the small reader's observations.
"""

from __future__ import annotations

from pathlib import Path
from hashlib import sha256
from typing import NamedTuple
import cv2
import numpy as np
from PIL import Image

import torch
from torch import nn
from torch.nn import functional as F

from . import word_binding as prior

REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
SOURCE = (
    Path.home()
    / ".cache/huggingface/hub/models--facebook--dinov2-small/snapshots"
    / REVISION
)
FILES = {
    "config.json": "1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d",
    "model.safetensors": "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1",
}
GRID = 32
D = 384
SIDE = GRID * 14
ARMS = ("marks", "photograph", "interior", "neighbourhood", "difference", "separation")


def weights(root=SOURCE):
    root = Path(root)
    for name, pin in FILES.items():
        if sha256((root / name).read_bytes()).hexdigest() != pin:
            raise ValueError("Expected the specified DINOv2-S/14 material")
    return root


def image(photo):
    if not isinstance(photo, Image.Image) or photo.width * photo.height > 32_000_000:
        raise ValueError("One photograph of up to 32 megapixels required")
    return cv2.resize(
        np.asarray(photo.convert("RGB")), (SIDE, SIDE), interpolation=cv2.INTER_AREA
    )


def load(device, root=SOURCE):
    from transformers import Dinov2Model

    net, info = Dinov2Model.from_pretrained(
        weights(root),
        output_loading_info=True,
        local_files_only=True,
        use_safetensors=True,
        attn_implementation="sdpa",
        dtype=torch.float32,
    )
    if any(info.values()) or net.config.hidden_size != D or net.config.patch_size != 14:
        raise ValueError("Incomplete vision transformer")
    return net.requires_grad_(False).eval().to(device)


@torch.inference_mode()
def grid(net, patches):
    """One full image per member of a batch. No cropping or extra text."""
    x = torch.as_tensor(patches, device=net.device)
    if (
        net.training
        or x.dtype != torch.uint8
        or x.ndim != 4
        or x.shape[1:] != (SIDE, SIDE, 3)
    ):
        raise ValueError("A batch of 448-pixel square RGB views is required")
    x = x.float() / 255.0
    x = (
        (
            (x - x.new_tensor([0.485, 0.456, 0.406]))
            / x.new_tensor([0.229, 0.224, 0.225])
        )
        .permute(0, 3, 1, 2)
        .contiguous()
    )
    out = net(pixel_values=x, return_dict=True).last_hidden_state[:, 1:]
    if out.shape != (len(x), GRID**2, D):
        raise ValueError("Check the returned field")
    return F.layer_norm(out, (D,), eps=1e-6)


class Areas(NamedTuple):
    h: torch.Tensor
    keep: torch.Tensor
    missed: torch.Tensor


def coverage(rectangles, side=GRID):
    """Fraction of each grid element occupied, and its local support."""
    if (
        side < 1
        or rectangles.ndim != 3
        or rectangles.shape[-1] != 4
        or not rectangles.is_floating_point()
    ):
        raise ValueError("B by R normalized left, top, right, bottom")
    lo = rectangles[..., :2] * side
    hi = rectangles[..., 2:] * side
    ids = torch.arange(side, device=rectangles.device, dtype=rectangles.dtype)
    gap = hi - lo
    missed = (gap <= 0).any(-1, keepdim=True)
    # The earlier detector retains one or more valid boxes. This case
    # includes rows padded beyond the count and subprecision spans.
    fallback = ((lo + hi) * 0.5).floor().clamp(0, side - 1)
    lo = torch.where(missed, fallback, lo)
    hi = torch.where(missed, fallback + 1, hi)
    radius = ((hi - lo) * 0.5).clamp_min(2.0)

    def area(a, b):
        overlap = (
            torch.minimum(b[..., None], ids + 1) - torch.maximum(a[..., None], ids)
        ).clamp_min(0)
        horizontal, vertical = overlap.unbind(-2)
        return (vertical[..., None] * horizontal[..., None, :]).flatten(-2)

    h = area(lo, hi)
    keep = (area(lo - radius, hi + radius) > 0).to(h)
    return Areas(h, keep, missed.squeeze(-1))


def filters(h, keep):
    """First row gives background. Second row is the sharp minimax filter."""
    n = keep.sum(-1, keepdim=True)
    mu = h.sum(-1, keepdim=True) / n
    v = h - mu * keep
    denom = 1.0 + v.square().sum(-1, keepdim=True)
    slope = v / denom
    base = keep / n - mu * slope
    return base, slope, denom.squeeze(-1)


def rows(area, method):
    h, keep, _ = area
    zeros = torch.zeros_like(h)
    if method == "separation":
        return filters(h, keep)[:2]
    if method == "marks":
        return zeros, zeros
    if method == "photograph":
        return torch.full_like(h, 1 / h.shape[-1]), zeros
    if method == "neighbourhood":
        return keep / keep.sum(-1, keepdim=True), zeros
    inside = h / h.sum(-1, keepdim=True)
    if method == "interior":
        return inside, zeros
    if method == "difference":
        mass = (keep - h).sum(-1, keepdim=True)
        outside = torch.where(
            mass > 0,
            (keep - h) / torch.where(mass > 0, mass, torch.ones_like(mass)),
            inside,
        )
        return outside, inside - outside
    raise ValueError(method)


def project(field, area, method):
    h, k = rows(area, method)
    return torch.cat((h @ field, k @ field), -1)


def context(field, scene, method="separation", *, rotate=False):
    if field.ndim != 3 or scene.ndim != 3 or field.shape != (len(scene), GRID**2, D):
        raise ValueError("Incompatible proposal and picture fields")
    area = coverage(scene[..., prior.VISUAL : prior.VISUAL + 4].float())
    y = project(field.flip(1) if rotate else field, area, method)
    return y.half().float()


class Reader(prior.Choice):
    """Same physical word and question input as Choice, plus local appearance."""

    def __init__(self):
        super().__init__()
        d = prior.WIDTH
        self.objects = nn.Linear(2 * D, d, bias=False)
        self.control = nn.Linear(d, d)
        self.pair = nn.Linear(d * 2, d, bias=False)
        self.effect = nn.Linear(d, d, bias=False)

    def forward(self, scene, table, n, m, extra):
        valid = torch.arange(scene.size(1), device=scene.device)[None, :] < n[:, None]
        h, q = self.condition(scene, table, m)
        v = self.objects(self.drop(extra))
        a = torch.tanh(self.control(q))[:, None]
        local = self.effect(F.gelu(self.pair(torch.cat((v, v * a), -1))))
        base, activity, energy = self.factors(scene, h + self.drop(local), valid)
        return base + prior.partition(activity, energy)

    def loss(self, scene, table, n, m, extra, index, best):
        score = self(scene, table, n, m, extra)
        weight = 0.15 + 0.85 * (2.0 * best).clamp(max=1.0)
        loss = (F.cross_entropy(score, index, reduction="none") * weight).mean()
        return loss, torch.stack(
            (loss.detach(), (score.argmax(1) == index).float().mean())
        )
