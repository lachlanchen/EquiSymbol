"""A non-learned observer of greyscale cells with an exact perturbation test.

The observer never consumes an input image, context, Unicode label or neural
state at prediction time. The caller owns the mapping from row number to name.
"""

from __future__ import annotations
from dataclasses import dataclass
from io import BytesIO

import torch
from PIL import Image
import numpy as np

AREA = 256


def reduced(x):
    """Nearest of 16 levels. Half levels never occur on byte input."""
    if x.dtype != torch.uint8:
        raise ValueError("Only byte images")
    return (((x.short() + 8) // 17) * 17).byte()


def pack(x):
    """One-channel PNG, white paper. One row of ink tiles per line."""
    if x.ndim != 3 or x.dtype != torch.uint8 or x.size(2) != AREA or not x.numel():
        raise ValueError("Require a nonempty grid of 16 by 16 stamps")
    data = x.unflatten(2, (16, 16)).transpose(1, 2).contiguous().cpu().numpy()
    encoded = BytesIO()
    image = Image.fromarray(255 - data.reshape(data.shape[0] * 16, -1))
    image.save(encoded, "PNG", compress_level=1)
    return encoded.getvalue()


def unpack(blob):
    with Image.open(BytesIO(blob)) as image:
        w, h = image.size
        if (
            image.format != "PNG"
            or image.mode != "L"
            or h % 16
            or w % 16
            or getattr(image, "n_frames", 1) != 1
        ):
            raise ValueError("Require one greyscale PNG containing complete stamps")
        data = torch.from_numpy(255 - np.asarray(image)).reshape(h // 16, 16, w // 16, 16)
    return data.transpose(1, 2).flatten(-2)


def check_pixels(x):
    if x.dtype != torch.uint8 or x.ndim != 2 or not x.numel() or x.size(1) > AREA:
        raise ValueError("Require one to 256 bytes per drawing")


@dataclass
class Comparison:
    index: torch.Tensor
    distance: torch.Tensor
    ties: torch.Tensor


@dataclass
class Stability:
    winner: torch.Tensor
    rival: torch.Tensor
    least_gap: torch.Tensor
    witness: torch.Tensor
    stable: torch.Tensor
    strict: torch.Tensor


class Dictionary:
    """Only used as a control. Ties favour earlier rows."""

    def __init__(self, drawings):
        check_pixels(drawings)
        if drawings.size(0) < 2:
            raise ValueError("Need at least one rival")
        self.drawings = drawings.contiguous().clone()
        self.bank = self.drawings.float()
        self.norm = self.bank.square().sum(1)

    def validate(self, x):
        check_pixels(x)
        if x.device != self.drawings.device or x.shape[1] != self.drawings.shape[1]:
            raise ValueError("Need the same coordinate system and device")

    @torch.inference_mode()
    def nearest(self, x, chunk=512):
        self.validate(x)
        if x.is_cuda and torch.get_float32_matmul_precision() != "highest":
            raise RuntimeError("Byte distances require full float32")
        # Each dot and norm is an integer <= 256*255**2 < 2**24.
        # Subtract twice the dot BEFORE adding the query norm. The difference
        # lies between -norm(query) and norm(bank). Every integer is exact.
        with torch.autocast(x.device.type, enabled=False):
            blocks = []
            for row in x.split(chunk):
                pixels = row.float()
                cost = pixels @ self.bank.T
                cost.mul_(-2).add_(self.norm[None]).add_(pixels.square().sum(-1, keepdim=True))
                dist, key = cost.min(dim=1)
                ties = (cost == dist[:, None]).sum(1)
                blocks.append(torch.stack([key, dist.long(), ties], dim=1))
        results = torch.cat(blocks, dim=0)
        return Comparison(*results.unbind(-1))

    @torch.inference_mode()
    def certify(self, x, queries=8, rivals=4096):
        """Minimize each rival's cost minus the incumbent over the full byte box.

        This is a universal test for the original winner, for all byte images
        sharing the observed 16-shade representation. Choose the lower endpoint
        on equal coordinates. The first worst rival gives a failure witness even
        when the minimum is zero, since all ties prefer the first dictionary row.
        """
        self.validate(x)
        if min(queries, rivals) < 1:
            raise ValueError("Nonempty chunks required")
        winners = self.nearest(x).index
        rival_indices = torch.arange(len(self.bank), device=x.device)
        records = []
        with torch.autocast(x.device.type, enabled=False):
            for sample, best in zip(x.split(queries), winners.split(queries), strict=True):
                center = reduced(sample).int()
                lo = (center - 8).clamp_min(0)
                hi = (center + 8).clamp_max(255)
                fixed = self.drawings[best].int()
                current = fixed[:, None]
                margins = []
                for i, other in zip(
                    rival_indices.split(rivals), self.drawings.split(rivals), strict=True
                ):
                    alternate = other[None].int()
                    point = torch.where(alternate <= current, lo[:, None], hi[:, None])
                    # Sum of differences lies in [-16646400,16646400].
                    gaps = ((point - alternate).square() - (point - current).square()).sum(
                        -1, dtype=torch.int32
                    )
                    gaps.masked_fill_(best[:, None] == i[None], 2**30)
                    margins.append(gaps)
                gap, other = torch.cat(margins, dim=1).min(-1)
                point = torch.where(self.drawings[other].int() <= fixed, lo, hi).byte()
                records.append((other, gap, point))
        rival, gap, point = (torch.cat(part, dim=0) for part in zip(*records, strict=True))
        stable = (gap > 0) | ((gap == 0) & (rival > winners))
        replay = self.nearest(point)
        if not torch.equal(replay.index == winners, stable) or not torch.equal(
            reduced(x), reduced(point)
        ):
            raise ArithmeticError("Certificate failed witness replay")
        return Stability(winners, rival, gap, point, stable, gap > 0)
