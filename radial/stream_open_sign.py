"""Unlabelled sign enrollment. Only the encoder and the example bank are used for matching."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from radial.glyph_line import Residual, conv
from radial.glyph_sign import H, GROUP, center

DIM = 128
CODE_BYTES = DIM * 3 // 8
SCALE = 36.0


class Eye(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        last = 1
        for width, depth in [(32, 2), (64, 3), (96, 3), (128, 1)]:
            layers += [conv(last, width, (2, 2))] + [Residual(width) for _ in range(depth)]
            last = width
        self.trunk = nn.Sequential(*layers)
        self.project = nn.Sequential(
            nn.Flatten(), nn.Linear(9 * last, DIM, bias=False), nn.BatchNorm1d(DIM)
        )
        self.kind = nn.Linear(last, GROUP + 1)

    def forward(self, fields):
        state = self.trunk((fields - 0.18) * 3.0)
        return F.normalize(self.project(state).float()), self.kind(state.mean(dim=(-2, -1))).float()

    @torch.inference_mode()
    def see(self, tiles):
        if self.training:
            raise ValueError("Use eval mode for reading")
        ref = next(self.parameters())
        x = torch.as_tensor(tiles, device=ref.device).reshape(-1, 1, H, H)
        return self(x.float() / 255)

    @torch.inference_mode()
    def read_ink(self, ink):
        field = center(ink)
        if field is None:
            raise ValueError("No visible sign")
        tile, rect = field
        (feature,), (kind,) = self.see(tile)
        return feature.cpu().numpy(), kind.softmax(-1).cpu().numpy(), rect


def optimal_octaves(values):
    """Unit cosine maximizer over {±1,±3,±5,±7}^d for a nonzero binary32 vector.

    Input signs are free. From all ones, increasing a magnitude contributes
    2*|x_i| dot product and costs 8, 16 or 24 square units. Use a common
    dyadic scale for inputs and integer comparisons throughout.
    """
    a = np.asarray(values, dtype=np.float32)
    if a.ndim != 1 or not len(a) or not np.isfinite(a).all() or not a.any():
        raise ValueError("Expected one finite, nonzero input vector")
    ratios = [abs(float(v)).as_integer_ratio() for v in a]
    den = max(d for _, d in ratios)
    x = [n * (den // d) for n, d in ratios]
    # 6 is divisible by all three price ranks.
    steps = sorted(((h * (6 // j), i, j) for i, h in enumerate(x) if h for j in (1, 2, 3)), reverse=True)
    best = 0
    dot = sum(x)
    size = len(x)
    num, div = dot**2, size
    for t, (_, i, j) in enumerate(steps, 1):
        dot += 2 * x[i]
        size += 8 * j
        if dot * dot * div > num * size:
            best = t
            num, div = dot * dot, size
    q = [1] * len(x)
    for _, i, j in steps[:best]:
        q[i] = 1 + 2 * j
    return np.where(a < 0, -1, 1).astype(np.int8) * np.asarray(q, np.int8)


def pack(features):
    """Little-endian bitplanes. Each 128-dimensional row costs exactly 48 bytes."""
    a = np.asarray(features)
    if a.ndim != 2 or a.shape[1] != DIM or not len(a):
        raise ValueError("One or more 128-coordinate vectors required")
    q = np.stack([optimal_octaves(x) for x in a])
    digits = ((q + 7) // 2).astype(np.uint8)
    planes = (digits[:, None, :] >> np.arange(3, dtype=np.uint8)[None, :, None]) & 1
    return np.packbits(planes, axis=-1, bitorder="little").reshape(len(a), CODE_BYTES)


def unpack_codes(blob):
    if isinstance(blob, bytes):
        blob = np.frombuffer(blob, dtype=np.uint8).reshape(-1, CODE_BYTES)
    if blob.dtype != np.uint8 or blob.ndim != 2 or blob.shape[1] != CODE_BYTES:
        raise ValueError("Expect 48 packed bytes per example direction")
    planes = np.unpackbits(blob.reshape(len(blob), 3, DIM // 8), axis=-1, bitorder="little")
    u = planes[:, 0] + 2 * planes[:, 1] + 4 * planes[:, 2]
    return u.astype(np.int8) * 2 - 7


def unit(v):
    x = np.asarray(v, dtype=np.float32)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or not (norm > 0).all():
        raise ValueError("A missing direction cannot be assigned a code")
    return x / norm


def decode(blob):
    return unit(unpack_codes(blob))


@dataclass(frozen=True)
class Match:
    slot: int
    probability: float
    cosine: float
    next_cosine: float
    qualified: bool


class Dictionary:
    """Slot is an ordinal in the caller's bank. Hold the caller's glyphs outside this object."""

    def __init__(self, codes):
        self.codes = bytes(codes)
        self.centers = decode(self.codes)
        if len(self.centers) < 2:
            raise ValueError("Recognition requires more than one option")

    @classmethod
    def enroll(cls, features):
        totals = []
        for group in features:
            z = np.asarray(group, dtype=np.float32)
            if z.ndim != 2 or not len(z) or z.shape[1] != DIM:
                raise ValueError("Supply a nonempty list of drawings per slot")
            totals.append(unit(z).sum(0, dtype=np.float64))
        return cls(pack(np.asarray(totals, dtype=np.float32)).tobytes())

    def read(self, direction, threshold):
        if not isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Invalid coverage rule")
        key = unit(direction)
        if key.shape != (DIM,):
            raise ValueError("One query direction expected")
        scores = self.centers @ key
        i = int(np.argmax(scores))
        p = 1.0 / np.exp((scores.astype(np.float64) - scores[i]) * SCALE).sum()
        return Match(
            i, float(p), float(scores[i]), float(np.partition(scores, -2)[-2]), bool(p >= threshold)
        )
