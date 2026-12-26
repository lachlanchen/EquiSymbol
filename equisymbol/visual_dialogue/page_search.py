"""Index physical pages by a learned product of finite visual alphabets.

A page stores one byte for each pair of neighbouring alphabets at each
patch. A query is kept soft and the score uses at most one patch of a
page per query site. This module does not contain a word or OCR lookup.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

DIM = 4096
GROUPS = 16
N = 16
SCALE = 1 << 24
BOOK = 512
REQUEST = 128
MODEL = Path("models/glyph-stream/page-search")


def whiten(x, mean, scale):
    if x.ndim != 2 or x.shape[-1] != DIM or not x.shape[0]:
        raise ValueError("Expected one or more real visual patches")
    return F.normalize((x.float() - mean) / scale, dim=-1, eps=1e-6)


def symbols(x):
    v = x.unflatten(-1, (GROUPS, N))
    v = v - v.mean(-1, keepdim=True)
    return torch.softmax(v * torch.rsqrt(v.square().mean(-1, keepdim=True) + 1e-6), -1)


class Alphabet(nn.Module):
    def __init__(self, mean, scale, *, seed=1200782):
        super().__init__()
        if mean.shape != (DIM,) or scale.shape != (DIM,) or (scale <= 0).any():
            raise ValueError("Expected visual mean and positive standard deviations")
        self.register_buffer("mean", mean.float().clone())
        self.register_buffer("scale", scale.float().clone())
        rand = torch.Generator(device="cpu").manual_seed(seed)
        self.W = nn.Parameter(torch.randn(GROUPS * N, DIM, generator=rand))

    def standardized(self, x):
        return whiten(x, self.mean, self.scale)

    def forward(self, x):
        return symbols(F.linear(self.standardized(x), self.W))

    @torch.inference_mode()
    def encode(self, x):
        return pack(self(x).argmax(-1))

    @classmethod
    def restore(cls, payload, device):
        from safetensors.torch import load

        core = cls(torch.zeros(DIM), torch.ones(DIM))
        core.load_state_dict(load(payload), strict=True)
        if not (core.scale >= 0.0001).all() or not all(
            v.isfinite().all() for v in core.state_dict().values()
        ):
            raise ValueError("Damaged codebook")
        return core.eval().requires_grad_(False).to(device)


def pack(z):
    if (
        z.ndim != 2
        or not len(z)
        or z.shape[1] != GROUPS
        or z.dtype not in (torch.uint8, torch.int32, torch.int64)
        or z.min() < 0
        or z.max() >= N
    ):
        raise ValueError("Expected a row of 16 four-bit addresses per patch")
    return (z[:, 0::2] | (z[:, 1::2] << 4)).byte().contiguous()


def unpack(packed):
    if (
        packed.ndim != 2
        or not len(packed)
        or packed.shape[1] != GROUPS // 2
        or packed.dtype != torch.uint8
    ):
        raise ValueError("Invalid visual index")
    return torch.stack((packed & 15, packed >> 4), -1).flatten(1)


def visual(body, planes):
    """Main merger output from the frozen reader, with no language blocks."""
    if not planes or any(p.grid[0] != 1 for p in planes):
        raise ValueError("Use single pictures")
    device = next(body.visual.parameters()).device
    grids = torch.tensor([p.grid for p in planes], dtype=torch.long, device=device)
    patches = torch.cat([p.values for p in planes]).to(device)
    items, _ = body.get_image_features(patches, grids)
    if len(items) != len(planes) or any(
        a.shape != (p.length, DIM) for a, p in zip(items, planes, strict=True)
    ):
        raise RuntimeError("Backbone lost the page layout")
    return tuple(items)


def integer(x):
    return (x * SCALE).round().to(torch.int64)


def full(q, p):
    if q.ndim == 2:
        return integer(q @ p.T)
    return integer((q.flatten(1) @ p.flatten(1).T) / GROUPS)


def lookup(q, z):
    """Use just the eight bytes at each position. No one-hot expansion."""
    if q.ndim != 3 or q.shape[1:] != (GROUPS, N) or not len(q):
        raise ValueError("Place the question first")
    idx = unpack(z).long() + N * torch.arange(GROUPS, device=z.device)
    rows = q.flatten(1).index_select(1, idx.flatten()).view(len(q), len(z), GROUPS)
    # Fixed adjacent addition tree also works in an isolated CPU application.
    for _ in range(4):
        rows = rows[..., ::2] + rows[..., 1::2]
    return integer(rows[..., 0] / GROUPS)


@dataclass(frozen=True)
class Rank:
    scores: tuple[int, ...]
    path: tuple[int, ...]

    @property
    def winner(self):
        return max(range(len(self.scores)), key=self.scores.__getitem__)

    @property
    def order(self):
        return sorted(
            range(len(self.scores)), key=self.scores.__getitem__, reverse=True
        )

    def record(self):
        return dict(scores=self.scores, path=self.path, winner=self.winner)


def solve(q, pages, *, packed=True, block=4096):
    """Take the best patch separately for every query, preserving first ties."""
    if block < 1 or not len(pages) or min(map(len, pages)) < 1:
        raise ValueError("Cannot search an empty library or an empty page")
    pieces = []
    start = 0
    count = 0
    scores, paths = [], []
    while start < len(pages):
        end = start + 1
        count = len(pages[start])
        while end < len(pages) and count + len(pages[end]) <= block:
            count += len(pages[end])
            end += 1
        pieces = pages[start:end]
        if count > block:
            raise ValueError("One page exceeds the search workspace")
        lengths = list(map(len, pieces))
        x = (lookup if packed else full)(q, torch.cat(pieces))
        for part in x.split(lengths, dim=1):
            values, pick = part.max(dim=1)
            scores.append(values.sum())
            paths.append(pick)
        start = end
    totals = tuple(torch.stack(scores).tolist())
    best = max(range(len(pages)), key=totals.__getitem__)
    return Rank(totals, tuple(paths[best].tolist()))


def certificate(dense, compressed, u, v):
    """Check strict dominance against ALL rivals for ALL mixtures.

    u is the hard score of the dense path. v is the dense score of the
    hard path. Values must be signed integers on the declared lattice.
    """
    if (
        len(dense) != len(compressed)
        or len(dense) < 2
        or not all(
            isinstance(k, int) and not isinstance(k, bool)
            for k in (*dense, *compressed, u, v)
        )
    ):
        raise ValueError("Require integer scores on two or more pages")
    i = max(range(len(dense)), key=dense.__getitem__)
    D, H = dense[i], compressed[i]
    if v > D or u > H:
        raise ValueError("A path beat the maximum on its own page")
    d = max(x for j, x in enumerate(dense) if j != i)
    h = max(x for j, x in enumerate(compressed) if j != i)
    a, b, c, e = D - d, H - h, max(h - u, 0), max(d - v, 0)
    # Use Python integers, as the products need not fit a machine word.
    gap = a * b - c * e
    return dict(
        page=i,
        u=u,
        v=v,
        a=a,
        b=b,
        c=c,
        e=e,
        gap=gap,
        passed=(a > 0 and b > 0 and gap > 0),
    )


def check_path(q, pages, dense, coded, *, block=4096):
    """Re-read the two selected paths on the winning dense page."""
    i = dense.winner
    one = pages[i]
    # Match matrix shapes to the actual ranking, even on cuBLAS.
    first = 0
    while True:
        last = first + 1
        width = len(pages[first])
        if width > block:
            raise ValueError("Page wider than batch budget")
        while last < len(pages) and width + len(pages[last]) <= block:
            width += len(pages[last])
            last += 1
        if first <= i < last:
            offset = sum(map(len, pages[first:i]))
            raw = full(q, torch.cat(pages[first:last]))[:, offset : offset + len(one)]
            break
        first = last
    binary = lookup(q, pack(one.argmax(-1)))
    if int(raw.max(1).values.sum()) != dense.scores[i]:
        raise ArithmeticError("Recompute the certificate with identical GEMM tiles")
    if int(binary.max(1).values.sum()) != coded.scores[i]:
        raise ArithmeticError("Packed maximum changed")

    def cross(x, picked):
        return int(x.gather(1, picked.argmax(1, keepdim=True)).sum())

    return certificate(
        dense.scores, coded.scores, cross(binary, raw), cross(raw, binary)
    )
