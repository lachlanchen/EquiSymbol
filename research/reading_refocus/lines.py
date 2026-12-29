"""A common physical index for a canonical view and a perturbed line."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F
from research.ink_span import optics
from . import study as s


@dataclass
class Library:
    bank: optics.Bank
    rows: torch.Tensor

    @classmethod
    def load(cls, record, device):
        with np.load(s.asset(record, s.FACES), allow_pickle=False) as z:
            bank = optics.Bank(
                **{name: torch.from_numpy(z[name]).to(device) for name in z}
            )
        paper = np.load(s.asset(record, s.ROWS), allow_pickle=False)
        assert paper.shape == (record["strips"], s.SIZE)
        assert bank.widths.shape == (6, record["n"])
        assert bank.widths.min() >= 7 and bank.widths.max() <= 32
        assert torch.all(bank.widths[0] == 32)
        return cls(bank, torch.from_numpy(paper).to(device))


def address(width, origin, gaps, w=optics.WIDTH):
    """One centre per advance and a non-overlapping support for each printed cell."""
    start = (width + gaps).cumsum(-1) - width + origin
    center = start + width // 2
    where = center // 4
    u = torch.arange(w, device=width.device)[None].expand(len(width), -1).contiguous()
    j = torch.searchsorted(start, u, right=True).sub_(1).clamp_(0, width.shape[1] - 1)
    rel = u - start.gather(1, j)
    span = width.gather(1, j)
    occupied = torch.zeros(len(width), w // 4, device=width.device)
    occupied.scatter_(1, where, 1.0)
    return dict(
        site=where,
        occupied=occupied,
        shift=center % 4,
        width=width,
        last=start[:, -1] + width[:, -1],
    ), (j, rel, span)


def sample(pool, n=s.LINES, count=s.SIZE):
    """Draw real strips and the original balanced optical distribution in equal parts."""
    bank = pool.bank
    dev = bank.tiles.device
    w = optics.WIDTH
    assert n % 2 == 0 and count == pool.rows.shape[1] == 24

    def rand(*dims):
        return torch.rand(dims, device=dev)

    def integer(lo, hi, *dims):
        return torch.randint(lo, hi, dims, device=dev)

    ids = torch.cat(
        [
            pool.rows[integer(0, len(pool.rows), n // 2)].long(),
            optics.identities(bank, (n // 2, count)),
        ],
        0,
    )
    face = integer(0, 6, n, 1)
    actual = bank.widths[face, ids]
    # Centre separation is at least six pixels; no target occupies the
    # same four-column logit as another. Even the widest line fits 960.
    clean = rand(n, 1) < 0.2
    factor = torch.where(clean, 1.0, 0.72 + 0.43 * rand(n, 1))
    width = (actual * factor).round().long().clamp_(6, 32)
    origin = integer(6, 32, n, 1)
    gap = integer(1, 7, n, count) * (rand(n, count) < 0.065)
    target, (col, x, pitch) = address(width, origin, gap)
    scale = torch.where(clean, 1.0, 0.73 + 0.39 * rand(n, 1))
    motion = torch.where(clean, 0.0, 4.4 * rand(n, 1) - 2.2)
    old = actual.gather(1, col)
    pixel = ((x + 0.5) * old / pitch - 0.5).clamp_min_(0)
    pixel = torch.minimum(pixel, old - 1)
    # Render from a single image of 24 cells per line. Clamping before the
    # 32*j shift keeps interpolation from borrowing an adjacent glyph.
    sx = ((pixel + 32 * col + 0.5) * (2.0 / (32 * count)) - 1)[:, None].expand(
        -1, 32, -1
    )
    y = torch.arange(32, device=dev, dtype=torch.float32)
    sy = ((y[None] - 15.5 - motion) / (16 * scale))[:, :, None].expand(-1, -1, w)

    def arrange(tiles):
        return tiles.transpose(1, 2).reshape(n, 32, -1)

    plan = torch.stack([sx, sy], -1)
    base = arrange(bank.tiles[face, ids])
    page = F.grid_sample(
        base[:, None].float(),
        plan,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )[:, 0]
    inside = (x >= 0) & (x < pitch)
    cover = integer(1, 6, n, count)
    cover = torch.minimum(cover, (width // 5).clamp_min(1))
    cover *= (rand(n, count) < 0.15) & ~clean
    at = ((width - cover + 1) * rand(n, count)).floor().long()
    d = x - at.gather(1, col)
    hidden = inside & (d >= 0) & (d < cover.gather(1, col))
    page = page * (inside & ~hidden)[:, None]
    # The optical learner sees no interpolation parameters or boundaries.
    # Only the clean path receives the corresponding regular line.
    small = F.interpolate(
        page[:, None], size=(22, w * 11 // 16), mode="bilinear", align_corners=False
    )
    soft = F.interpolate(small, size=(32, w), mode="bilinear", align_corners=False)[
        :, 0
    ]
    blend = torch.where(rand(n, 1, 1) < 0.48, 0.30 + 0.70 * rand(n, 1, 1), 0.0)
    gray = page + (soft - page) * blend
    gray = gray * (0.66 + 0.34 * rand(n, 1, 1))
    gray += (rand(n, 32, w) - 0.5) * (rand(n, 1, 1) * 22.0)
    gray = torch.where(clean[:, :, None], page, gray)
    target.update(
        gray=gray.round().clamp_(0, 255).byte(),
        label=ids,
        face=face,
        clean=clean,
        erased=cover,
        original=arrange(bank.tiles[0, ids]),
        bank_width=actual,
    )
    return target
