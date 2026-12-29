"""One pass over every real run, interleaved with independent printed marks."""

from hashlib import sha256
import numpy as np
import torch
import torch.nn.functional as F
from research.ink_span import optics
from research.reading_refocus.lines import address
from . import study as s


def order(n, seed, total=s.BATCH * s.STEPS):
    if not 0 < n < total:
        raise ValueError("Wrong learning population")
    rng = np.random.Generator(np.random.PCG64(seed))
    base = np.arange(total, dtype=np.int32)
    base[n:] = -1
    rng.shuffle(base)
    return base


class Library:
    def __init__(self, data, seed, device="cuda"):
        course = s.course()
        with np.load(s.asset(data, s.FACES), allow_pickle=False) as z:
            self.bank = optics.Bank(**{k: torch.tensor(z[k], device=device) for k in z})
        natural = np.load(s.old.asset(course, s.old.ROWS), allow_pickle=False)
        assert tuple(natural.shape) == (1143254, s.SIZE)
        plan = order(len(natural), seed)
        assert np.array_equal(np.sort(plan[plan >= 0]), np.arange(len(natural)))
        self.permutation = sha256(plan.astype("<i4").tobytes()).hexdigest()
        self.rows = torch.tensor(natural, device=device)
        self.indices = torch.tensor(plan.reshape(s.STEPS, s.BATCH), device=device)
        self.real = len(natural)

    def batch(self, step):
        i = self.indices[step]
        keep = i >= 0
        choice = optics.identities(self.bank, (len(i), s.SIZE))
        keys = torch.where(keep[:, None], self.rows[i.clamp_min(0)].long(), choice)
        return place(self.bank, keys, keep)


def place(bank, keys, kept):
    n, m = keys.shape
    dev = keys.device
    w = optics.WIDTH

    def integer(lo, hi, *size):
        return torch.randint(lo, hi, size, device=dev)

    def uniform(*size):
        return torch.rand(size, device=dev)

    face = integer(0, 9, n, 1)
    src = bank.tiles[face, keys].transpose(1, 2).reshape(n, 32, m * 32)
    width = bank.widths[face, keys].long()
    kind = uniform(n, 1)
    stretch = 0.72 + 0.44 * uniform(n, 1)
    stretch = torch.where(kind < 0.18, 1.0, stretch)
    pitch = (width * stretch).round().long().clamp_(8, 32)
    sep = integer(1, 7, n, m) * (uniform(n, m) < 0.06)
    first = integer(6, 34, n, 1)
    target, (j, u, widths) = address(pitch, first, sep)
    # Actual pixel centres for the within-cell interpolator. No borrowing.
    extent = width.gather(1, j)
    col = torch.minimum(extent - 1, ((u + 0.5) * extent / widths - 0.5).clamp_min(0.0))
    gx = ((col + j * 32 + 0.5) * (2.0 / (m * 32)) - 1.0)[:, None].expand(-1, 32, -1)
    shift = (uniform(n, 1) - 0.5) * 4.8
    scale = 0.78 + uniform(n, 1) * 0.38
    y = torch.arange(32, device=dev).float()
    gy = ((y[None] - 15.5 - shift) / (16.0 * scale))[:, :, None].expand(-1, -1, w)
    image = F.grid_sample(
        src[:, None].float(),
        torch.stack((gx, gy), 3),
        mode="bilinear",
        align_corners=False,
        padding_mode="zeros",
    )[:, 0]
    visible = (u >= 0) & (u < widths)
    block = integer(1, 5, n, m) * (uniform(n, m) < 0.09)
    start = (uniform(n, m) * (pitch - block + 1)).long()
    occluded = (u >= start.gather(1, j)) & (u < (start + block).gather(1, j))
    image.mul_((visible & ~occluded)[:, None])
    small = F.interpolate(
        image[:, None], (21, w * 21 // 32), mode="bilinear", align_corners=False
    )
    blur = F.interpolate(small, (32, w), mode="bilinear", align_corners=False)[:, 0]
    alpha = uniform(n, 1, 1) * (uniform(n, 1, 1) < 0.54)
    image = image + alpha * (blur - image)
    image *= 0.62 + 0.38 * uniform(n, 1, 1)
    image += (uniform(n, 32, w) - 0.5) * (0.5 + 21 * uniform(n, 1, 1))
    image += uniform(n, 1, 1) * 13
    target.update(
        gray=image.round_().clamp_(0, 255).to(torch.uint8),
        label=keys,
        formation=kept,
        face=face,
        erased=block,
    )
    return target
