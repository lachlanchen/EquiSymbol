"""Dense geometric supervision and alignment-free supervision by pictured sequences."""

import math
from statistics import median

import numpy as np
import torch
from torch.nn import functional as F

from equisymbol import scan_pixels as px, scan_vision as vision


PATCH = (256, 320)
N = 24
WORDS = 512
EPOCHS = (8, 6, 4, 3, 2, 1)
ROLES = ("locate", "read")


def budget(times, steps, role):
    if (
        role not in ROLES
        or steps <= 0
        or len(times) != 128
        or not all(math.isfinite(x) and x > 0 for x in times)
    ):
        raise ValueError("Require full timing probe")
    reads = times[-96:]
    each = max(sum(reads) / len(reads), median(reads)) * 1.10
    maximum = 720 if role == "locate" else 1080
    n = next((k for k in EPOCHS if steps * k * each <= maximum), 0)
    return dict(
        allowance=maximum, epochs=n, steps=n * steps, forecast=n * steps * each, per_epoch=steps * each
    )


def rate(i, total, role):
    if role not in ROLES or not 0 <= i < total:
        raise ValueError("Unscheduled update")
    n = math.ceil(total * 0.05)
    peak = 0.003 if role == "locate" else 0.0006
    f = (i + 1) / n if i < n else 0.525 + 0.475 * math.cos(math.pi * (i + 1 - n) / (total - n))
    return peak * f


def slices(fold, seed, replicate):
    """Indices on disk, by role. A word shuffle includes every admitted crop."""
    size = sum(z["labels"] for z in fold)
    indices = np.empty(size, np.int64)
    hi = 0
    for z in fold:
        n = z["labels"]
        indices[hi : hi + n] = np.arange(z["start"], z["start"] + n)
        hi += n
    if hi != size or not size:
        raise ValueError("Empty training roster")
    np.random.Generator(np.random.PCG64(seed + replicate)).shuffle(indices)
    return np.resize(indices, math.ceil(hi / WORDS) * WORDS).reshape(-1, WORDS)


def patches(fold, seed, replicate):
    indices = np.array([z["index"] for z in fold], np.int64)
    if not len(indices):
        raise ValueError("No training pages")
    h, w = PATCH
    steps = math.ceil(len(indices) * px.SIDE**2 / (h * w * N))
    rng = np.random.Generator(np.random.PCG64(seed + replicate))
    return np.stack(
        [
            rng.choice(indices, (steps, N)),
            rng.integers(0, 1 + (px.SIDE - h) // px.STEP, (steps, N)),
            rng.integers(0, 1 + (px.SIDE - w) // px.STEP, (steps, N)),
        ],
        -1,
    )


def draw(seed, device, *shape):
    return torch.rand(*shape, generator=seed, device=device)


class Crops:
    """Select a patch and gather only the targets required for that patch."""

    def __init__(self, image, grid, boxes):
        self.image = image
        self.grid = grid
        self.boxes = boxes
        h, w = PATCH
        d = image.device
        self.y = torch.arange(h, device=d)[None, :, None]
        self.x = torch.arange(w, device=d)[None, None, :]
        self.gy = self.y[:, : h // px.STEP, :]
        self.gx = self.x[:, :, : w // px.STEP]

    def __call__(self, schedule, rng):
        i, y, x = [k[:, None, None] for k in schedule.unbind(-1)]
        p = px.STEP
        raw = self.image[i, self.y + y * p, self.x + x * p]
        ink = raw.float() / 255
        ink = (ink * (0.75 + 0.4 * draw(rng, ink.device, len(i), 1, 1))).clamp_max(1.0)
        rows, cols = self.gy + y, self.gx + x
        idx = self.grid[i, rows, cols].long()
        a, b, c, d = self.boxes[i, idx].unbind(-1)
        yy, xx = rows + 0.5, cols + 0.5
        target = torch.stack([xx - a, yy - b, c - xx, d - yy], 1).clamp_min(0)
        return ink, idx.ne(0), target


def locate(z, dist, binary, target):
    """Focal center likelihood, matched rectangle IoU and log side errors."""
    p = z.sigmoid()
    weights = binary.float()
    n = weights.sum().clamp_min(1.0)
    focal = torch.where(binary, F.softplus(-z) * (1 - p).square(), 0.4 * F.softplus(z) * p.square())
    cls = focal.sum() / n

    def area(v):
        return (v[:, 0] + v[:, 2]) * (v[:, 1] + v[:, 3])

    common = area(torch.minimum(dist, target))
    iou = common / (area(dist) + area(target) - common).clamp_min(1e-6)
    misses = ((1 - iou) * weights).sum() / n
    d = F.smooth_l1_loss(dist.log(), target.clamp_min(0.05).log(), reduction="none")
    sizes = (d.mean(1) * weights).sum() / n
    loss = cls + 2 * misses + 0.25 * sizes
    with torch.no_grad():
        accepted = p >= 0.45
        score = (accepted & binary).float().sum() / accepted.float().sum().clamp_min(1.0)
        metrics = torch.stack((loss, cls, misses, sizes, score, n))
    return loss, metrics


class Samples:
    def __init__(self, crops, labels, keys):
        self.image = crops
        self.labels = labels
        self.keys = keys
        self.lengths = (labels != 0).sum(1)
        self.device = crops.device
        self.input_sizes = torch.full((WORDS,), px.SLOTS, dtype=torch.long, device=self.device)

        def axis(n):
            return (torch.arange(n, device=self.device).float() + 0.5) * 2 / n - 1

        y, x = torch.meshgrid(axis(32), axis(px.W), indexing="ij")
        self.grid = torch.stack([x, y], -1)
        self.factor = torch.tensor([2 / px.W, 2 / 32], device=self.device)

    def __call__(self, rows, rng):
        raw = self.image.index_select(0, rows).float() / 255
        labels = self.labels.index_select(0, rows)
        lengths = self.lengths.index_select(0, rows)
        r = draw(rng, self.device, len(rows), 1, 1, 5)
        offset = (r[..., :2] * 6 - 3) * self.factor
        grid = (self.grid - offset) / (0.94 + r[..., 2:4] * 0.12)
        x = F.grid_sample(raw[:, None], grid, align_corners=False)[:, 0]
        x = (x * (0.7 + 0.55 * r[..., 4])).clamp_max(1.0)
        return x, labels, lengths


def ctc(z, labels, frame_lengths, target_lengths):
    x = z.transpose(0, 1).float().contiguous()
    costs = F.ctc_loss(x, labels, frame_lengths, target_lengths, blank=0, reduction="none")
    loss = (costs / target_lengths).mean()
    with torch.no_grad():
        greed = z.argmax(2)
        first = (greed != 0) & (greed != F.pad(greed[:, :-1], (1, 0)))
        starts = first.sum(1)
        stats = torch.stack(
            [
                loss,
                costs.mean(),
                greed.eq(0).float().mean(),
                starts.float().mean(),
                (starts == target_lengths).float().mean(),
                target_lengths.sum().float(),
            ]
        )
    return loss, stats


def training_loss(net, role, data, selection, rng, amp):
    if role == "locate":
        ink, target, rect = data(selection, rng)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            z, d = net(ink)
        return locate(z, d, target, rect)
    if role != "read":
        raise ValueError("Unscheduled optical objective")
    ink, labels, lengths = data(selection, rng)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        prediction = vision.law(net, ink, data.keys)
    return ctc(prediction, labels, data.input_sizes, lengths)
