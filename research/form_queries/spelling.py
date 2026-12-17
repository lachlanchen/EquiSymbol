"""One visual encoder for printed questions and native fields.

No text vocabulary. The equality relation between training names is used only
to avoid treating other occurrences of the same question as distractors.
"""

from __future__ import annotations
import torch
from torch.nn import functional as F

from equisymbol import form_queries as q
from .camera import variation

BATCH = 128
STEPS = 8192
RATE = 0.001
SEED = 617342


def perturb(patch):
    """Per-example crop, displacement, spacing, thickness, ink and paper changes."""
    n = patch.shape[0]
    device = patch.device
    a, b, c, d, dist, angle, phase, dilation = torch.rand((8, n, 1, 1), device=device)
    x = 2 * q.lattice(q.WIDTH, device)[None, None] - 1
    y = 2 * q.lattice(q.HEIGHT, device)[None, :, None] - 1
    # Smooth horizontal stretch and compression with positive derivative.
    xx = x * (0.85 + 0.25 * a) + 0.11 * (b - 0.5) + 0.05 * (dist - 0.5) * torch.sin(9 * x + 6.28 * phase)
    yy = y * (0.76 + 0.38 * c) + 0.22 * (d - 0.5) + 0.2 * (angle - 0.5) * x
    grid = torch.stack(torch.broadcast_tensors(xx, yy), -1)
    p = F.grid_sample(patch[:, None].float() * (1 / 255.0), grid, align_corners=False)
    thick = F.max_pool2d(p, (1, 3), 1, (0, 1))
    light = -F.max_pool2d(-p, (1, 3), 1, (0, 1))
    a = dilation[:, None]
    image = torch.lerp(
        p, torch.where(a < 0.33, light, thick), ((a - 0.48).abs() - 0.15).clamp_min(0) * 1.17
    )
    return variation(image, small=True)


def both(scores, positive):
    def side(z):
        return (z.logsumexp(-1) - z.masked_fill(~positive, -torch.inf).logsumexp(-1)).mean()

    return 0.5 * (side(scores) + side(scores.T))


class Batches:
    def __init__(self, strips, arrays):
        self.images = strips
        text = arrays["questions"]
        self.codes = text[:, 2]
        self.page = text[:, 0]
        self.index = torch.arange(len(self.codes), device=self.codes.device)
        self.order = self.index
        counts = torch.bincount(self.page)
        self.block = counts.cumsum(0)
        self.start = self.block - counts
        self.left = 0
        self.step = 0

    def uniform(self, n):
        pieces = []
        while n:
            if self.left == 0:
                self.left = len(self.index)
                self.order = torch.randperm(self.left, device=self.codes.device)
            size = min(n, self.left)
            pieces.append(self.order[self.left - size : self.left])
            n -= size
            self.left -= size
        return torch.cat(pieces)

    def draw(self):
        self.step += 1
        if self.step % 2:
            return self.uniform(BATCH)
        # Build a block around each of sixteen examples. Repeated local
        # names and pages too short for distinct examples are allowed.
        seed = self.uniform(BATCH // 8)
        p = self.page[seed]
        begin = self.start[p]
        count = self.block[p] - begin
        return (
            begin[:, None]
            + (seed[:, None] - begin[:, None] + torch.arange(8, device=p.device)) % count[:, None]
        ).flatten()

    def objective(self, net):
        indices = self.draw()
        words = self.codes[indices]
        data = self.images.index_select(0, indices)
        samples = perturb(data.flatten(0, 1))
        with torch.autocast(device_type=data.device.type, dtype=torch.bfloat16, enabled=data.is_cuda):
            vec = net(samples)
        observed, sans, serif = vec.view(len(words), 3, -1).unbind(1)
        same = words[:, None] == words[None]
        scale = net.strength()

        def similarity(a, b):
            return both(scale * (a @ b.T), same)

        parts = torch.stack(
            [similarity(observed, sans), similarity(observed, serif), similarity(sans, serif)]
        )
        return 0.5 * (parts[0] + parts[1]) + 0.25 * parts[2], parts
