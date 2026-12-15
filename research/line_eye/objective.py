"""One common schedule for a dense classifier and three compact line readers."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from equisymbol import code
from radial.ilm.line_net import ALPHABET, SPAN, FEATURES, METHODS, RADIX, DIGITS, STRIDE, Line

MARKERS = (
    "objective",
    "presence",
    "box",
    "gap",
    "identity",
    "target",
    "masked",
    "observed",
    "positions",
    "hidden",
    "ids",
    "gaps",
)


def targets(device):
    assert RADIX == code.BASE and DIGITS == code.WIDTH
    return torch.as_tensor(code.encode(np.arange(ALPHABET)), dtype=torch.long, device=device)


def remap(marks):
    """Change partners for every non-space target in a nontrivial batch."""
    if marks.ndim != 1:
        raise ValueError("Packed target addresses required")
    take = torch.nonzero(marks, as_tuple=True)[0]
    return marks.scatter(0, take, marks[take].roll(len(take) // 2))


def cover(plane, positions, widths, hide):
    """Zero the union of marked advances, with no input mask channel."""
    b, n, w = plane.shape
    diff = torch.zeros((b, w + 1), device=plane.device, dtype=torch.int32)
    start = (positions - widths / 2).floor().long().clamp(0, w)
    stop = (positions + widths / 2).ceil().long().clamp(0, w)
    active = hide.to(torch.int32)
    diff.scatter_add_(1, start, active)
    diff.scatter_add_(1, stop, -active)
    return plane.masked_fill((diff.cumsum(-1, dtype=torch.int32)[:, :-1] > 0)[:, None, :], 0)


def prepare(raw, labels, points, rng):
    """Augment the full line. A location used for training never enters the image as an extra mark."""
    b, h, w = raw.shape
    device = raw.device

    def uniform(*shape):
        return torch.rand(*shape, device=device, generator=rng)

    dx = (uniform(b, 1) * 4).long()
    dy = (uniform(b, 1) * 3).long() - 1
    # Translate within the margins. A thin end punctuation mark can be close to an edge.
    x0, y0 = points.unbind(-1)
    dx = dx.masked_fill((x0.amax(1, keepdim=True) + dx) >= w, 0)
    x, y = x0 + dx, y0
    a = torch.arange(b, device=device)[:, None, None]
    i = (torch.arange(h, device=device) - dy).remainder(h)[:, :, None]
    j = (torch.arange(w, device=device) - dx).remainder(w)[:, None, :]
    im = raw[a, i, j].float().mul_(1 / 255.0)
    # Ballpoint and lighter impressions. Paper remains at zero.
    r = uniform(b, 1, 1)
    heavy = F.max_pool2d(im[:, None], 3, stride=1, padding=1).squeeze(1)
    pale = F.avg_pool2d(im[:, None], 3, stride=1, padding=1).squeeze(1)
    im = torch.lerp(im, torch.where(r < 0.4, heavy, pale), uniform(b, 1, 1) * 0.34)
    im = (im * (0.72 + 0.53 * uniform(b, 1, 1))).clamp_(0, 1)
    mask = (uniform(*labels.shape) < 0.125) & (labels > 1)
    return cover(im, x, y, mask), x, y, mask


def mean_among(t, mask):
    return (t * mask).sum() / mask.sum().clamp(min=1)


class Student(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in METHODS:
            raise ValueError(mode)
        self.mode = mode
        self.reader = Line(flat=mode == "flat")
        self.projector = (
            nn.Sequential(nn.Linear(SPAN, SPAN), nn.SiLU(), nn.Linear(SPAN, FEATURES))
            if mode in ("predict", "exchange")
            else None
        )

    def forward(self, raw, labels, points, rng, book, teacher=None):
        b, _, w = raw.shape
        im, cx, wd, hide = prepare(raw, labels, points, rng)
        q, h = self.reader(im)
        q = q.float()
        a, j = torch.nonzero(labels, as_tuple=True)
        x = cx[a, j] / STRIDE
        f = x.long()
        valid = ~hide[a, j]
        y = labels[a, j].long() - 1
        # Sparse heat map. A hidden center is omitted from the detection loss.
        truth = torch.zeros((b, w // STRIDE), device=q.device, dtype=q.dtype)
        truth[a, f] = 1
        weight = 1.0 - 0.85 * F.max_pool1d(truth[:, None], 3, stride=1, padding=1).squeeze(1)
        weight[a, f] = valid.float()
        logits = q[..., 0]
        p = logits.sigmoid()
        ce = F.binary_cross_entropy_with_logits(logits, truth, reduction="none")
        score = (weight * (truth - p).square() * ce).sum() / valid.sum().clamp(min=1)
        at = q[a, f]
        expected = torch.stack((x - f - 0.5, (wd[a, j] / 16).log()), -1)
        error = F.smooth_l1_loss(at[:, 1:3], expected, beta=0.15, reduction="none")
        box = mean_among(error[:, 0] + 2 * error[:, 1], valid)
        blank = y == 0
        gap = mean_among(
            F.binary_cross_entropy_with_logits(at[:, 3], blank.float(), reduction="none"), valid
        )
        z = h[a, f]
        choices = self.reader.classify(z).float()
        if self.mode == "flat":
            per = F.cross_entropy(choices, y, reduction="none")
            success = choices.argmax(-1) == y
        else:
            v = choices.view(-1, DIGITS, RADIX)
            indexes = book[y]
            per = (
                F.cross_entropy(v.flatten(0, 1), indexes.flatten(), reduction="none")
                .reshape(-1, DIGITS)
                .mean(-1)
            )
            success = (v.argmax(-1) == indexes).all(-1)
        ids = mean_among(per, valid)
        target = masked = observed = ids.new_zeros(())
        if self.projector is not None:
            partner = remap(y) if self.mode == "exchange" else y
            pred = F.normalize(self.projector(z).float(), dim=1)
            cosine = (pred * teacher[partner]).sum(1)
            masked = mean_among(1 - cosine, ~valid)
            observed = mean_among(1 - cosine, valid & ~blank)
            target = 0.5 * (masked + observed)
        loss = score + box + gap * 0.5 + ids + target
        with torch.no_grad():
            slots = valid.float().sum()
            withheld = (~valid).float().sum()
            hits = (success & valid).float().sum()
            gaps = (((at[:, 3] > 0) == blank) & valid).float().sum()
            stats = torch.stack(
                [loss, score, box, gap, ids, target, masked, observed, slots, withheld, hits, gaps]
            )
        return loss, stats


def summarize(stats, steps):
    vals = stats.tolist()
    assert len(MARKERS) == len(vals)
    obs = vals[8]
    return dict(
        zip(
            MARKERS,
            [*(v / steps for v in vals[:8]), int(obs), int(vals[9]), vals[10] / obs, vals[11] / obs],
            strict=True,
        )
    )
