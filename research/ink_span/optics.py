"""Use continuous rows of 24 variable-width marks as training examples."""

from dataclasses import dataclass
import math
import torch
import numpy as np
from torch.nn import functional as F
from equisymbol.ink_span import eye
from . import study as s
from .study import c

LINES = 64
SIZE = 24
WIDTH = 960
STEPS = 8192
STEPS_LAYOUT = 2048


@dataclass
class Bank:
    tiles: torch.Tensor
    widths: torch.Tensor
    tags: torch.Tensor
    extras: torch.Tensor

    @classmethod
    def load(cls, d, device):
        with np.load(c.check(s.ALPHABET, d["shapes"]), allow_pickle=False) as z:
            return cls(**{k: torch.from_numpy(z[k]).to(device) for k in z})


def rate(step, total, peak):
    portion = (step + 1) / total
    return peak * (
        portion / 0.04
        if portion <= 0.04
        else 0.05 + 0.475 * (1 + math.cos(math.pi * (portion - 0.04) / 0.96))
    )


def identities(data, shape):
    device = data.tiles.device

    def sample(n):
        return torch.randint(n, shape, device=device)

    r = sample(32)
    return torch.where(
        r == 0,
        data.tags[sample(len(data.tags))],
        torch.where(
            r < 4, data.extras[sample(len(data.extras))], sample(data.tiles.shape[1])
        ),
    )


def batch(data, n=LINES, m=SIZE, style=None, noise=True):
    """Compose directly on device. Never store a labelled character on the raster."""
    dev = data.tiles.device

    def rng(*d):
        return torch.rand(d, device=dev)

    shape = (n, m)
    uniform = identities(data, shape)
    if style is None:
        seed = torch.randint(6, (n, 1), device=dev)
        face = torch.where(seed < 4, seed // 2, seed - 2)
    else:
        face = torch.full((n, 1), style, dtype=torch.long, device=dev)
    widths = data.widths[face, uniform]
    # A small amount of whitespace can separate arbitrary adjacent print.
    gap = (rng(n, m) < 0.045).long() * torch.randint(1, 7, shape, device=dev)
    need = (4 - (widths[:, :-1] + 1) // 2 - widths[:, 1:] // 2).clamp(min=0)
    gap[:, 1:] = torch.maximum(gap[:, 1:], need)
    origin = torch.randint(0, 23, (n, 1), device=dev)
    start = origin + (widths + gap).cumsum(1) - widths
    sites = start + widths // 2
    a = sites // 4
    # Turn column addresses into a triangular gather from the tile bank.
    u = torch.arange(WIDTH, device=dev)[None, :].expand(n, -1).contiguous()
    j = torch.searchsorted(start, u, right=True).sub_(1).clamp_(0, m - 1)
    rel = u - start.gather(1, j)
    keep = (rel >= 0) & (rel < widths.gather(1, j))
    offset = (
        (face * data.tiles.shape[1] + uniform.gather(1, j)) * 1024 + rel.clamp(0, 31)
    )[:, None]
    index = offset + torch.arange(32, device=dev)[None, :, None] * 32
    gray = data.tiles.flatten()[index] * keep[:, None]
    if noise:
        # Half the rows keep their original contrast. The remaining rows
        # get random contrast, and on occasion a light scanner blur.
        factor = 1 - 0.35 * (rng(n, 1, 1) < 0.5) * rng(n, 1, 1)
        source = gray.float()
        soft = F.avg_pool2d(source[:, None], 3, 1, 1)[:, 0]
        gray = (
            (
                factor
                * (
                    source
                    + (soft - source) * (0.55 * rng(n, 1, 1) * (rng(n, 1, 1) < 0.22))
                )
            )
            .round()
            .byte()
        )
    cap = WIDTH // 4
    occupied = torch.zeros((n, cap), device=dev, dtype=torch.float32)
    occupied.scatter_(1, a.clamp(max=cap - 1), 1)
    return dict(
        label=uniform,
        width=widths,
        site=a,
        shift=sites % 4,
        gray=gray,
        occupied=occupied,
        last=(start[:, -1] + widths[:, -1]),
        valid=((a[:, 1:] - a[:, :-1]) > 0).all(1),
    )


def gather(tensor, i):
    return tensor.gather(1, i[..., None].expand(-1, -1, tensor.shape[-1]))


def cost(net, b):
    box, v = net(b["gray"])
    n, m = b["site"].shape
    ids = b["site"].clamp(max=box.shape[1] - 1)
    pos = gather(box, ids).reshape(-1, 37)
    labels = b["label"].flatten()
    logits = net.score(gather(v, ids).reshape(-1, eye.DIM)).float()
    shape = F.cross_entropy(logits, labels)
    shift = F.cross_entropy(pos[:, 1:5], b["shift"].flatten())
    width = F.cross_entropy(pos[:, 5:37], b["width"].flatten() - 1)
    hit = b["occupied"]
    occ = (
        F.softplus(torch.where(hit > 0, -box[:, :, 0], box[:, :, 0])) * (1 + 3 * hit)
    ).mean()
    with torch.no_grad():
        tp = ((box[:, :, 0] >= 0) & (hit > 0)).sum()
        f1 = (2 * tp) / (hit.sum() + (box[:, :, 0] >= 0).sum()).clamp(min=1)
        f2 = (logits.argmax(1) == labels).float().mean()
        where = (pos[:, 1:5].argmax(1) == b["shift"].flatten()).float().mean()
        valid = ((b["last"] <= WIDTH) & b["valid"]).float().mean()
        info = torch.stack(
            (
                shape.detach(),
                occ.detach(),
                shift.detach(),
                width.detach(),
                f1,
                f2,
                where,
                valid,
            )
        )
    return shape + occ * 4 + 0.45 * shift + 0.35 * width, info


def layouts(bank, directions, n=32, steps=192):
    """Sequence supervision has no vocabulary names or lexical contexts."""
    dev = bank.tiles.device
    content = identities(bank, (n, steps))
    q = torch.randint(3, min(steps - 16, 64), (n, 1), device=dev)
    p = steps - q - 9
    i = torch.arange(steps, device=dev)[None, :]
    borders = torch.cat((torch.full_like(p, 3), p + 3, p + 6, p + 6 + q), dim=1)
    phase = (i[:, :, None] >= borders[:, None, :]).long().sum(2)
    tagid = (i - torch.where(phase == 2, p, torch.where(phase == 4, p + q, 0))).clamp(
        0, 8
    )
    content = torch.where(phase % 2 == 0, bank.tags[tagid], content)
    # Soft alternatives teach the separator to survive uncertain recognition.
    secondary = torch.randint(len(directions), (n, steps), device=dev)
    opacity = 0.22 * torch.rand((n, steps, 1), device=dev)
    opacity = opacity + 0.7 * (torch.rand_like(opacity) < 0.012)
    z = directions[content] * (1 - opacity) + directions[secondary] * opacity
    return z, phase


def region_loss(net, data, directions, steps):
    z, gold = layouts(data, directions, steps=steps)
    prediction = net(z)
    loss = F.cross_entropy(prediction.transpose(1, 2), gold, reduction="none")
    values = (loss * (1 + 6 * (gold % 2 == 0))).mean()
    with torch.no_grad():
        hits = prediction.argmax(-1) == gold
        results = torch.stack(
            (values.detach(), hits.float().mean(), hits.all(1).float().mean())
        )
    return values, results


@torch.inference_mode()
def assess(net, data, device, nt=16):
    """Independent lines of each face, including unknown class aliases."""
    with torch.random.fork_rng(devices=[0] if device == "cuda" else []):
        torch.manual_seed(s.SEED + 633)
        stats = {}
        for k in range(4):
            log = []
            for _ in range(nt):
                view = batch(data, style=k, noise=False)
                _, scores = cost(net, view)
                log.append(scores)
            stats[str(k)] = dict(
                zip(
                    (
                        "shape_nll",
                        "site_nll",
                        "offset_nll",
                        "width_nll",
                        "f1",
                        "shape",
                        "offset",
                        "intact",
                    ),
                    torch.stack(log).mean(0).tolist(),
                    strict=True,
                )
            )
        return stats
