"""A page is a collection of pictures with a stochastic relation between them.

Rectangles use pixel edges. No word identity, script tag or linguistic
dictionary enters any of the learned functions.
"""

from __future__ import annotations
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

SIDE = 1024
GRID = 4
K = 192
HEIGHT = 24
WIDTH = 128
KEY = 0
VALUE = 1
ROLES = ("question", "answer", "header", "other")
SIZE = 128


class Conv(nn.Sequential):
    def __init__(self, source, width, k=3, stride=1):
        super().__init__(
            nn.Conv2d(source, width, k, stride, padding=k // 2, bias=False),
            nn.BatchNorm2d(width, eps=1e-4),
            nn.SiLU(inplace=True),
        )


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(
            Conv(width, width),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width, eps=1e-4),
        )

    def forward(self, x):
        return F.silu(x + self.layers(x))


class Detector(nn.Module):
    """A position is a possible center, not a text category."""

    def __init__(self):
        super().__init__()
        self.first = nn.Sequential(nn.PixelUnshuffle(4), Conv(16, 32), Block(32))
        self.second = nn.Sequential(Conv(32, 64, stride=2), Block(64), Block(64))
        self.third = nn.Sequential(Conv(64, 96, stride=2), Block(96), Block(96), Conv(96, 64, k=1))
        self.middle = nn.Sequential(Block(64), Conv(64, 32, k=1))
        self.refine = nn.Sequential(Conv(32, 32), Block(32))
        self.out = nn.Conv2d(32, 9, 1)
        with torch.no_grad():
            self.out.bias.zero_()
            self.out.bias[0] = -4.0
            self.out.bias[3:5].copy_(torch.log(torch.tensor([16.0, 3.5])))

    def forward(self, page):
        a = self.first(page)
        b = self.second(a)
        mid = self.middle(b + F.interpolate(self.third(b), size=b.shape[-2:], mode="nearest"))
        return self.out(self.refine(a + F.interpolate(mid, size=a.shape[-2:], mode="nearest"))).float()


class Words(nn.Module):
    """One visual alphabet for both a letterpress strip and a marked area."""

    def __init__(self):
        super().__init__()
        self.shape = nn.Sequential(
            nn.PixelUnshuffle(2),
            Conv(4, 48),
            Block(48),
            Conv(48, 64, stride=2),
            Block(64),
            Conv(64, 96, stride=(2, 2)),
            Block(96),
            Conv(96, 96, stride=(1, 1)),
            nn.AdaptiveAvgPool2d((1, 6)),
            nn.Flatten(),
        )
        self.project = nn.Sequential(
            nn.Linear(6 * 96, 256), nn.LayerNorm(256), nn.SiLU(), nn.Linear(256, SIZE, bias=False)
        )
        self.scale = nn.Parameter(torch.tensor(3.0))

    def forward(self, x):
        return F.normalize(self.project(self.shape(x)).float(), dim=-1)

    def strength(self):
        return self.scale.clamp(1, 4.3).exp()


def gather(y, index):
    return y.flatten(2).transpose(1, 2).gather(1, index.unsqueeze(-1).expand(-1, -1, y.size(1)))


def to_box(center, extent):
    half = 0.5 * extent
    return torch.cat([center - half, center + half], dim=-1)


def boxes(raw, index, width):
    cell = torch.stack((index % width, index // width), dim=-1).float()
    center = cell + 0.5 + raw[..., 1:3].clamp(-1.5, 1.5)
    length = raw[..., 3:5].clamp(-1.0, 6.0).exp()
    return to_box(center * GRID, length * GRID)


@dataclass
class Regions:
    boxes: torch.Tensor
    score: torch.Tensor
    roles: torch.Tensor


def locate(output, amount=K):
    """Generate a fixed set of local modes from a single page forward pass."""
    logit = output[:, 0]
    peaks = logit.eq(F.max_pool2d(logit.unsqueeze(1), 3, 1, 1).squeeze(1))
    score, index = logit.masked_fill(~peaks, -1e4).flatten(1).topk(amount, dim=1)
    raw = gather(output, index)
    pos = boxes(raw, index, logit.size(-1)).clamp(0, logit.size(-1) * GRID)
    return Regions(pos, score, raw[..., 5:9])


def lattice(n, d):
    return (torch.arange(n, device=d, dtype=torch.float32) + 0.5) / n


def crop(page, rect, height=HEIGHT, width=WIDTH):
    """Read many regions from one image without replicating its pixels."""
    a, b, c, d = rect.unbind(-1)
    x = a[..., None] + (c - a)[..., None] * lattice(width, page.device)
    y = b[..., None] + (d - b)[..., None] * lattice(height, page.device)
    x = 2 * x / page.shape[-1] - 1
    y = 2 * y / page.shape[-2] - 1
    grid = torch.stack(torch.broadcast_tensors(x.unsqueeze(2), y.unsqueeze(3)), -1)
    data = F.grid_sample(page.float(), grid.flatten(1, 2), align_corners=False)
    return data.view(-1, 1, height, width)


def spatial_features(rect):
    """Describe distance in ink units as well as in the page frame."""
    lo, hi = rect.chunk(2, -1)
    c = (lo + hi) * 0.5
    wh = (hi - lo).clamp_min(1)

    def signed(x):
        return x.sign() * torch.log1p(x.abs())

    def delta(x):
        return x.unsqueeze(1) - x.unsqueeze(2)

    diff = delta(c)
    size = wh.unsqueeze(2)
    target = wh.unsqueeze(1)
    gap = diff - (size + target) / 2
    overlap = torch.minimum(hi.unsqueeze(1), hi.unsqueeze(2)) - torch.maximum(
        lo.unsqueeze(1), lo.unsqueeze(2)
    )
    lt = lo.unsqueeze(1) - hi.unsqueeze(2)
    rb = hi.unsqueeze(1) - lo.unsqueeze(2)
    edge = torch.cat(
        [
            diff / SIDE,
            signed(diff / size),
            signed(diff / target),
            signed(gap / size),
            signed(lt / target),
            signed(rb / size),
            signed(delta(lo) / size),
            signed(delta(hi) / size),
            overlap.clamp_min(0) / size,
            overlap.clamp_min(0) / target,
            delta(wh.log()),
            signed(diff / size[..., 1:]),
        ],
        dim=-1,
    )
    # 12 pairs of relative coordinates
    return torch.cat([c / SIDE, wh / SIDE, (wh / 16).log()], -1), edge


class Exchange(nn.Module):
    """A full-page message. Relative geometry influences which objects exchange context."""

    def __init__(self, width=96, heads=4, pair=48):
        super().__init__()
        self.heads = heads
        self.get = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3 * width))
        self.bias = nn.Linear(pair, heads, bias=False)
        self.out = nn.Linear(width, width)
        self.mlp = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width * 2), nn.SiLU(), nn.Linear(width * 2, width)
        )

    def forward(self, x, links, score):
        b, n, d = x.shape
        q, k, v = self.get(x).reshape(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        mask = self.bias(links).permute(0, 3, 1, 2) + F.logsigmoid(score)[:, None, None, :]
        read = F.scaled_dot_product_attention(q, k, v, mask.to(v.dtype))
        h = x + self.out(read.transpose(1, 2).reshape(b, n, d))
        return h + self.mlp(h)


class Links(nn.Module):
    def __init__(self):
        super().__init__()
        self.objects = nn.Sequential(nn.Linear(SIZE + 11, 96), nn.LayerNorm(96), nn.SiLU())
        self.geometry = nn.Sequential(nn.Linear(24, 48), nn.SiLU(), nn.Linear(48, 48))
        self.rounds = nn.ModuleList(Exchange() for _ in range(2))
        self.ends = nn.Linear(96, 96)
        self.pair = nn.Sequential(nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 1))
        self.roles = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 2))

    def forward(self, proposals, visual):
        one, two = spatial_features(proposals.boxes)
        score = proposals.score.float()
        obj = torch.cat(
            (one, proposals.roles.float().softmax(-1), score.sigmoid().unsqueeze(-1), visual.float()), -1
        )
        x = self.objects(obj)
        edges = self.geometry(two)
        for layer in self.rounds:
            x = layer(x, edges, score)
        u, v = self.ends(x).chunk(2, dim=-1)
        label, reply = self.roles(x).float().unbind(-1)
        weights = self.pair(edges + u.unsqueeze(2) + v.unsqueeze(1)).squeeze(-1).float()
        prior = F.logsigmoid(score)
        k = prior + F.logsigmoid(label)
        answer = prior + F.logsigmoid(reply)
        n = weights.shape[1]
        diagonal = torch.eye(n, device=score.device, dtype=torch.bool).unsqueeze(0)
        return k, (weights + answer[:, None, :]).masked_fill(diagonal, -torch.inf), label, reply


def address(similarity, keys, pairs):
    """Return normalized log masses for the key, its link and the marginal value."""
    first = F.log_softmax(similarity + keys[:, None, :], -1)
    second = F.log_softmax(pairs, -1)
    marginal = torch.logsumexp(first.unsqueeze(-1) + second.unsqueeze(1), dim=2)
    return first, second, marginal


def closest(regions, choice):
    """Geometry control. Use no gold rectangles, identities or application-specific field rules."""
    boxes = regions.boxes
    role = regions.roles.argmax(-1)
    a, b, c, d = boxes.unbind(-1)

    def here(x):
        return x.gather(1, choice)[:, :, None]

    def there(x):
        return x[:, None, :]

    def apart(x):
        return there(x) - here(x)

    dist = apart(a + c).square() + apart(b + d).square()
    ok = torch.arange(boxes.shape[1], device=boxes.device) != choice.unsqueeze(-1)
    candidates = ok & (there(role) == VALUE)
    candidates = torch.where(candidates.any(-1, keepdim=True), candidates, ok)
    right = candidates & (there(a) >= here(c)) & (there(d) > here(b)) & (there(b) < here(d))
    select = torch.where(right.any(-1, keepdim=True), right, candidates)
    return dist.masked_fill(~select, torch.inf).argmin(-1)


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.detector = Detector()
        self.words = Words()
        self.links = Links()

    def inventory(self):
        stats = {k: sum(p.numel() for p in v.parameters()) for k, v in self.named_children()}
        return stats | dict(total=sum(stats.values()))
