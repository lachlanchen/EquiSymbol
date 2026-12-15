"""Joint embedding prediction across a change of visual alphabet.

A training example has two questions about the same two sites. The teacher
sees the original page. Each student view may replace an entire phrase by
one anonymous illustration. Only the auxiliary loss receives the alignment.
"""

from __future__ import annotations
from copy import deepcopy
from dataclasses import dataclass
import torch
from torch import nn

from ..stream_glance import RANK
from ..stream_image_pointer import INTERVAL, joint

MODES = ("detached", "displaced", "whole", "interaction")
EPS = 1e-6
DECAY = 0.996


def difference(x):
    """Eliminate both main effects at a two-question, two-location grid."""
    if x.ndim < 3 or x.shape[-3:-1] != (2, 2):
        raise ValueError("Need two questions and two locations")
    return (x[..., 0, 0, :] - x[..., 0, 1, :]) - (x[..., 1, 0, :] - x[..., 1, 1, :])


def cosine(u, v):
    if u.shape != v.shape or not u.is_floating_point() or not v.is_floating_point():
        raise ValueError("Expected corresponding hidden vectors")

    def unit(x):
        value = x.float()
        return value / value.norm(dim=-1, keepdim=True).clamp_min(EPS)

    return (unit(u) * unit(v)).sum(-1)


def pool(states, sizes, answers, *, displace=False):
    """Use each question's own prefix length to locate both sites.

    Adjacent rows have the same passage and possibly unequal question lengths.
    A target is (absolute first cell)*96 + width - 1. A displaced site wraps
    inside the page, never into either question or a pad.
    """
    if (
        states.ndim != 3
        or len(states) % 2
        or len(states) == 0
        or sizes.shape != (len(states), 2)
        or answers.shape != (len(states),)
        or answers.dtype != torch.long
        or sizes.dtype != torch.long
    ):
        raise ValueError("Expected pairs of aligned page observations")
    n, t, c = states.shape
    q, p = sizes.unbind(1)
    site = answers // INTERVAL - q
    widths = 1 + answers % INTERVAL
    left = site.reshape(-1, 2)
    right = (site + widths).reshape(-1, 2)
    torch._assert_async(
        ((q > 0) & (q + p <= t) & (site >= 0) & (site + widths <= p)).all(), "Unrepresentable answer"
    )
    torch._assert_async(
        ((p[0::2] == p[1::2]) & ((right[:, 0] <= left[:, 1]) | (right[:, 1] <= left[:, 0]))).all(),
        "Use two disjoint locations in a common passage",
    )
    pos = site.reshape(-1, 1, 2, 1)
    size = widths.reshape(-1, 1, 2, 1)
    offset = torch.arange(INTERVAL, device=states.device)
    actual = p.reshape(-1, 2, 1, 1)
    starts = pos + actual // 2 if displace else pos
    idx = q.reshape(-1, 2, 1, 1) + (starts + offset) % actual
    x = states.gather(1, idx.reshape(n, -1, 1).expand(-1, -1, c)).reshape(-1, 2, 2, INTERVAL, c)
    y = x.masked_fill((offset >= size)[..., None], 0)
    return y.float().sum(-2) / size.float()


@dataclass(frozen=True)
class Signals:
    predicted: torch.Tensor
    original: torch.Tensor
    displaced: torch.Tensor

    def loss(self, mode):
        if mode not in MODES:
            raise ValueError("Unknown interaction intervention")
        y = difference(self.predicted)
        clean = difference(self.original)
        other = difference(self.displaced)
        if mode == "whole":
            measure = cosine(self.predicted, self.original)
        else:
            measure = cosine(y, other if mode == "displaced" else clean)
        return 1.0 - measure.mean()

    @torch.no_grad()
    def metrics(self):
        p = difference(self.predicted)
        z = difference(self.original)
        return torch.stack(
            (
                cosine(p, z).mean(),
                cosine(p, difference(self.displaced)).mean(),
                cosine(self.predicted, self.original).mean(),
                (p.norm(dim=-1) < EPS).float().mean(),
                (z.norm(dim=-1) < EPS).float().mean(),
            )
        )


class Interaction(nn.Module):
    """Disposable training components. At inference only .reader is needed."""

    def __init__(self, reader):
        super().__init__()
        self.reader = reader
        self.target = deepcopy(reader).requires_grad_(False).eval()
        dim = reader.field.shape.output
        self.project = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim)
        )

    def train(self, mode=True):
        super().train(mode)
        self.target.eval()
        return self

    @torch.no_grad()
    def advance(self, decay=DECAY):
        if not 0 <= decay < 1:
            raise ValueError("Invalid averaging rate")
        torch._foreach_lerp_(list(self.target.parameters()), list(self.reader.parameters()), 1.0 - decay)

    def signals(self, student, sizes, answers, original, targets, bank, *, mode):
        if mode not in MODES or self.target.training:
            raise ValueError("Check training mode")
        if len(student) != 2 * len(targets) or len(targets) != len(original.sizes):
            raise ValueError("Need two registered substitutions per complete page")
        teacher_sizes = original.sizes
        m = teacher_sizes[:, 0].view(-1, 1, 2)
        torch._assert_async((m == sizes[:, 0].reshape(-1, 2, 2)).all(), "Question pairing mismatch")
        with torch.no_grad():
            intact = self.target.states(original, bank)
            clean = pool(intact, teacher_sizes, targets)
            opposite = pool(intact, teacher_sizes, targets, displace=True)
        source = student.detach() if mode == "detached" else student
        adapted = pool(source, sizes, answers)
        prediction = self.project(adapted).float().reshape(len(clean), 2, 2, 2, -1)
        return Signals(
            prediction, clean[:, None].expand_as(prediction), opposite[:, None].expand_as(prediction)
        )

    def read(self, page, bank):
        """Identical endpoint order and stochastic path to the ordinary reader."""
        h = self.reader.states(page, bank)
        first, last, a, z = self.reader.ends(h).split((1, 1, RANK, RANK), -1)
        return joint(
            first[..., 0], last[..., 0], a, z, self.reader.length, page.sizes[:, 0], page.sizes.sum(-1)
        ), h
