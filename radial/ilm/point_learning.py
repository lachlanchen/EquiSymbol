"""A trainable visual relation over two physical readings of a full page.

Only the first branch, Point, is needed for serving. The predictor sees hidden
page ink, the intact question and line geometry. Neither correspondence map
has access to annotations or a dictionary of possible characters.
"""

from __future__ import annotations
from copy import deepcopy
from typing import NamedTuple
import math
import torch
from torch import nn
from torch.nn import functional as F

from .point import Point, Field, Request, WIDTH, indices, loss

DECAY = 0.996
RATE = 0.5
BLOCK = 6
MODES = ("fixed", "learned", "predict")


class Link(NamedTuple):
    """Two maps from physical cells to group indices, -1 for unpaired cells.
    The last tensor gives the count of cells in each view of every group."""

    first: torch.Tensor
    second: torch.Tensor
    counts: torch.Tensor


class Lesson(NamedTuple):
    first: Field
    second: Field
    labels: Link
    request: Request
    answers: torch.Tensor


def freeze(n, device, generator=None):
    """One quarter of blocks in expectation, at least one if n>0."""
    count = math.ceil(n / BLOCK)
    if not count:
        return torch.empty(0, dtype=torch.bool, device=device)
    select = torch.rand(count, device=device, generator=generator) < 0.25
    force = torch.randint(count, (1,), device=device, generator=generator)
    use = select | ((~select.any()) & (torch.arange(count, device=device) == force))
    return use.repeat_interleave(BLOCK)[:n]


def concealed(mapping, choose):
    return F.pad(choose, (1, 0))[mapping.long() + 1]


def means(z, mapping, counts):
    """One vector per region, with total weight independent of the number of cuts."""
    x = z.flatten(0, -2).float()
    out = x.new_zeros((len(counts) + 1, x.size(-1)))
    out.index_add_(0, mapping.flatten().long() + 1, x)
    return out[1:] / counts.float().clamp_min(1)[:, None]


def first_question(request):
    return Request(request.glyphs[:, :1], request.lengths[:, :1])


def plus_blank(request):
    return Request(
        torch.cat((request.glyphs, torch.zeros_like(request.glyphs)), 1), request.lengths.repeat(1, 2)
    )


class Apprentice(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError("Choose fixed, learned or predict")
        self.mode = mode
        self.model = Point(mode == "learned")
        self.teacher = deepcopy(self.model).eval().requires_grad_(False)
        self.predictor = nn.Sequential(
            nn.Linear(WIDTH, 2 * WIDTH), nn.SiLU(), nn.Linear(2 * WIDTH, WIDTH)
        )

    def objective(self, lesson, choose):
        if lesson.first.page.size(0) != 1:
            raise ValueError("Link addresses describe one whole page")
        m = lesson.labels
        q = first_question(lesson.request)
        mask = concealed(m.first, choose)
        local = self.model.describe(lesson.first, q, mask)
        regions = means(local, m.first, m.counts[:, 0])
        guess = self.predictor(regions if self.mode == "predict" else regions.detach()).float()
        with torch.no_grad():
            intact = self.teacher.describe(lesson.second, plus_blank(q))
            delta = intact[:, 0].float() - intact[:, 1].float()
            target = means(delta, m.second, m.counts[:, 1])
        present = choose & (torch.linalg.vector_norm(target, dim=-1) > 1.0e-5)
        cosine = F.cosine_similarity(guess, target, dim=-1, eps=1.0e-5)
        n = present.sum()
        aux = ((1.0 - cosine) * present).sum() / n.clamp_min(1)
        return aux, n, mask.sum()

    def forward(self, lesson, choose):
        answer = self.model(lesson.first, lesson.request)
        task = loss(answer.logits, lesson.answers)
        aux, n, m = self.objective(lesson, choose)
        with torch.no_grad():
            got = indices(answer.logits)
            good = lesson.answers != -1
            right = (got == lesson.answers) & good
            positive = lesson.answers[..., 0] != -2
            both = right.all(-1)
            metrics = torch.stack(
                (
                    task.detach(),
                    aux.detach(),
                    n.float(),
                    m.float(),
                    right.sum().float(),
                    good.sum().float(),
                    (positive & both).sum().float(),
                    positive.sum().float(),
                    (~positive & both).sum().float(),
                    (~positive).sum().float(),
                )
            )
        return task + RATE * aux, metrics

    @torch.no_grad()
    def follow(self):
        torch._foreach_lerp_(list(self.teacher.parameters()), list(self.model.parameters()), 1.0 - DECAY)


def optimizer(net, cuda=False):
    return torch.optim.AdamW(
        [dict(params=list(net.model.parameters())), dict(params=list(net.predictor.parameters()))],
        lr=1.0e-3,
        betas=(0.9, 0.97),
        eps=1.0e-8,
        weight_decay=0.03,
        fused=cuda,
    )


def rate(i, steps):
    t = i / steps
    if t <= 0.04:
        return 0.0012 * t / 0.04
    return 0.00006 + 0.00114 * (1.0 + math.cos(math.pi * (t - 0.04) / 0.96)) / 2.0


def update(net, opt, lesson, i, steps, generator=None):
    gpu = lesson.first.page.is_cuda
    for group in opt.param_groups:
        group["lr"] = rate(i, steps)
    choose = freeze(len(lesson.labels.counts), lesson.first.page.device, generator)
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=gpu):
        cost, metrics = net(lesson, choose)
    cost.backward()
    # Separate clips keep the detached predictor from changing the supervised gradient.
    primary = nn.utils.clip_grad_norm_(net.model.parameters(), 1.0)
    extra = nn.utils.clip_grad_norm_(net.predictor.parameters(), 1.0)
    opt.step()
    net.follow()
    return torch.cat((metrics, primary[None].float(), extra[None].float()))
