"""A representation before the question and a correction after the question."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from equisymbol.page_first import Reader, split
from equisymbol.phrase_reader import D
from equisymbol.evidence_reader import EvidenceReader
from research.reading_transfer import interaction
from research.visual_phrases import learning as base
from research.evidence_geometry import learning as old, geometry as g

SEED = 617601
ARMS = ("joint", "page", "predict")


class Student(Reader):
    def __init__(self, count, *, joint):
        super().__init__(count, joint=joint)
        self.predict = nn.ModuleList(nn.Linear(D, D, bias=False) for _ in range(2))
        nn.init.eye_(self.predict[0].weight)
        nn.init.zeros_(self.predict[1].weight)


def address(words):
    """One observation per page run. Exclude begin, delimiter, end and padding."""
    first = split(words)
    k = torch.arange(words.shape[1], device=words.device)[None, :]
    return (k > first) & (words != 2) & (words != 1)


def companion(words, n):
    """Index the twin's page using the same local run. The questions may differ in length."""
    width = words.shape[1]
    x = split(words[: 2 * n])
    offset = x.reshape(n, 2).flip(1).flatten()[:, None] - x
    return (torch.arange(width, device=words.device)[None, :] + offset).clamp(0, width - 1)


def twins(v, other):
    n = len(other)
    swapped = v[:n].reshape(n // 2, 2, *v.shape[1:]).flip(1).flatten(0, 1)
    return swapped.gather(1, other[..., None].expand(-1, -1, v.shape[2]))


@torch.no_grad()
def reference(teacher, field):
    j, active, cells = teacher.features(field)
    x = teacher.context(field, j, cells, 0.0)
    return teacher.pick(field, x, cells, j, active), x


def parts(target, live, other):
    x = target.float().masked_fill(~live[..., None], 0.0)
    center = x.sum(1, keepdim=True) / live.sum(1, keepdim=True)[..., None].clamp_min(1)
    x = F.normalize(x - center, dim=-1).masked_fill(~live[..., None], 0.0)
    n = len(other)
    delta = (0.5 * (x[:n] - twins(x, other))).masked_fill(~live[:n, ..., None], 0.0)
    shared = x.clone()
    shared[:n] -= delta
    return shared, delta


def distance(heads, read, live, common, difference):
    n = len(difference)
    number = live.sum(1).clamp_min(1)

    def error(guess, target):
        return ((guess.float() / math.sqrt(D) - target).square().sum(-1) * live[: len(target)]).sum(1)

    first = error(heads[0](read.store), common)
    if n:
        second = error(heads[1](read.joint[:n]), difference)
        return torch.cat((first[:n] + second, first[n:])) / number
    return first / number


def optimizer(net):
    groups = defaultdict(list)
    for name, p in net.named_parameters():
        if name.startswith(("predict.",)):
            peak = 5e-4
        elif name.startswith(("start.", "book.", "sequence", "layers.")):
            peak = 1.5e-5
        else:
            peak = 1e-4
        decay = p.ndim >= 2 and not name.startswith(("book.", "sequence"))
        groups[peak, decay].append(p)
    return torch.optim.AdamW(
        [
            dict(params=t, peak=peak, weight_decay=0.01 if decay else 0.0)
            for (peak, decay), t in groups.items()
        ],
        betas=(0.9, 0.999),
        eps=1e-8,
        fused=True,
    )


@dataclass
class Run:
    name: str
    model: Reader
    teacher: EvidenceReader
    optimizer: torch.optim.Optimizer
    draw: torch.Generator
    weights: torch.Tensor

    @classmethod
    def create(cls, name, model, teacher):
        if name not in ARMS or teacher.training or any(t.requires_grad for t in teacher.parameters()):
            raise ValueError("Wrong condition or unfrozen teacher")
        device = next(model.parameters()).device
        return cls(
            name,
            model,
            teacher,
            optimizer(model),
            torch.Generator(device=device).manual_seed(SEED + 1),
            torch.tensor(old.LANGUAGE, device=device),
        )

    def step(self, course, i):
        ids = torch.as_tensor(course.plan[i].ids, dtype=torch.long, device=self.weights.device)
        collections = course.rows.index_select(0, ids)[:, 0]
        return self.update(course[i], self.weights[collections], i + 1, len(course.plan))

    def update(self, batch, weight, step, total):
        field, gold, n = batch
        for group in self.optimizer.param_groups:
            group["lr"] = group["peak"] * base.rate(step, total)
        self.optimizer.zero_grad(set_to_none=True)
        live = address(field.words)
        regression = torch.zeros_like(weight)
        with torch.autocast("cuda", torch.bfloat16, enabled=weight.is_cuda):
            clean, teacher = reference(self.teacher, field)
            read = self.model.states(field)
            if self.name == "predict":
                common, delta = parts(teacher, live, companion(field.words, n))
                regression = distance(self.model.predict, read, live, common, delta)
        scores = read.scores
        nll, binding, delta = interaction.losses(scores, field.sizes, gold, n)
        divergence = g.divergence(scores, clean)
        per = nll + old.DISTILL * g.TEMPERATURE**2 * divergence + regression
        paired = weight[: 2 * n].reshape(n, 2).mean(-1)
        loss = (per * weight).mean() + old.PAIR * (paired * binding).sum() / max(1, n)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        torch._assert_async(loss.isfinite() & norm.isfinite(), "Nonfinite visual prediction")
        self.optimizer.step()
        with torch.no_grad():
            local = scores.argmax(-1) - g.WIDTH * field.sizes[:, 0]
            hits = ((gold == local[:, None]) & (gold >= 0)).any(-1)
            q = hits[: 2 * n].reshape(n, 2).all(1).sum()
            vals = loss.new_tensor([len(hits), n, 0.0])
            # All passage runs and their physical marks contribute to the comparison.
            return (
                torch.stack(
                    (
                        vals[0],
                        vals[1],
                        hits.sum(),
                        q,
                        (delta > 0).sum(),
                        nll.sum(),
                        binding.sum(),
                        norm,
                        vals[2],
                        loss,
                        ((field.words != 1).sum(-1) > 512).sum(),
                        (field.words != 1).sum(),
                        (weight == 2).sum(),
                        live.sum(),
                        field.sizes[:, 1].sum(),
                        divergence.sum(),
                        regression.sum(),
                    )
                )
                .double()
                .detach()
            )
