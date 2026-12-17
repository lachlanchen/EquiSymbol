"""Train a reader to predict where the deeper intact reader would find evidence."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from equisymbol.evidence_reader import EvidenceReader
from research.question_change.paths import NAMES, ZH
from research.reading_transfer import interaction
from research.visual_phrases import learning as base
from . import geometry as g

STUDENTS = ("posterior", "forecast", "shifted")
ARMS = ("deep", *STUDENTS)
SEED = 617231
LANGUAGE = [2.0 if s in ZH else 1.0 for s in NAMES]
TUNE = 2e-5
NEW = 1e-4
PAIR = 0.25
IMPROVE = 2.0
DISTILL = 0.5
METRICS = (*base.FIELDS, "double_weight", "covered_runs", "covered_marks", "divergence", "distance")


@dataclass
class Run:
    name: str
    model: EvidenceReader
    teacher: EvidenceReader | None
    optimizer: torch.optim.Optimizer
    draw: torch.Generator
    weights: torch.Tensor

    @classmethod
    def create(cls, name, model, teacher=None):
        if name not in ARMS or (name == "deep") != (teacher is None):
            raise ValueError("Wrong training condition")
        opt = base.optimizer(model)
        if name != "deep":
            if teacher.training or any(v.requires_grad for v in teacher.parameters()):
                raise ValueError("Teacher must stay frozen")
            for group in opt.param_groups:
                assert group["peak"] in (base.TUNE, base.NEW)
                group["peak"] = TUNE if group["peak"] == base.TUNE else NEW
        device = next(model.parameters()).device
        draw = torch.Generator(device=device).manual_seed(SEED + 1)
        return cls(name, model, teacher, opt, draw, torch.tensor(LANGUAGE, device=device))

    def step(self, course, i):
        batch = course[i]
        ids = torch.as_tensor(course.plan[i].ids, dtype=torch.long, device=self.weights.device)
        group = course.rows.index_select(0, ids)[:, 0]
        blend = 0.0 if self.teacher is None else base.weight(i, course.length)
        return self.update(batch, self.weights[group], blend, i + 1, len(course.plan))

    def update(self, batch, weight, blend, step, total):
        field, gold, n = batch
        scale = base.rate(step, total)
        for group in self.optimizer.param_groups:
            group["lr"] = group["peak"] * scale
        self.optimizer.zero_grad(set_to_none=True)
        hidden = erased = weight.new_zeros(())
        divergence = distance = torch.zeros_like(weight)
        with torch.autocast("cuda", torch.bfloat16, enabled=weight.is_cuda):
            if self.teacher is not None:
                clean, keys = self.teacher.targets(field)
                field, hidden, erased = g.conceal(field, self.draw)
            scores = self.model(field, blend)
        nll, binding, delta = interaction.losses(scores, field.sizes, gold, n)
        if self.teacher is not None:
            divergence = g.divergence(scores, clean)
            if self.name != "posterior":
                address = g.centered(keys, field.sizes, self.name == "shifted")
                distance = g.discrepancy(scores, clean, address)
        per = nll + DISTILL * g.TEMPERATURE**2 * divergence + IMPROVE * distance
        paired = weight[: 2 * n].reshape(n, 2).mean(-1)
        loss = (per * weight).mean() + PAIR * (paired * binding).sum() / max(1, n)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        torch._assert_async(loss.isfinite() & norm.isfinite(), "Invalid evidence loss")
        self.optimizer.step()
        with torch.no_grad():
            local = scores.argmax(-1) - g.WIDTH * field.sizes[:, 0]
            hits = ((gold == local[:, None]) & (gold >= 0)).any(-1)
            q = hits[: 2 * n].reshape(n, 2).all(1).sum()
            vals = loss.new_tensor([len(hits), n, blend])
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
                        hidden,
                        erased,
                        divergence.sum(),
                        distance.sum(),
                    )
                )
                .double()
                .detach()
            )


def totals(x, n):
    core = base.totals(x[: len(base.FIELDS)], n)
    extra = dict(zip(METRICS[len(base.FIELDS) :], x[len(base.FIELDS) :].tolist(), strict=True))
    assert all(math.isfinite(v) for v in extra.values())
    for k in ("double_weight", "covered_runs", "covered_marks"):
        assert int(extra[k]) == extra[k]
        extra[k] = int(extra[k])
    return dict(**core, **extra)
