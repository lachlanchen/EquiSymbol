"""Joint training on lexical and image paths, with a common interval law."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from equisymbol.visible_language import Reader, tile
from equisymbol.evidence_reader import EvidenceReader
from research.reading_transfer import interaction
from research.visual_phrases import learning as base
from research.evidence_geometry import learning as old, geometry as g

SEED = 617510
ARMS = ("answer", "predict", "moved")


def holes(grid, sizes, generator):
    """Choose targets without consulting an answer or a word address."""
    q = (sizes[:, 0:1] + 2) // 3
    window = torch.arange(grid.roles.size(1), device=sizes.device)[None, :]
    page = (grid.roles == 3) & (window >= q + 3)
    eligible = torch.rand(q.shape, device=sizes.device, generator=generator) < 0.5
    starts = (torch.rand(page.shape, device=sizes.device, generator=generator) < 0.1) & eligible & page
    covered = (starts | F.pad(starts[:, :-1], (1, 0))) & page
    mask = covered.gather(1, grid.owner) & grid.active
    return covered, mask


@torch.no_grad()
def targets(teacher, field):
    if teacher.training or len(teacher.layers) != 12:
        raise ValueError("A frozen twelve-layer teacher is required")
    j, active, cells = teacher.features(field)
    x = teacher.context(field, j, cells, 0.0)
    return teacher.pick(field, x, cells, j, active), x, j


@torch.no_grad()
def transport(x, j, sizes, move=False):
    """Carry by physical overlap, counting one copy per visual site.

    Mark-wise MSE equals the MSE to each triple's barycentre plus
    a teacher-only within-triple term. No vocabulary join is needed.
    """
    pos = torch.arange(j.size(1), device=j.device)[None]
    start, n = sizes.long().split(1, dim=1)
    page = (pos >= start) & (pos < start + n)
    if move:
        rotated = (pos - start + n // 2) % n + start
        j = j.gather(1, rotated)
    y = x.gather(1, j[..., None].expand(-1, -1, x.size(-1))).float()
    y = y.masked_fill(~page[..., None], 0.0)
    centre = y.sum(1, keepdim=True) / n.unsqueeze(-1)
    return F.normalize(y - centre, dim=-1).masked_fill(~page[..., None], 0.0)


def distance(predicted, grid, target, cover):
    pred = predicted.gather(1, grid.owner[..., None].expand(-1, -1, target.size(-1)))
    by_site = (pred.float() - target).square().sum(-1)
    return (by_site * cover).sum(1) / cover.sum(1).clamp_min(1)


def optimizer(net):
    groups = defaultdict(list)
    for name, p in net.named_parameters():
        if name.startswith(("triples.", "predict.")):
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
        use_images = (step - 1) % 3 != 0
        for group in self.optimizer.param_groups:
            group["lr"] = group["peak"] * base.rate(step, total)
        self.optimizer.zero_grad(set_to_none=True)
        hidden = erased = weight.new_zeros(())
        regression = torch.zeros_like(weight)
        need_prediction = use_images and self.name != "answer"
        with torch.autocast("cuda", torch.bfloat16, enabled=weight.is_cuda):
            clean, teacher, owner = targets(self.teacher, field)
            if use_images:
                grid = tile(field.sizes, field.optics.size(1))
                covered, mask = holes(grid, field.sizes, self.draw)
                hidden = covered.sum()
                erased = mask.sum()
                scores, z = self.model.states(
                    field.optics.masked_fill(mask[..., None], 0),
                    field.layout.masked_fill(mask[..., None], 0),
                    field.sizes,
                    grid,
                )
                if need_prediction:
                    prediction = self.model.predict(z)
            else:
                scores = self.model(field)
        nll, binding, delta = interaction.losses(scores, field.sizes, gold, n)
        divergence = g.divergence(scores, clean)
        if need_prediction:
            goal = transport(teacher, owner, field.sizes, move=self.name == "moved")
            regression = distance(prediction, grid, goal, mask)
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
            # The counts of word runs are the reference (teacher) exposure.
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
                        regression.sum(),
                    )
                )
                .double()
                .detach()
            )
