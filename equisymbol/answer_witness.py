"""Re-read an observed visual interval to decide whether the page supports the question.

The inherited reader chooses the position and retains the original ink.
An update can only decline the result. No reference answer, language switch
or decoded text enters the decision.
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .phrase_reader import BLOCKS, D, LOCAL, INTERVAL
from .visual_roles import Adapt
from .visual_support import SupportedExecution, observe


class Witness(nn.Module):
    """Second view of a fixed proposal. All twenty-four base maps remain shared."""

    def __init__(self):
        super().__init__()
        self.marker = nn.Parameter(torch.empty(D))
        nn.init.normal_(self.marker, std=0.03)
        self.layers = nn.ModuleList(Adapt() for _ in range(BLOCKS))
        self.decide = nn.Sequential(nn.Linear(D * 3 + 1, 96), nn.GELU(), nn.Linear(96, 1))

    @staticmethod
    def pool(field, reader, site):
        # One ownership per visible mark. Multi-mark words receive a single marker,
        # and receive a pooling weight proportional to their selected length.
        b, w = field.words.shape
        owner, _, cells = reader.features(field)
        total = torch.zeros(b, w, LOCAL, device=owner.device)
        total.scatter_add_(1, owner[..., None].expand_as(cells), cells.float())
        pos = site[:, None] // INTERVAL
        width = site[:, None] % INTERVAL + 1
        t = torch.arange(owner.shape[1], device=owner.device)[None]
        question = t < field.sizes[:, :1]
        chosen = (t >= pos) & (t < pos + width)
        masks = torch.stack([question, chosen], 1)
        weights = torch.zeros(b, 2, w, device=owner.device)
        weights.scatter_add_(2, owner[:, None, :].expand_as(masks), masks.float())
        ticks = torch.arange(w, device=owner.device).clamp_max(511)
        x = reader.book(field.words.long()) + reader.sequence[ticks] + reader.fuse(total)
        return x, weights / weights.sum(2, keepdim=True)

    def forward(self, reader, field, site, confidence):
        if len(reader.layers) != BLOCKS or reader.training or len(reader.extra):
            raise ValueError("Use the evaluated frozen six-layer reader")
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=site.is_cuda):
            x, weights = self.pool(field, reader, site)
            selected = weights[:, 1, :] > 0
            x = reader.dropout(reader.start(x + selected[:, :, None] * self.marker))
            keep = (field.words != 1)[:, None, None, :]
            for update, layer in zip(self.layers, reader.layers, strict=True):
                x = update(layer, x, keep)
        question, answer = torch.bmm(weights, x.float()).unbind(1)
        z = torch.cat(
            [x[:, 0].float(), question, answer, confidence[:, None].float().clamp_min(1e-30).log()], -1
        )
        return self.decide(z).squeeze(-1)


def criterion(logits, same, paired):
    """Adjacent positive and negative requests. Only exact passage pairs earn extra weight."""
    a, b = logits.reshape(-1, 2).unbind(1)
    direct = (F.softplus(-a) + F.softplus(b)).mean() / 2
    contrast = (F.softplus(b - a) * same).sum() / same.sum().clamp_min(1)
    return direct + 0.5 * contrast if paired else direct


class Execution(SupportedExecution):
    """Expose independently scored support decisions on the exact same proposal."""

    @torch.inference_mode()
    def _read(self, field):
        self.clear()
        row = observe(self.net, field)
        self.scores = {
            k: m(self.net, field, row.site, row.concentration) for k, m in self.systems.items()
        }
        return torch.stack([row.site.float(), row.concentration], 1).flatten()
