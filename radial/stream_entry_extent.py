"""Infer optional short explanations from the same page features as long ones."""

from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

from .stream_entry_vision import Locator, Proposal

SHORT = 24 / 1024


class Conditional(Locator):
    """One shared entry location, two conditional layouts for the right lane."""

    def __init__(self):
        super().__init__()
        # The existing word head, long box, peak and all trunk parameters
        # have exactly the original initialization at a matched seed.
        self.extent = nn.Conv1d(128, 5, 1)
        self.register_buffer("brief_center", torch.tensor([0.26, -0.0075, 0.68, 0.0085]))
        self.register_buffer("brief_unit", torch.tensor([0.04, 0.008, 0.19, 0.005]))

    def branches(self, x):
        z = self.view(x).transpose(2, 3).flatten(1, 2)
        features = self.sequence(z)
        h = self.output(features).transpose(1, 2).float()
        alt = self.extent(features).transpose(1, 2).float()
        box = self.centers + h[:, :, 1:] * self.units + self.ys[:, None] * self.vertical
        shorter = (
            self.brief_center + alt[:, :, 1:] * self.brief_unit + self.ys[:, None] * self.vertical[4:]
        )
        return h[:, :, 0], box, alt[:, :, 0], shorter

    def forward(self, x):
        z, box, choose, shorter = self.branches(x)
        edge = torch.where(choose[:, :, None] > 0, shorter, box[:, :, 4:])
        return z, torch.cat([box[:, :, :4], edge], dim=-1)


def proposals(logits, edges, maximum=24, *, threshold=0.03):
    if logits.ndim != 1 or edges.shape != (len(logits), 8):
        raise ValueError("Expected one page")
    confidence = logits.sigmoid()
    peaks = F.max_pool1d(confidence[None, None], 7, stride=1, padding=3)[0, 0]
    keep = torch.where((confidence == peaks) & (confidence >= threshold))[0]
    output = []
    for i in keep[torch.argsort(confidence[keep], descending=True, stable=True)].tolist():
        box = edges[i].clamp(0, 1).tolist()
        x, y, r, b, x2, y2, r2, b2 = box
        if (
            not all(map(math.isfinite, box))
            or r - x < 0.018
            or b - y < 0.004
            or r2 - x2 < 0.1
            or b2 - y2 < 0.004
            or x >= x2
        ):
            continue
        if any(abs(p.word[1] - y) < 0.014 for p in output):
            continue
        output.append(Proposal(float(confidence[i]), tuple(box[:4]), tuple(box[4:])))
        if len(output) >= maximum:
            break
    return output
