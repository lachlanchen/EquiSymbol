"""Predict attention positions during training. Deployment discards the entire map head."""

from __future__ import annotations
from math import log
import torch
from torch import nn
from radial.stream_image_pointer import DIM, marginal
from radial.stream_attention_transfer import Selector, visual
from radial.stream_pointer_attention import DEPTH

COUNT = {"alone": 0, "native": 160, "partner": 448, "shifted": 448}


def teacher(scores, sizes, shift=False):
    """Conditional map over the passage. A rotation never moves mass into padding."""
    if scores.ndim != 3 or scores.requires_grad or scores.dtype != torch.uint8:
        raise ValueError("Use frozen positional measurements")
    _, t, _ = scores.shape
    q, p = sizes[:, 0:1], sizes[:, 1:2]
    here = torch.arange(t, device=sizes.device)[None, :]
    mask = (here >= q) & (here < q + p)
    if shift:
        src = (here - q - p.div(2, rounding_mode="floor")) % p + q
        scores = scores.gather(1, src[..., None].expand_as(scores))
    beta = scores.float() * (-log(2) / DEPTH)
    prob = beta.masked_fill(~mask[..., None], -torch.inf).softmax(1)
    return mask, prob


def discrepancy(hypothesis, mask, t):
    if t.shape != hypothesis.shape or t.requires_grad or t.shape[:2] != mask.shape:
        raise ValueError("One target per head and position")
    scores = hypothesis.float().masked_fill(~mask.unsqueeze(-1), -torch.inf)
    # x log x and x log y use their continuous extension at the masked sites.
    logp = scores.log_softmax(1).masked_fill(~mask.unsqueeze(-1), 0)
    return (t * (t.clamp_min(1e-30).log() - logp)).sum(1).mean(-1)


class Teaching(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.student = Selector(arm)
        self.head = None
        if COUNT[arm]:
            self.head = nn.Linear(DIM, COUNT[arm], bias=False)

    def forward(self, inputs, bank, truth):
        with torch.autocast("cuda", enabled=bank.is_cuda, dtype=torch.bfloat16):
            scores, state = self.student(visual(inputs), bank, states=True)
            aux = self.head(state) if self.head is not None else None
        likelihood = marginal(scores, truth)
        if aux is None:
            if inputs.attention is not None:
                raise ValueError("Unexpected teacher")
            loss = torch.zeros_like(likelihood)
        else:
            mask, target = teacher(inputs.attention, inputs.sizes, self.student.arm == "shifted")
            loss = discrepancy(aux, mask, target)
        return scores, likelihood, loss
