"""Learn how the evidence at successive locations is related.

Forward outputs are uncalibrated scores. A whole response is a collection
of original rectangles in raster reading order. No supplied text is scored.
"""

from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from . import bonds as b, reader as m, overlap


def edge_states(field, hidden, boundary, mask):
    """Original page field up to both readouts. Preserve older experiment code."""
    size = hidden.shape[0]
    local = field.local(torch.cat((hidden, boundary * 0.1), dim=-1))
    grouped = local.view(size, -1, m.GROUP, m.WIDTH)
    keep = mask.reshape(size, -1, m.GROUP, 1)
    alive = keep.sum(2).clamp_min(1)
    taken = keep.any(2)
    mean = (grouped * keep).sum(2) / alive
    mode = grouped.masked_fill(~keep, -1e4).amax(2).masked_fill(~taken, 0.0)
    pooled = field.expand(torch.cat((mean, mode), dim=-1))
    pooled = pooled + field.bias.weight[None, : pooled.size(1)]
    for block in field.wide:
        pooled = block(pooled, taken.squeeze(-1))
    pair = torch.cat((local, pooled.repeat_interleave(m.GROUP, dim=1)), dim=2)
    return field.decode(pair)


def tails(logits):
    return b.EPS + (1 - 2 * b.EPS) * torch.sigmoid(logits)


def conditional(prob, r, targets):
    """Return first-site and edge conditional probabilities, including switches."""
    if (
        prob.shape != targets.shape
        or prob.ndim != 2
        or r.shape != prob[:, 1:].shape
        or prob.size(1) == 0
    ):
        raise ValueError("Path length mismatch")
    on = targets.bool()
    actual = torch.where(on, prob, 1.0 - prob)
    before, after = actual[:, :-1], actual[:, 1:]
    # The common uniforms realizable under both labels occupy the
    # intersection of the two demanded intervals. Use direct differences
    # to avoid cancellation in the 0,1 and 1,0 cases.
    switched = torch.where(
        on[:, 1:], prob[:, 1:] - prob[:, :-1], prob[:, :-1] - prob[:, 1:]
    )
    both = torch.where(
        on[:, :-1] == on[:, 1:], torch.minimum(before, after), switched.clamp_min(0.0)
    )
    cond = (1.0 - r) * after + r * both / before
    return torch.cat((actual[:, :1], cond), 1)


def surprise(logits, r, targets, live):
    if live.shape != logits.shape:
        raise ValueError("Missing valid-site mask")
    condition = conditional(tails(logits), r, targets)
    return -(condition.log() * live).sum(-1) / live.sum(-1).clamp_min(1)


class Forecast(NamedTuple):
    logits: torch.Tensor
    direction: torch.Tensor
    r: torch.Tensor

    def delivered(self, n):
        if self.logits.shape[0] != 1 or not 1 <= n <= min(
            b.LIMIT, self.logits.shape[1]
        ):
            raise ValueError("One page of visible marks required")
        probability = self.logits[0, :n].sigmoid().float()
        matrix = torch.cat(
            (
                probability[:, None],
                self.direction[0, :n].float(),
                torch.nn.functional.pad(self.r[0, : n - 1].float(), (1, 0))[:, None],
            ),
            -1,
        )
        return matrix.detach().cpu().numpy()


class Reader(nn.Module):
    def __init__(self, backbone, coupled):
        super().__init__()
        self.body = backbone
        self.coupled = bool(coupled)
        self.edge = nn.Linear(3 * m.WIDTH, 1)
        nn.init.zeros_(self.edge.weight)
        nn.init.constant_(self.edge.bias, 2.0)
        if not coupled:
            self.edge.requires_grad_(False)

    def forward(self, data, hide=None, compact=False):
        field = self.body.field
        hidden, boundary = m.encode(
            self.body.prior, data, field.layout, hide=hide, compact=compact
        )
        z = edge_states(field, hidden, boundary, data.active())
        logits = field.sites(z).squeeze(-1).float()
        direction = field.shape(z).float().tanh() * field.scale
        if self.coupled:
            left, right = z[:, :-1], z[:, 1:]
            evidence = torch.cat((left, right, (right - left).abs()), -1)
            r = b.CAP * torch.sigmoid(self.edge(evidence).squeeze(-1).float())
        else:
            r = torch.zeros_like(logits[:, 1:])
        return Forecast(logits, direction, r)


@torch.inference_mode()
def read(reader, page, question):
    if not len(page) or not len(question):
        raise ValueError("Supply both a page and a question")
    if reader.training:
        raise ValueError("Use a frozen page reader")
    device = reader.body.prior.directions.device
    data = m.batch([page], [question], device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        pred = reader(data)
    return pred.delivered(len(page))


def law(matrix, *, break_links=False):
    a = np.asarray(matrix)
    if (
        a.ndim != 2
        or not 1 <= len(a) <= b.LIMIT
        or a.shape[1] != 2 + overlap.DIM
        or a[0, -1] != 0
        or not np.isfinite(a).all()
        or a[:, 0].min() < 0
        or a[:, 0].max() > 1
    ):
        raise ValueError("Unexpected page evidence")
    prob = b.EPS + (1 - 2 * b.EPS) * a[:, 0].astype(np.float64)
    return b.Law(prob, np.zeros(len(a) - 1) if break_links else a[1:, -1])
